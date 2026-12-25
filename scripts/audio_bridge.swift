import AVFoundation
import Darwin
import Foundation

// Binary framing protocol (little-endian):
//   Header: [type: UInt8, length: UInt32] (5 bytes)
//   Bridge -> Python (stdout):
//     'R' (0x52), len 0: Engine + VoiceProcessingIO AEC ready
//     'M' (0x4D), len 6400: 1600 Float32 mono samples @ 16 kHz (100 ms AEC-cleaned mic)
//     'D' (0x44), len 0: TTS playback drained or stopped
//     'L' (0x4C), len N: UTF-8 diagnostic log message
//   Python -> Bridge (stdin):
//     'P' (0x50), len N: Int16 LE mono PCM @ 24 kHz to schedule for playback
//     'E' (0x45), len 0: End of turn (emit 'D' once all scheduled buffers finish playing)
//     'S' (0x53), len 0: Immediate barge-in stop (25 ms ramp down + stop + emit 'D')
//     'Q' (0x51), len 0: Quit cleanly

let stdoutLock = NSLock()
let stateLock = NSLock()
let engineLock = NSLock()
let lifecycleQueue = DispatchQueue(label: "com.local.heynote.audiobridge.lifecycle")

var pendingBuffers: Int = 0
var endOfTurn: Bool = false
var stopGeneration: UInt64 = 0
var isRunning: Bool = true
var pendingReconfigWork: DispatchWorkItem?
var restartTimestamps: [TimeInterval] = []
var tapInstalled: Bool = false
var playerConnected: Bool = false

func writeAll(_ fd: Int32, _ ptr: UnsafeRawPointer, _ count: Int) {
    var written = 0
    while written < count {
        let n = Darwin.write(fd, ptr.advanced(by: written), count - written)
        if n <= 0 {
            if errno == EINTR { continue }
            break
        }
        written += n
    }
}

func sendPacket(type: UInt8, payload: UnsafeRawPointer?, length: Int) {
    var header = [UInt8](repeating: 0, count: 5)
    header[0] = type
    var leLen = UInt32(length).littleEndian
    withUnsafeBytes(of: &leLen) { raw in
        for i in 0..<4 { header[1 + i] = raw[i] }
    }
    stdoutLock.lock()
    header.withUnsafeBytes { raw in
        if let base = raw.baseAddress {
            writeAll(STDOUT_FILENO, base, 5)
        }
    }
    if let payload = payload, length > 0 {
        writeAll(STDOUT_FILENO, payload, length)
    }
    stdoutLock.unlock()
}

func sendLog(_ msg: String) {
    let data = Array(msg.utf8)
    data.withUnsafeBytes { raw in
        sendPacket(type: 0x4C, payload: raw.baseAddress, length: data.count)
    }
}

func readExact(_ fd: Int32, _ count: Int) -> [UInt8]? {
    if count == 0 { return [] }
    var buf = [UInt8](repeating: 0, count: count)
    var offset = 0
    while offset < count {
        let n = buf.withUnsafeMutableBytes { raw -> Int in
            guard let base = raw.baseAddress else { return -1 }
            return Darwin.read(fd, base.advanced(by: offset), count - offset)
        }
        if n == 0 { return nil } // EOF
        if n < 0 {
            if errno == EINTR { continue }
            return nil
        }
        offset += n
    }
    return buf
}

enum BridgeError: Error, CustomStringConvertible {
    case invalidInputFormat(String)
    case converterInitFailed(String)

    var description: String {
        switch self {
        case .invalidInputFormat(let s): return "invalid input format: \(s)"
        case .converterInitFailed(let s): return "failed to initialize AVAudioConverter: \(s)"
        }
    }
}

let engine = AVAudioEngine()
let inputNode = engine.inputNode
let player = AVAudioPlayerNode()
engine.attach(player)

// Connect player with explicit 24 kHz mono Float32 format BEFORE enabling VoiceProcessing
// to avoid CoreAudio error -10875 on macOS.
guard let playFormat = AVAudioFormat(
    commonFormat: .pcmFormatFloat32,
    sampleRate: 24000,
    channels: 1,
    interleaved: false
),
let targetFmt = AVAudioFormat(
    commonFormat: .pcmFormatFloat32,
    sampleRate: 16000,
    channels: 1,
    interleaved: false
) else {
    fputs("[AudioBridge] Failed to create audio formats\n", stderr)
    exit(1)
}

let chunkSamples = 1600

func startAudioPipeline(isRestart: Bool) throws -> (Bool, Int, Int) {
    var shouldEmitDone = false
    let aecEnabled: Bool
    let sampleRate: Int
    let channelCount: Int

    engineLock.lock()
    defer {
        engineLock.unlock()
        if shouldEmitDone {
            sendPacket(type: 0x44, payload: nil, length: 0)
        }
    }

    if isRestart {
        player.stop()
        if tapInstalled {
            inputNode.removeTap(onBus: 0)
            tapInstalled = false
        }
        engine.stop()

        stateLock.lock()
        stopGeneration &+= 1
        pendingBuffers = 0
        if endOfTurn {
            endOfTurn = false
            shouldEmitDone = true
        }
        stateLock.unlock()
    }

    if !playerConnected {
        engine.connect(player, to: engine.mainMixerNode, format: playFormat)
        playerConnected = true
    }

    if !inputNode.isVoiceProcessingEnabled {
        try inputNode.setVoiceProcessingEnabled(true)
    }
    aecEnabled = inputNode.isVoiceProcessingEnabled

    let inFmt = inputNode.outputFormat(forBus: 0)
    guard inFmt.sampleRate > 0, inFmt.channelCount > 0 else {
        throw BridgeError.invalidInputFormat("\(inFmt)")
    }
    guard let monoInFmt = AVAudioFormat(
        commonFormat: .pcmFormatFloat32,
        sampleRate: inFmt.sampleRate,
        channels: 1,
        interleaved: false
    ),
    let converter = AVAudioConverter(from: monoInFmt, to: targetFmt) else {
        throw BridgeError.converterInitFailed("\(inFmt)")
    }

    // Fresh accumulator per tap instance (no shared mutable state across restarts)
    var localMicAcc = [Float]()
    localMicAcc.reserveCapacity(3200)
    let localSampleRate = inFmt.sampleRate

    inputNode.installTap(onBus: 0, bufferSize: 1024, format: nil) { buffer, _ in
        let frameCount = buffer.frameLength
        if frameCount == 0 { return }
        guard let srcCh = buffer.floatChannelData?[0] else { return }
        guard let monoBuf = AVAudioPCMBuffer(pcmFormat: monoInFmt, frameCapacity: frameCount) else { return }
        monoBuf.frameLength = frameCount
        if let dstCh = monoBuf.floatChannelData?[0] {
            memcpy(dstCh, srcCh, Int(frameCount) * MemoryLayout<Float>.size)
        }

        let ratio = 16000.0 / localSampleRate
        let outCap = AVAudioFrameCount(max(1, Int(ceil(Double(frameCount) * ratio)) + 16))
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: targetFmt, frameCapacity: outCap) else { return }

        var didProvide = false
        var convError: NSError?
        let status = converter.convert(to: outBuf, error: &convError) { _, outStatus in
            if didProvide {
                outStatus.pointee = .noDataNow
                return nil
            }
            didProvide = true
            outStatus.pointee = .haveData
            return monoBuf
        }
        if status == .error || convError != nil {
            return
        }
        let outFrames = Int(outBuf.frameLength)
        if outFrames > 0, let outCh = outBuf.floatChannelData?[0] {
            localMicAcc.append(contentsOf: UnsafeBufferPointer(start: outCh, count: outFrames))
            while localMicAcc.count >= chunkSamples {
                let slice = Array(localMicAcc.prefix(chunkSamples))
                localMicAcc.removeFirst(chunkSamples)
                slice.withUnsafeBytes { raw in
                    sendPacket(type: 0x4D, payload: raw.baseAddress, length: raw.count)
                }
            }
        }
    }
    tapInstalled = true

    engine.prepare()
    try engine.start()
    engine.mainMixerNode.outputVolume = 1.0
    player.play()

    sampleRate = Int(inFmt.sampleRate)
    channelCount = Int(inFmt.channelCount)
    return (aecEnabled, sampleRate, channelCount)
}

func requestStopAndExit(_ code: Int32? = nil) {
    isRunning = false
    if let code = code {
        fputs("[AudioBridge] exiting with code \(code)\n", stderr)
    }
    CFRunLoopStop(CFRunLoopGetMain())
}

// Handle CoreAudio VPIO aggregate reconfiguration in-process instead of exiting.
// On macOS with USB mono mic + stereo speaker, AVAudioEngine fires
// .AVAudioEngineConfigurationChange right after VoiceProcessingIO starts (in_ch: 1 -> 3).
let configObserver = NotificationCenter.default.addObserver(
    forName: .AVAudioEngineConfigurationChange,
    object: engine,
    queue: nil
) { _ in
    lifecycleQueue.async {
        guard isRunning else { return }
        pendingReconfigWork?.cancel()
        let work = DispatchWorkItem {
            guard isRunning else { return }
            let now = Date().timeIntervalSince1970
            restartTimestamps = restartTimestamps.filter { now - $0 <= 15.0 }
            if restartTimestamps.count >= 6 {
                sendLog("config_change_loop_exit")
                requestStopAndExit(nil)
                return
            }
            restartTimestamps.append(now)
            sendLog("config_changed_restarting")

            var lastErr: Error?
            for attempt in 1...2 {
                guard isRunning else { return }
                do {
                    let (aec, sr, ch) = try startAudioPipeline(isRestart: true)
                    sendLog("restarted aec_enabled=\(aec) in_sr=\(sr) in_ch=\(ch)")
                    return
                } catch {
                    lastErr = error
                    if attempt == 1 {
                        Thread.sleep(forTimeInterval: 0.25)
                    }
                }
            }
            if let err = lastErr {
                fputs("[AudioBridge] Reconfigure failed: \(err)\n", stderr)
            }
            requestStopAndExit(nil)
        }
        pendingReconfigWork = work
        lifecycleQueue.asyncAfter(deadline: .now() + 0.15, execute: work)
    }
}

do {
    let (aec, sr, ch) = try startAudioPipeline(isRestart: false)
    sendLog("aec_enabled=\(aec) in_sr=\(sr) in_ch=\(ch)")
    sendPacket(type: 0x52, payload: nil, length: 0)
} catch {
    fputs("[AudioBridge] AVAudioEngine start failed: \(error)\n", stderr)
    NotificationCenter.default.removeObserver(configObserver)
    exit(4)
}

// Clean SIGTERM/SIGINT shutdown so CoreAudio releases VoiceProcessingIO promptly
signal(SIGTERM, SIG_IGN)
signal(SIGINT, SIG_IGN)
let termSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
termSource.setEventHandler {
    requestStopAndExit(nil)
}
termSource.resume()
let intSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
intSource.setEventHandler {
    requestStopAndExit(nil)
}
intSource.resume()

let cmdThread = Thread {
    while isRunning {
        guard let header = readExact(STDIN_FILENO, 5) else {
            isRunning = false
            break
        }
        let cmdType = header[0]
        var leLen: UInt32 = 0
        withUnsafeMutableBytes(of: &leLen) { raw in
            for i in 0..<4 { raw[i] = header[1 + i] }
        }
        let length = Int(UInt32(littleEndian: leLen))
        guard let payload = readExact(STDIN_FILENO, length) else {
            isRunning = false
            break
        }

        switch cmdType {
        case 0x50: // 'P' - schedule 24kHz mono Int16 PCM
            let sampleCount = length / 2
            if sampleCount <= 0 { continue }
            guard let pcmBuf = AVAudioPCMBuffer(
                pcmFormat: playFormat,
                frameCapacity: AVAudioFrameCount(sampleCount)
            ), let ch = pcmBuf.floatChannelData?[0] else {
                continue
            }
            pcmBuf.frameLength = AVAudioFrameCount(sampleCount)
            payload.withUnsafeBytes { raw in
                let i16 = raw.bindMemory(to: Int16.self)
                for i in 0..<sampleCount {
                    ch[i] = Float(Int16(littleEndian: i16[i])) / 32768.0
                }
            }

            engineLock.lock()
            guard engine.isRunning else {
                engineLock.unlock()
                continue
            }
            stateLock.lock()
            let gen = stopGeneration
            pendingBuffers += 1
            stateLock.unlock()

            if !player.isPlaying {
                player.play()
            }
            player.scheduleBuffer(pcmBuf, completionCallbackType: .dataPlayedBack) { _ in
                var emitDone = false
                stateLock.lock()
                if gen == stopGeneration {
                    pendingBuffers = max(0, pendingBuffers - 1)
                    if endOfTurn && pendingBuffers == 0 {
                        endOfTurn = false
                        emitDone = true
                    }
                }
                stateLock.unlock()
                if emitDone {
                    sendPacket(type: 0x44, payload: nil, length: 0)
                }
            }
            engineLock.unlock()

        case 0x45: // 'E' - end of turn
            var emitDone = false
            stateLock.lock()
            if pendingBuffers == 0 {
                endOfTurn = false
                emitDone = true
            } else {
                endOfTurn = true
            }
            stateLock.unlock()
            if emitDone {
                sendPacket(type: 0x44, payload: nil, length: 0)
            }

        case 0x53: // 'S' - immediate barge-in stop with smooth 25 ms fade-out
            stateLock.lock()
            stopGeneration &+= 1
            pendingBuffers = 0
            endOfTurn = false
            stateLock.unlock()

            for step in 1...5 {
                engineLock.lock()
                if engine.isRunning {
                    engine.mainMixerNode.outputVolume = Float(5 - step) / 5.0
                }
                engineLock.unlock()
                Thread.sleep(forTimeInterval: 0.005)
            }
            engineLock.lock()
            if engine.isRunning {
                player.stop()
                engine.mainMixerNode.outputVolume = 1.0
                player.play()
            }
            engineLock.unlock()
            sendPacket(type: 0x44, payload: nil, length: 0)

        case 0x51: // 'Q' - quit
            isRunning = false

        default:
            break
        }
    }
    CFRunLoopStop(CFRunLoopGetMain())
}
cmdThread.start()

CFRunLoopRun()

isRunning = false
lifecycleQueue.sync {
    pendingReconfigWork?.cancel()
    pendingReconfigWork = nil
}
NotificationCenter.default.removeObserver(configObserver)
termSource.cancel()
intSource.cancel()
engineLock.lock()
player.stop()
if tapInstalled {
    inputNode.removeTap(onBus: 0)
    tapInstalled = false
}
engine.stop()
engineLock.unlock()
