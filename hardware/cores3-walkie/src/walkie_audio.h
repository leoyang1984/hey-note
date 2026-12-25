#pragma once

#include <M5Unified.h>
#include <atomic>
#include <stddef.h>
#include <stdint.h>

class WalkieAudio {
public:
    static constexpr uint32_t SAMPLE_RATE = 16000;
    static constexpr size_t MIC_CHUNK_SAMPLES = 640;  // 40ms @ 16kHz
    static constexpr size_t SPK_CHUNK_SAMPLES = 2048; // 128ms @ 16kHz (4096 bytes)

    bool begin();

    // Half-duplex transition: Speaker.end() -> Mic.begin()
    bool startMic();
    size_t pollMic(int16_t* out_samples, size_t max_samples, uint8_t& out_level);
    // Half-duplex transition: Mic.end() -> Speaker.begin()
    void stopMic(bool play_release_chirp = true);

    // Downlink streaming playback (16 kHz mono int16 LE PCM)
    void startPlayback();
    void pushPlaybackPcm(const uint8_t* data, size_t len);
    void markPlaybackEnd();
    void stopPlayback();
    // Returns true once playback has completely drained after markPlaybackEnd().
    bool pollPlayback();

    bool isCapturing() const { return _capturing; }
    bool isPlaying() const { return _playback_active; }
    size_t ringUsedBytes() const { return _ring_used; }
    uint32_t playbackUnderruns() const { return _underruns; }

private:
    static constexpr size_t kMicSlots = 3;
    static constexpr size_t kSpkSlots = 3;
    static constexpr size_t kPrebufferBytes = 12288; // 384ms @ 16kHz (3 full 4KB chunks)

    static void onMicBufferReleased(void* args, void* data, size_t length);
    static void onSpkBufferReleased(void* args, const void* data, uint8_t channel);

    uint8_t* _ring = nullptr;
    size_t _ring_cap = 0;
    size_t _ring_head = 0;
    size_t _ring_tail = 0;
    size_t _ring_used = 0;

    int16_t _mic_buf[kMicSlots][MIC_CHUNK_SAMPLES];
    volatile bool _mic_ready[kMicSlots];
    bool _mic_queued[kMicSlots];
    int _mic_next_read = 0;

    int16_t _spk_buf[kSpkSlots][SPK_CHUNK_SAMPLES];
    std::atomic<bool> _spk_busy[kSpkSlots];
    int _spk_idx = 0;

    bool _capturing = false;
    bool _playback_active = false;
    bool _playback_ending = false;
    bool _playback_started_hw = false;
    bool _in_underrun = false;
    uint32_t _underruns = 0;
    uint8_t _volume = 210;

    void ensureSpeakerOn();
    void playToneSafe(float freq_hz, uint32_t dur_ms);
    size_t ringPop(uint8_t* dst, size_t max_bytes);
};
