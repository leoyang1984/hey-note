#include "walkie_audio.h"

#include <math.h>
#include <string.h>

namespace {
constexpr size_t kPsramRingBytes = 256 * 1024;
constexpr size_t kFallbackRingBytes = 64 * 1024;
}  // namespace

void WalkieAudio::onMicBufferReleased(void* args, void* data, size_t length) {
    (void)length;
    auto* self = static_cast<WalkieAudio*>(args);
    if (!self) return;
    for (size_t i = 0; i < kMicSlots; ++i) {
        if (data == self->_mic_buf[i]) {
            self->_mic_ready[i] = true;
            break;
        }
    }
}

void WalkieAudio::onSpkBufferReleased(void* args, const void* data, uint8_t channel) {
    (void)channel;
    auto* self = static_cast<WalkieAudio*>(args);
    if (!self) return;
    for (size_t i = 0; i < kSpkSlots; ++i) {
        if (data == self->_spk_buf[i]) {
            self->_spk_busy[i].store(false, std::memory_order_release);
            break;
        }
    }
}

bool WalkieAudio::begin() {
    for (size_t i = 0; i < kMicSlots; ++i) {
        _mic_ready[i] = false;
        _mic_queued[i] = false;
    }
    for (size_t i = 0; i < kSpkSlots; ++i) {
        _spk_busy[i].store(false, std::memory_order_relaxed);
    }

    _ring = static_cast<uint8_t*>(ps_malloc(kPsramRingBytes));
    if (_ring) {
        _ring_cap = kPsramRingBytes;
    } else {
        _ring = static_cast<uint8_t*>(malloc(kFallbackRingBytes));
        _ring_cap = _ring ? kFallbackRingBytes : 0;
    }
    _ring_head = 0;
    _ring_tail = 0;
    _ring_used = 0;

    // Ensure clean Speaker startup (I2S_NUM_1 shared with Mic on CoreS3)
    if (M5.Mic.isRunning()) {
        M5.Mic.end();
        delay(20);
    }
    ensureSpeakerOn();
    return _ring != nullptr;
}

void WalkieAudio::ensureSpeakerOn() {
    if (!M5.Speaker.isRunning()) {
        auto scfg = M5.Speaker.config();
        scfg.sample_rate = SAMPLE_RATE;   // 16000
        scfg.stereo = false;
        scfg.dma_buf_len = 512;           // 32ms per DMA block
        scfg.dma_buf_count = 8;           // 256ms hardware DMA buffer
        scfg.task_priority = 4;           // above Arduino loop(1), below Wi-Fi
        scfg.task_pinned_core = 1;        // isolate speaker task from Core 0 Wi-Fi
        M5.Speaker.config(scfg);
        for (size_t i = 0; i < kSpkSlots; ++i) {
            _spk_busy[i].store(false, std::memory_order_relaxed);
        }
        M5.Speaker.setBufferReleaseCallback(this, &WalkieAudio::onSpkBufferReleased);
        M5.Speaker.begin();
    }
    M5.Speaker.setVolume(_volume);
}

void WalkieAudio::playToneSafe(float freq_hz, uint32_t dur_ms) {
    if (_capturing || !M5.Speaker.isRunning()) return;
    M5.Speaker.tone(freq_hz, dur_ms);
}

bool WalkieAudio::startMic() {
    if (_capturing) return true;
    stopPlayback();

    ensureSpeakerOn();
    playToneSafe(1046.0f, 38);
    delay(48);
    M5.Speaker.stop();
    M5.Speaker.end();
    delay(20);

    auto mcfg = M5.Mic.config();
    mcfg.sample_rate = SAMPLE_RATE;
    mcfg.magnification = 4;  // slight boost for comfortable 20-40cm handheld speech
    M5.Mic.config(mcfg);
    M5.Mic.setBufferReleaseCallback(this, &WalkieAudio::onMicBufferReleased);

    if (!M5.Mic.begin()) {
        Serial.println("[Audio] M5.Mic.begin failed!");
        ensureSpeakerOn();
        return false;
    }

    for (size_t i = 0; i < kMicSlots; ++i) {
        _mic_ready[i] = false;
        _mic_queued[i] = false;
    }
    _mic_next_read = 0;

    // Queue 2 initial slots (M5.Mic has a 2-slot internal queue)
    for (size_t i = 0; i < 2; ++i) {
        if (M5.Mic.record(_mic_buf[i], MIC_CHUNK_SAMPLES, SAMPLE_RATE, false)) {
            _mic_queued[i] = true;
        }
    }
    _capturing = true;
    return true;
}

size_t WalkieAudio::pollMic(int16_t* out_samples, size_t max_samples, uint8_t& out_level) {
    out_level = 0;
    if (!_capturing || !out_samples || max_samples == 0) return 0;

    // Keep an idle slot queued whenever space opens
    for (size_t i = 0; i < kMicSlots; ++i) {
        if (!_mic_queued[i] && !_mic_ready[i] && M5.Mic.isRecording() < 2) {
            if (M5.Mic.record(_mic_buf[i], MIC_CHUNK_SAMPLES, SAMPLE_RATE, false)) {
                _mic_queued[i] = true;
            }
        }
    }

    const int idx = _mic_next_read;
    if (!_mic_ready[idx]) return 0;

    const size_t n = (max_samples < MIC_CHUNK_SAMPLES) ? max_samples : MIC_CHUNK_SAMPLES;
    memcpy(out_samples, _mic_buf[idx], n * sizeof(int16_t));
    _mic_ready[idx] = false;
    _mic_queued[idx] = false;
    _mic_next_read = (_mic_next_read + 1) % kMicSlots;

    // Compute normalized RMS level 0..100 for live waveform bars
    double sum_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float s = static_cast<float>(out_samples[i]) / 32768.0f;
        sum_sq += static_cast<double>(s * s);
    }
    const float rms = sqrtf(static_cast<float>(sum_sq / static_cast<double>(n)));
    int lvl = static_cast<int>(rms * 520.0f);
    if (lvl < 0) lvl = 0;
    if (lvl > 100) lvl = 100;
    out_level = static_cast<uint8_t>(lvl);

    // Immediately re-queue freed slot if possible
    if (M5.Mic.isRecording() < 2) {
        if (M5.Mic.record(_mic_buf[idx], MIC_CHUNK_SAMPLES, SAMPLE_RATE, false)) {
            _mic_queued[idx] = true;
        }
    }
    return n;
}

void WalkieAudio::stopMic(bool play_release_chirp) {
    if (!_capturing) return;
    _capturing = false;
    M5.Mic.end();
    delay(20);
    for (size_t i = 0; i < kMicSlots; ++i) {
        _mic_ready[i] = false;
        _mic_queued[i] = false;
    }
    ensureSpeakerOn();
    if (play_release_chirp) {
        playToneSafe(660.0f, 35);
    }
}

void WalkieAudio::startPlayback() {
    if (_capturing) {
        stopMic(false);
    }
    ensureSpeakerOn();
    M5.Speaker.stop(0);
    const uint32_t wait_start = millis();
    while (M5.Speaker.isPlaying(0) > 0 && (millis() - wait_start) < 20) {
        delay(1);
    }
    for (size_t i = 0; i < kSpkSlots; ++i) {
        _spk_busy[i].store(false, std::memory_order_relaxed);
    }
    _spk_idx = 0;
    _ring_head = 0;
    _ring_tail = 0;
    _ring_used = 0;
    _playback_active = true;
    _playback_ending = false;
    _playback_started_hw = false;
    _in_underrun = false;
    _underruns = 0;
}

void WalkieAudio::pushPlaybackPcm(const uint8_t* data, size_t len) {
    if (!_playback_active || !_ring || _ring_cap == 0 || !data || len == 0) return;
    // Ensure even byte count to avoid int16 sample misalignment
    size_t write_len = len & ~static_cast<size_t>(1);
    const size_t space = _ring_cap - _ring_used;
    if (write_len > space) {
        write_len = space & ~static_cast<size_t>(1);
    }
    if (write_len == 0) return;

    const size_t first = ((_ring_cap - _ring_head) < write_len) ? (_ring_cap - _ring_head) : write_len;
    memcpy(_ring + _ring_head, data, first);
    const size_t rem = write_len - first;
    if (rem > 0) {
        memcpy(_ring, data + first, rem);
    }
    _ring_head = (_ring_head + write_len) % _ring_cap;
    _ring_used += write_len;
}

size_t WalkieAudio::ringPop(uint8_t* dst, size_t max_bytes) {
    if (!_ring || _ring_used == 0 || max_bytes < 2) return 0;
    size_t n = (_ring_used < max_bytes) ? _ring_used : max_bytes;
    n &= ~static_cast<size_t>(1);
    if (n == 0) return 0;

    const size_t first = ((_ring_cap - _ring_tail) < n) ? (_ring_cap - _ring_tail) : n;
    memcpy(dst, _ring + _ring_tail, first);
    const size_t rem = n - first;
    if (rem > 0) {
        memcpy(dst + first, _ring, rem);
    }
    _ring_tail = (_ring_tail + n) % _ring_cap;
    _ring_used -= n;
    return n;
}

void WalkieAudio::markPlaybackEnd() {
    if (_playback_active) {
        _playback_ending = true;
    }
}

void WalkieAudio::stopPlayback() {
    _playback_active = false;
    _playback_ending = false;
    _playback_started_hw = false;
    _in_underrun = false;
    _ring_head = 0;
    _ring_tail = 0;
    _ring_used = 0;
    if (M5.Speaker.isRunning()) {
        M5.Speaker.stop(0);
        const uint32_t wait_start = millis();
        while (M5.Speaker.isPlaying(0) > 0 && (millis() - wait_start) < 20) {
            delay(1);
        }
    }
    for (size_t i = 0; i < kSpkSlots; ++i) {
        _spk_busy[i].store(false, std::memory_order_relaxed);
    }
    _spk_idx = 0;
}

bool WalkieAudio::pollPlayback() {
    if (!_playback_active || _capturing) return false;

    const bool can_start = _playback_started_hw || _playback_ending || (_ring_used >= kPrebufferBytes);
    if (can_start) {
        if (_playback_started_hw && !_playback_ending && M5.Speaker.isPlaying(0) == 0 && _ring_used < 512) {
            if (!_in_underrun) {
                ++_underruns;
                _in_underrun = true;
            }
        }
        while (_ring_used >= 2 && M5.Speaker.isPlaying(0) < 2) {
            if (_spk_busy[_spk_idx].load(std::memory_order_acquire)) break;
            const size_t full_chunk = SPK_CHUNK_SAMPLES * 2;
            if (!_playback_ending && _ring_used < full_chunk) {
                if (M5.Speaker.isPlaying(0) > 0 || _ring_used < 512) break;
            }
            const size_t want = (_ring_used < full_chunk) ? _ring_used : full_chunk;
            const size_t got = ringPop(reinterpret_cast<uint8_t*>(_spk_buf[_spk_idx]), want);
            if (got < 2) break;
            _spk_busy[_spk_idx].store(true, std::memory_order_release);
            if (M5.Speaker.playRaw(_spk_buf[_spk_idx], got / 2, SAMPLE_RATE, false, 1, 0)) {
                _spk_idx = (_spk_idx + 1) % kSpkSlots;
                _playback_started_hw = true;
                _in_underrun = false;
            } else {
                _spk_busy[_spk_idx].store(false, std::memory_order_release);
                break;
            }
        }
    }

    if (_playback_ending && _ring_used < 2 && M5.Speaker.isPlaying(0) == 0) {
        _playback_active = false;
        _playback_ending = false;
        _playback_started_hw = false;
        _in_underrun = false;
        return true;
    }
    return false;
}
