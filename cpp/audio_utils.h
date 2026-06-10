#ifndef AUDIO_UTILS_H
#define AUDIO_UTILS_H

#include <cstdint>
#include <vector>
#include <string>

// ─── 参数（与 Python 训练一致） ───────────────────────────────
constexpr int SAMPLE_RATE = 16000;
constexpr int N_FFT = 400;
constexpr int HOP_SIZE = 100;
constexpr int WIN_SIZE = 400;
constexpr int N_FREQ_BINS = N_FFT / 2 + 1;  // 201
constexpr float COMPRESS_FACTOR = 0.3f;

// ─── WAV 读写 ────────────────────────────────────────────────
bool read_wav(const std::string& path, std::vector<float>& audio, int& sr);
bool write_wav(const std::string& path, const float* audio, int len, int sr);

// ─── STFT ────────────────────────────────────────────────────
void stft_magnitude(const float* wav, int len,
                    float* mag_out,  // [N_FREQ_BINS, T]
                    float* phase_out, // [N_FREQ_BINS, T]
                    int& n_frames);

// ─── iSTFT ───────────────────────────────────────────────────
void istft(const float* mag, const float* phase,
           int n_frames, float* wav_out, int& out_len);

// ─── 实用工具 ────────────────────────────────────────────────
void apply_hann_window(float* frame, int len);

#endif // AUDIO_UTILS_H
