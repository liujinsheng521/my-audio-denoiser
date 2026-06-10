#include "audio_utils.h"
#include <cmath>
#include <cstring>
#include <fstream>
#include <algorithm>
#include <cstdint>

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

// ─── Hann 窗 ─────────────────────────────────────────────────
void apply_hann_window(float* frame, int len) {
    for (int i = 0; i < len; i++)
        frame[i] *= 0.5f * (1.0f - cosf(2.0f * M_PI * i / (len - 1)));
}

// ─── WAV 读取（16-bit PCM 单声道） ────────────────────────────
bool read_wav(const std::string& path, std::vector<float>& audio, int& sr) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) return false;

    // 读取 RIFF 头
    char riff[12];
    file.read(riff, 12);
    if (riff[0] != 'R' || riff[1] != 'I' || riff[2] != 'F' || riff[3] != 'F') return false;
    if (riff[8] != 'W' || riff[9] != 'A' || riff[10] != 'V' || riff[11] != 'E') return false;

    // 逐块扫描，找到 fmt 和 data 块
    uint16_t num_channels = 0, bits_per_sample = 0;
    uint32_t data_size = 0;
    sr = 0;
    char chunk_hdr[8];

    while (file.read(chunk_hdr, 8)) {
        uint32_t chunk_size = *(uint32_t*)(chunk_hdr + 4);

        if (memcmp(chunk_hdr, "fmt ", 4) == 0 && sr == 0) {
            // fmt 块 : format_tag(2) + channels(2) + sample_rate(4) + byte_rate(4) + block_align(2) + bits_per_sample(2)
            char fmt[16];
            uint32_t read_size = chunk_size > 16 ? 16 : chunk_size;
            file.read(fmt, read_size);
            if (read_size < 16) return false;  // 太短不合法
            uint16_t audio_format = *(uint16_t*)(fmt);
            if (audio_format != 1) return false;  // 仅支持 PCM
            num_channels = *(uint16_t*)(fmt + 2);
            sr = *(int*)(fmt + 4);
            bits_per_sample = *(uint16_t*)(fmt + 14);
            // 跳过 fmt 块剩余字节
            if (chunk_size > 16) file.seekg(chunk_size - 16, std::ios::cur);
        } else if (memcmp(chunk_hdr, "data", 4) == 0) {
            data_size = chunk_size;
            break;
        } else {
            // 跳过其他块
            file.seekg(chunk_size, std::ios::cur);
        }
    }

    if (sr == 0 || data_size == 0 || num_channels != 1 || bits_per_sample != 16)
        return false;

    int num_samples = data_size / 2;
    audio.resize(num_samples);
    for (int i = 0; i < num_samples; i++) {
        int16_t sample;
        file.read(reinterpret_cast<char*>(&sample), 2);
        audio[i] = sample / 32768.0f;
    }
    return true;
}

// ─── WAV 写入（16-bit PCM 单声道） ────────────────────────────
bool write_wav(const std::string& path, const float* audio, int len, int sr) {
    std::ofstream file(path, std::ios::binary);
    if (!file.is_open()) return false;

    int data_size = len * 2;
    int file_size = 36 + data_size;

    auto write32 = [&](uint32_t v) { file.write((char*)&v, 4); };
    auto write16 = [&](uint16_t v) { file.write((char*)&v, 2); };

    file.write("RIFF", 4); write32(file_size - 8);
    file.write("WAVE", 4);
    file.write("fmt ", 4); write32(16);
    write16(1);                // PCM
    write16(1);                // 单声道
    write32(sr);              // 采样率
    write32(sr * 2);          // 字节率
    write16(2);               // block align
    write16(16);              // bits per sample
    file.write("data", 4); write32(data_size);

    for (int i = 0; i < len; i++) {
        int16_t sample = (int16_t)(std::max(-1.0f, std::min(1.0f, audio[i])) * 32767);
        file.write((char*)&sample, 2);
    }
    return true;
}

// ─── 预计算 DFT 旋转因子表（避免每帧重复算三角函数） ─────────
class DftTable {
public:
    int n_fft;
    int n_bins;
    std::vector<float> cos_tab;
    std::vector<float> sin_tab;

    DftTable(int n_fft_) : n_fft(n_fft_), n_bins(n_fft_ / 2 + 1),
            cos_tab(n_bins * n_fft_), sin_tab(n_bins * n_fft_) {
        for (int k = 0; k < n_bins; k++) {
            for (int n = 0; n < n_fft; n++) {
                float angle = 2.0f * M_PI * k * n / n_fft;
                cos_tab[k * n_fft + n] = cosf(angle);
                sin_tab[k * n_fft + n] = sinf(angle);
            }
        }
    }
};

static const DftTable s_dft(N_FFT);

// ─── 快速 DFT（查表版） ──────────────────────────────────────
static void dft_frame_fast(const float* frame, float* mag, float* phase, int n_fft) {
    int n_bins = n_fft / 2 + 1;
    for (int k = 0; k < n_bins; k++) {
        float real = 0, imag = 0;
        const float* cos_row = &s_dft.cos_tab[k * n_fft];
        const float* sin_row = &s_dft.sin_tab[k * n_fft];
        for (int n = 0; n < n_fft; n++) {
            real += frame[n] * cos_row[n];
            imag -= frame[n] * sin_row[n];
        }
        if (mag)   mag[k] = sqrtf(real * real + imag * imag);
        if (phase) phase[k] = atan2f(imag, real);
    }
}

// ─── 快速 iDFT（查表版 + re/im 提前计算） ────────────────────
// 处理实数信号的共轭对称性: k=1..N/2-1 需要 ×2
// x[n] = (X[0] + 2*ΣRe(X[k]*exp(j2πkn/N)) + X[N/2]*(-1)^n) / N
static void idft_frame_fast(const float* mag, const float* phase, float* out, int n_fft) {
    int n_bins = n_fft / 2 + 1;
    // 提前计算 re[k] = mag[k]*cos(phase[k]), im[k] = mag[k]*sin(phase[k])
    float re[201], im[201];
    for (int k = 0; k < n_bins; k++) {
        float c = cosf(phase[k]), s = sinf(phase[k]);
        re[k] = mag[k] * c;
        im[k] = mag[k] * s;
    }
    float nyquist = re[n_bins - 1];  // X[N/2] * (-1)^n, 但 (-1)^n 在 n 循环中计算
    for (int n = 0; n < n_fft; n++) {
        float val = 0;
        // k=1..N/2-1: 2 * Re(X[k] * exp(j2πkn/N))
        for (int k = 1; k < n_bins - 1; k++) {
            val += re[k] * s_dft.cos_tab[k * n_fft + n]
                 - im[k] * s_dft.sin_tab[k * n_fft + n];
        }
        val = 2.0f * val;              // 共轭对称因子
        val += re[0];                   // DC: X[0] * exp(j0) = X[0]
        val += nyquist * cosf(M_PI * n); // Nyquist: X[N/2] * (-1)^n
        out[n] = val / n_fft;
    }
}

// ─── STFT ────────────────────────────────────────────────────
void stft_magnitude(const float* wav, int len,
                    float* mag_out, float* phase_out, int& n_frames) {
    int pad = WIN_SIZE / 2;
    int padded_len = len + 2 * pad;
    std::vector<float> padded(padded_len, 0);
    memcpy(padded.data() + pad, wav, len * sizeof(float));

    // reflect padding
    for (int i = 0; i < pad; i++) {
        padded[i] = padded[2 * pad - i];
        padded[padded_len - 1 - i] = padded[padded_len - 1 - 2 * pad + i];
    }

    n_frames = (padded_len - WIN_SIZE) / HOP_SIZE + 1;

    std::vector<float> frame(WIN_SIZE);
    for (int t = 0; t < n_frames; t++) {
        int start = t * HOP_SIZE;
        memcpy(frame.data(), padded.data() + start, WIN_SIZE * sizeof(float));
        apply_hann_window(frame.data(), WIN_SIZE);

        float mag_bin[N_FREQ_BINS], phase_bin[N_FREQ_BINS];
        dft_frame_fast(frame.data(), mag_bin, phase_bin, N_FFT);

        for (int k = 0; k < N_FREQ_BINS; k++) {
            mag_out[k * n_frames + t] = powf(mag_bin[k], COMPRESS_FACTOR);
            if (phase_out)
                phase_out[k * n_frames + t] = phase_bin[k];
        }
    }
}

// ─── iSTFT ───────────────────────────────────────────────────
void istft(const float* mag, const float* phase, int n_frames,
           float* wav_out, int& out_len) {
    int expected_len = (n_frames - 1) * HOP_SIZE + WIN_SIZE;
    std::vector<float> out(expected_len, 0);
    std::vector<float> overlap(expected_len, 0);

    // Hann window squared for COLA
    std::vector<float> hann(WIN_SIZE);
    for (int i = 0; i < WIN_SIZE; i++)
        hann[i] = 0.5f * (1.0f - cosf(2.0f * M_PI * i / (WIN_SIZE - 1)));
    std::vector<float> hann_sq(WIN_SIZE);
    for (int i = 0; i < WIN_SIZE; i++)
        hann_sq[i] = hann[i] * hann[i];

    for (int t = 0; t < n_frames; t++) {
        float mag_bin[N_FREQ_BINS], phase_bin[N_FREQ_BINS];
        for (int k = 0; k < N_FREQ_BINS; k++) {
            mag_bin[k] = powf(mag[k * n_frames + t], 1.0f / COMPRESS_FACTOR);
            phase_bin[k] = phase[k * n_frames + t];
        }

        float frame[WIN_SIZE];
        idft_frame_fast(mag_bin, phase_bin, frame, N_FFT);

        int start = t * HOP_SIZE;
        for (int i = 0; i < WIN_SIZE; i++) {
            out[start + i] += frame[i] * hann[i];
            overlap[start + i] += hann_sq[i];
        }
    }

    for (int i = 0; i < expected_len; i++)
        wav_out[i] = (overlap[i] > 1e-10f) ? out[i] / overlap[i] : 0;

    int pad = WIN_SIZE / 2;
    out_len = expected_len - 2 * pad;
    memmove(wav_out, wav_out + pad, out_len * sizeof(float));
}
