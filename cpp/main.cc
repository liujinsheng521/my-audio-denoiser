/*
 * RK3588 NPU 语音降噪推理
 *
 * 用法:
 *   ./rknn_denoiser model.rknn input.wav output.wav
 *
 * 流程:
 *   1. 读取 16kHz 单声道 WAV
 *   2. STFT → 压缩幅度谱 [201, T]
 *   3. 分帧 (100帧/chunk) 送入 NPU → 掩码
 *   4. 掩码 × 幅度 → iSTFT (用带噪相位) → 输出 WAV
 */

#include "denoiser.h"
#include "audio_utils.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <chrono>
#include <cstring>

int main(int argc, char* argv[]) {
    if (argc < 3) {
        fprintf(stderr, "用法: %s model.rknn input.wav [output.wav]\n", argv[0]);
        return 1;
    }

    const char* model_path = argv[1];
    const char* input_path = argv[2];
    const char* output_path = (argc > 3) ? argv[3] : "output.wav";

    printf("=== RK3588 语音降噪 ===\n");
    printf("模型: %s\n", model_path);
    printf("输入: %s\n", input_path);
    printf("输出: %s\n", output_path);

    // ── 读取音频 ──
    std::vector<float> wav;
    int sr;
    if (!read_wav(input_path, wav, sr)) {
        fprintf(stderr, "错误: 无法读取 WAV 文件 (要求 16kHz/单声道/16-bit)\n");
        return 1;
    }
    if (sr != SAMPLE_RATE) {
        fprintf(stderr, "错误: 需要 %dHz, 实际 %dHz\n", SAMPLE_RATE, sr);
        return 1;
    }
    printf("音频: %d samples (%.1fs)\n", (int)wav.size(), wav.size() / (float)sr);

    // ── 归一化到 0dBFS（与训练 + PC 推理一致） ──────────
    float max_abs = 0;
    for (float s : wav) max_abs = std::max(max_abs, std::abs(s));
    if (max_abs > 1e-6f) {
        for (float& s : wav) s /= max_abs;
    }

    // ── STFT ──
    int n_frames;
    int mag_size = N_FREQ_BINS * (wav.size() / HOP_SIZE + WIN_SIZE / HOP_SIZE + 2);
    std::vector<float> mag(mag_size);
    std::vector<float> phase(mag_size);

    auto t0 = std::chrono::steady_clock::now();
    stft_magnitude(wav.data(), wav.size(), mag.data(), phase.data(), n_frames);
    auto t1 = std::chrono::steady_clock::now();
    float stft_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    printf("STFT: %d frames (%.1fms)\n", n_frames, stft_ms);

    // ── NPU 推理 ──
    Denoiser denoiser;
    if (denoiser.init(model_path) != 0) {
        fprintf(stderr, "错误: 模型初始化失败\n");
        return 1;
    }

    const int CHUNK = 100;  // 与训练一致
    int T = n_frames;
    std::vector<float> enhanced_mag(N_FREQ_BINS * T);

    auto t2 = std::chrono::steady_clock::now();
    float infer_total = 0;

    for (int start = 0; start < T; start += CHUNK) {
        int cur = std::min(CHUNK, T - start);
        std::vector<float> chunk(N_FREQ_BINS * CHUNK, 0);

        // 复制当前块（不足则补零）
        // chunk 布局: [F, T] = freq_major * CHUNK + time_minor
        // NHWC [1, H=201, W=100, C=1] 内存布局 = H*W + W = freq*100 + time
        // 两者完全一致，直接传入 chunk 即可，无需转换
        for (int k = 0; k < N_FREQ_BINS; k++)
            memcpy(&chunk[k * CHUNK], &mag[k * T + start], cur * sizeof(float));

        std::vector<float> mask(N_FREQ_BINS * CHUNK);

        auto ti0 = std::chrono::steady_clock::now();
        int ret = denoiser.inference(chunk.data(), mask.data(), N_FREQ_BINS, CHUNK);
        auto ti1 = std::chrono::steady_clock::now();
        infer_total += std::chrono::duration<float, std::milli>(ti1 - ti0).count();

        if (ret != 0) {
            fprintf(stderr, "推理失败 at chunk %d\n", start / CHUNK);
            return 1;
        }

        // 应用掩码: mask 是 NHWC 输出 [1,H=201,W=100,C=1]，内存布局 = H*W + W = freq*100 + time
        // 所以 mask[k * CHUNK + t] = 频率 k, 帧 t 的掩码值
        // 用 std::max(m, 0.0f) 保证 mask 非负（量化后可能略低于 0）
        for (int k = 0; k < N_FREQ_BINS; k++)
            for (int t = 0; t < cur; t++) {
                float m = std::max(0.0f, mask[k * CHUNK + t]);
                enhanced_mag[k * T + (start + t)] = mag[k * T + (start + t)] * m;
            }



    }


    auto t3 = std::chrono::steady_clock::now();
    float infer_ms = std::chrono::duration<float, std::milli>(t3 - t2).count();
    printf("NPU 推理: %.1fms (%.1fms/chunk, %d chunks)\n",
           infer_total, infer_total / ((T + CHUNK - 1) / CHUNK), (T + CHUNK - 1) / CHUNK);
    printf("总处理: %.1fms\n", infer_ms);

    denoiser.release();

    // ── iSTFT ──
    std::vector<float> enhanced_wav((T - 1) * HOP_SIZE + WIN_SIZE);
    int out_len;
    auto t4 = std::chrono::steady_clock::now();
    istft(enhanced_mag.data(), phase.data(), T, enhanced_wav.data(), out_len);
    auto t5 = std::chrono::steady_clock::now();
    float istft_ms = std::chrono::duration<float, std::milli>(t5 - t4).count();
    printf("iSTFT: %.1fms\n", istft_ms);

    // ── 写入输出 ──
    if (!write_wav(output_path, enhanced_wav.data(), out_len, SAMPLE_RATE)) {
        fprintf(stderr, "错误: 无法写入 %s\n", output_path);
        return 1;
    }
    printf("✅ 输出: %s (%.1fs)\n", output_path, out_len / (float)SAMPLE_RATE);

    float total_ms = std::chrono::duration<float, std::milli>(t5 - t0).count();
    float audio_len_ms = wav.size() / (float)SAMPLE_RATE * 1000;
    printf("总耗时: %.1fms (音频 %.0fms, RTF=%.2f)\n",
           total_ms, audio_len_ms, total_ms / audio_len_ms);

    return 0;
}
