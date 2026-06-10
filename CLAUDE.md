# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

语音降噪（Denoiser）项目，基于轻量全卷积 CRN 模型（~15K 参数），部署在 **RK3588 NPU** 上实现实时降噪。

**核心架构：** 频域 IRM (Ideal Ratio Mask) 回归。输入为压缩幅度谱 [B, 1, F=201, T]，输出 Sigmoid 掩码 [0,1]，与带噪幅度相乘后经 iSTFT 重建波形。

## 目录结构

```
my_audio/
├── train_direct.py          # 训练脚本（IRM MSE + L1 + 重建损失）
├── infer.py                 # PC 端 PyTorch 推理（滑动窗口分帧）
├── batch_eval.py            # RKNN 转换 + 批量评估（PESQ / STOI）
├── dataset_infer.txt        # RKNN 量化校准数据集索引
├── models/
│   ├── denoiser_crn.py      # 模型定义（DenoiserCRN + TCBlock + FreqBlock）
│   └── audio_utils.py       # STFT/iSTFT 的 NumPy 和 PyTorch 实现
├── data/
│   ├── librispeech_clean/   # LibriSpeech 干净语音
│   ├── noises_expanded/     # 噪声文件
│   ├── ICASSP_2021_DNS_Challenge/  # DNS Challenge 测试集
│   └── noise_download/      # DEMAND 噪声压缩包
├── checkpoint_conv50/       # Conv50 训练版本 checkpoints
├── checkpoint_demand/       # DEMAND 训练版本 checkpoints（含 .rknn 模型）
├── calib_infer/             # INT8 量化校准数据（.npy）
├── noisy_test_dns/          # DNS 测试集带噪语音
├── eval_demand_dns/         # 评估结果输出
├── test/                    # 测试音频文件
└── cpp/
    ├── main.cc              # 板端 C++ 推理入口
    ├── denoiser.h / .cc     # RKNN 推理封装（init/inference/release）
    ├── audio_utils.h / .cc  # WAV 读写、STFT/iSTFT（查表 DFT）
    ├── CMakeLists.txt       # 交叉编译 CMake
    ├── build-linux.sh       # 交叉编译脚本（aarch64）
    ├── build/               # 编译输出
    └── install/             # 部署目录（含 denoiser.rknn）
```

## 常用命令

### 训练
```bash
# 激活虚拟环境
source venv/bin/activate

# 训练（LibriSpeech + DEMAND 噪声）
python train_direct.py --clean_dir ./data/librispeech_clean/LibriSpeech \
                       --noise_dir ./data/noises_expanded \
                       --epochs 50 --batch_size 4
```

### PC 端推理
```bash
python infer.py test/speech_with_noise.wav output.wav
```

### RKNN 转换 + 批量评估
```bash
python batch_eval.py --ckpt ./checkpoint_demand/best.pt \
    --test_dir ./noisy_test_dns/ \
    --ref_dir ./data/ICASSP_2021_DNS_Challenge/target/
```

### C++ 交叉编译
```bash
cd cpp/
./build-linux.sh -t rk3588 -a aarch64
```

### 板端运行
```bash
./rknn_denoiser model/denoiser.rknn input.wav output.wav
```

## 模型架构

**DenoiserCRN（全卷积，无 LSTM）:**

| 模块 | 说明 |
|------|------|
| Input | [B, 1, 201, T] 压缩幅度谱 |
| TC-Block | 时间维度深度可分离膨胀卷积 (d=1,2,4)，残差连接 + LayerNorm + PReLU |
| FreqBlock | 空域 Conv2D(3×3) + LayerNorm + PReLU |
| Output | Conv2D(16→1, 3×3) + Sigmoid → [B, 1, 201, T] |

- 3 个阶段，每个阶段含 3 个 TC-Block + 1 个 FreqBlock
- 频率轴始终保持 201 分辨率，不下采样
- 等效感受野 ~32 帧 (~320ms @ 16kHz)
- 参数量 ~15K，推理速度是 CRN-LSTM 的 10-20x

## 音频参数

| 参数 | 值 |
|------|-----|
| 采样率 | 16 kHz |
| N_FFT | 400 |
| HOP_SIZE | 100 |
| WIN_SIZE | 400 |
| 频点数 | 201 |
| 幅度压缩因子 | 0.3 |
| 分帧推理 | 100 帧/chunk |

## 训练细节

- **训练目标:** IRM (Ideal Ratio Mask) = clean_mag / (noisy_mag + ε)，clamp [0,1]
- **损失函数:** MSE + 0.5×L1 (mask) + 0.2×L1 (重建幅度谱)
- **优化器:** AdamW (lr=1e-3, weight_decay=1e-5)
- **调度器:** CosineAnnealingLR (eta_min=1e-6)
- **梯度裁剪:** 3.0
- **在线混合:** 随机 SNR [-5, 5] dB
- **导出:** torch.jit.trace → TorchScript .pt

## 音频处理关键约定

- 波形归一化到 [-1, 1] 区间（0dBFS）
- STFT 使用 Hann 窗，反射填充
- iSTFT 使用 Hann² COLA 归一化 + 带噪相位重建
- C++ 端查表 DFT 替代 FFT（预计算 cos/sin 表 + 共轭对称优化）
- RKNN 推理输入布局：NHWC [1, H=201, W=100, C=1]，float32
- 分帧重叠 100 帧/chunk，不足补零

## 评估指标

- **PESQ** (perceptual evaluation of speech quality, WB mode)
- **STOI** (short-time objective intelligibility)
- **RTF** (real-time factor, C++ 端输出)
