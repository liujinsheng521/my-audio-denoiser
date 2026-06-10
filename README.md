# my_audio — 轻量级语音降噪 (RK3588 NPU 部署)

基于**全卷积 CRN** 的语音降噪项目，在 **RK3588 NPU** 上实现实时推理。模型仅 **~15K 参数**，采用频域 IRM (Ideal Ratio Mask) 回归方案。

---

## 目录

- [项目特色](#项目特色)
- [快速开始](#快速开始)
- [训练](#训练)
- [PC 端推理](#pc-端推理)
- [RKNN 转换与评估](#rknn-转换与评估)
- [板端 C++ 部署](#板端-c-部署)
- [模型架构](#模型架构)
- [评估结果](#评估结果)
- [文件说明](#文件说明)
- [音频参数](#音频参数)

---

## 项目特色

- **轻量全卷积** — 无 LSTM，3 阶段膨胀卷积时序建模 (d=1, 2, 4)，参数量仅 ~15K
- **频域 IRM 回归** — 直接回归 Ideal Ratio Mask，MSE + L1 + 幅度重建多目标损失
- **在线数据混合** — 随机的干净/噪声混合策略，提高泛化能力
- **RK3588 NPU 推理** — Python PC 仿真 + C++ 板端部署两套方案
- **查表 DFT** — C++ 端预计算旋转因子表，避免运行时重复计算三角函数
- **两版训练** — Conv50 模型与 DEMAND 噪声双版本可选

## 快速开始

### 环境要求

- Python 3.8+ (推荐 3.10)
- PyTorch ≥ 1.12
- RKNN-Toolkit2 ≥ 2.0.0b0
- soundfile, pystoi, pesq (评估时使用)

### 安装

```bash
# 激活虚拟环境（如有）
source venv/bin/activate

# 安装依赖
pip install torch soundfile numpy
pip install pystoi pesq  # 评估用
```

## 训练

使用 LibriSpeech 干净语音和噪声文件在线混合训练：

```bash
python train_direct.py \
    --clean_dir ./data/librispeech_clean/LibriSpeech \
    --noise_dir ./data/noises_expanded \
    --epochs 50 \
    --batch_size 4 \
    --checkpoint ./checkpoint_demand
```

### 可选参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--clean_dir` | `./data/librispeech_clean/LibriSpeech` | 干净语音目录 |
| `--noise_dir` | `./data/noises/` | 噪声文件目录 |
| `--epochs` | `50` | 训练轮数 |
| `--batch_size` | `4` | 批次大小 |
| `--lr` | `1e-3` | 学习率 |
| `--chunk_frames` | `200` | 每帧帧数 |
| `--snr_low` | `-5` | SNR 下限 (dB) |
| `--snr_high` | `5` | SNR 上限 (dB) |
| `--max_files` | `None` | 限制训练文件数 |

训练完成后自动导出 TorchScript 模型 (`model_crn.pt`)。

## PC 端推理

```bash
python infer.py input.wav [output.wav]
```

不指定输出路径时，自动生成 `输入文件名_enhanced.wav`。

### 推理流程

1. 读取 16kHz 单声道 WAV，归一化到 [-1, 1]
2. STFT → 压缩幅度谱 [201, T]
3. 滑动窗口分帧 (100 帧/chunk) 送入模型
4. 模型输出 Sigmoid 掩码 → 与幅度相乘
5. iSTFT（带噪相位重建）→ 输出 WAV

## RKNN 转换与评估

将训练好的模型转换为 RKNN 格式并在 RK3588 上评估 PESQ/STOI：

```bash
python batch_eval.py \
    --ckpt ./checkpoint_demand/best.pt \
    --test_dir ./noisy_test_dns/ \
    --ref_dir ./data/ICASSP_2021_DNS_Challenge/target/
```

### 可选参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--pt` | `./checkpoint/model_crn.pt` | TorchScript 模型路径 |
| `--ckpt` | `None` | PyTorch checkpoint（替代 --pt） |
| `--test_dir` | `./noisy_test_dns/` | 测试带噪语音目录 |
| `--ref_dir` | `./data/ICASSP_2021_DNS_Challenge/target/` | 参考干净语音目录 |
| `--out_dir` | `./eval_output/` | 输出目录 |
| `--no_quant` | `False` | 不使用 INT8 量化 |

### RKNN 转换流程

1. 加载 TorchScript → `rknn.load_pytorch()`
2. 生成 INT8 校准数据 → `dataset.txt`
3. `rknn.build(do_quantization=True)` → 导出 `.rknn`
4. `rknn.init_runtime()` PC 仿真推理
5. 逐条计算 PESQ / STOI

## 板端 C++ 部署

### 交叉编译

```bash
cd cpp/
./build-linux.sh -t rk3588 -a aarch64
```

要求：
- 交叉编译器: `aarch64-none-linux-gnu-g++` (ARM GCC 10.2+)
- RKNN runtime: `rknpu2` (SDK 中提供)

脚本会自动将所需文件安装到 `cpp/install/` 目录。

### 板端运行

```bash
# 将 install 目录复制到板子
scp -r cpp/install/* user@board:/path/to/denoiser/

# 板子上运行
./rknn_denoiser model/denoiser.rknn input.wav output.wav
```

### C++ 端与 Python 端一致性

- 相同的 STFT/iSTFT 参数 (N_FFT=400, HOP=100, WIN=400, COMPRESS_FACTOR=0.3)
- 相同的分帧策略 (100 帧/chunk，不足补零)
- 相同的 NHWC 输入布局 [1, H=201, W=100, C=1]
- 预处理后输出 RTF 用于性能评估

## 模型架构

```
Input: [B, 1, F=201, T]  压缩幅度谱
  │
  ├─ Conv2D(1→16, 3×3) + PReLU          # FreqBlock 输入投影
  │
  ├─ 阶段 1
  │   ├─ TC-Block(16, d=1)              # 时间膨胀卷积
  │   ├─ TC-Block(16, d=2)
  │   ├─ TC-Block(16, d=4)
  │   └─ FreqBlock(16→32)
  │
  ├─ 阶段 2
  │   ├─ TC-Block(32, d=1)
  │   ├─ TC-Block(32, d=2)
  │   ├─ TC-Block(32, d=4)
  │   └─ FreqBlock(32→32)
  │
  ├─ 阶段 3 (+ 残差连接阶段1)
  │   ├─ TC-Block(32, d=1)
  │   ├─ TC-Block(32, d=2)
  │   ├─ TC-Block(32, d=4)
  │   └─ FreqBlock(32→16) + 输入残差
  │
  └─ Conv2D(16→1, 3×3) + Sigmoid
      │
Output: [B, 1, F=201, T]  掩码 [0, 1]
```

**TC-Block** 结构：Depthwise Conv2D(1×3) + LayerNorm + PReLU + 残差连接，仅在时间轴卷积，保留频率分辨率。

## 评估结果

运行 `batch_eval.py` 后输出示例：

```
=== 汇总 (N 个样本) ===
PESQ: x.xxx ± x.xxx
STOI: x.xxx ± x.xxx
推理: 总计 x.xs, 平均 x.xxs/文件
```

C++ 端输出示例：

```
NPU 推理: xxx.xms (x.xms/chunk, N chunks)
总耗时: xxx.xms (音频 xxxxms, RTF=x.xx)
```

## 文件说明

| 文件 | 说明 |
|------|------|
| `train_direct.py` | 训练脚本（IRM 回归 + 多目标损失） |
| `infer.py` | PC 端 PyTorch 推理 |
| `batch_eval.py` | RKNN 转换 + 批量评估（PESQ/STOI） |
| `models/denoiser_crn.py` | DenoiserCRN + TCBlock + FreqBlock 定义 |
| `models/audio_utils.py` | STFT/iSTFT NumPy + PyTorch 双版本实现 |
| `cpp/main.cc` | 板端推理主程序 |
| `cpp/denoiser.h/.cc` | RKNN 推理封装类 |
| `cpp/audio_utils.h/.cc` | WAV 读写 + 查表 DFT STFT/iSTFT |
| `cpp/CMakeLists.txt` | CMake 构建配置 |
| `cpp/build-linux.sh` | 交叉编译脚本 |

## 音频参数

| 参数 | 值 | 说明 |
|------|-----|------|
| 采样率 | 16 kHz | 所有音频统一 |
| N_FFT | 400 | FFT 点数 |
| HOP_SIZE | 100 | 帧移 (6.25ms) |
| WIN_SIZE | 400 | 帧长 (25ms) |
| 频点数 | 201 | N_FFT/2 + 1 |
| 压缩因子 | 0.3 | 幅度压缩 `|X|^0.3` |
| 推理块大小 | 100 帧 | 分帧推理，不足补零 |

---

## 许可

本项目为 RKNN-Toolkit2 示例项目，遵循 Rockchip 开源许可协议。
