"""
音频处理工具函数：STFT / iSTFT / 幅度谱提取

提供两套实现:
  - numpy 版本: 用于 RKNN 推理前后处理（CPU 侧）
  - PyTorch 版本: 用于训练（可微分）

参数与 ZipEnhancer 保持一致:
  N_FFT   = 400
  HOP_SIZE = 100
  WIN_SIZE = 400
  COMPRESS_FACTOR = 0.3  # 幅度压缩因子
"""
import numpy as np
import torch
import torch.nn.functional as F

# ─── 常量 ──────────────────────────────────────────────────────
N_FFT = 400
HOP_SIZE = 100
WIN_SIZE = 400
COMPRESS_FACTOR = 0.3


def _hann_window(size: int) -> np.ndarray:
    """生成 Hann 窗"""
    return 0.5 * (1 - np.cos(2 * np.pi * np.arange(size) / (size - 1)))


# ──────────────── NumPy 实现（CPU 前后处理） ────────────────────


def stft_magnitude_np(wav: np.ndarray) -> np.ndarray:
    """
    对 1D 波形做 STFT，返回幅度谱

    Args:
        wav: 1D float32 数组, [T]

    Returns:
        mag: 2D float32 数组, [F, T_frame]
             其中 F = N_FFT // 2 + 1 = 201
    """
    wav = wav.astype(np.float64)
    window = _hann_window(WIN_SIZE).astype(np.float64)

    pad = WIN_SIZE // 2
    wav = np.pad(wav, (pad, pad), mode='reflect')

    T = len(wav)
    n_frames = (T - WIN_SIZE) // HOP_SIZE + 1

    mag_list = []
    for t in range(n_frames):
        start = t * HOP_SIZE
        frame = wav[start:start + WIN_SIZE] * window

        # FFT
        spec = np.fft.rfft(frame, n=N_FFT)
        mag = np.abs(spec)
        mag_list.append(mag)

    mag = np.stack(mag_list, axis=1)  # [F, T]
    mag = np.power(mag, COMPRESS_FACTOR).astype(np.float32)
    return mag


def istft_np(mag: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """
    幅度谱 + 相位谱 → 波形 (iSTFT)

    Args:
        mag:  幅度谱 [F, T], float32
        phase: 相位谱 [F, T], float32

    Returns:
        wav: 1D float32 数组, [T_samples]
    """
    mag = np.power(mag, 1.0 / COMPRESS_FACTOR)
    window = _hann_window(WIN_SIZE).astype(np.float64)

    # 重建复数谱
    spec = mag * np.exp(1j * phase)

    n_frames = mag.shape[1]
    expected_len = (n_frames - 1) * HOP_SIZE + WIN_SIZE
    wav = np.zeros(expected_len, dtype=np.float64)
    overlap = np.zeros(expected_len, dtype=np.float64)

    for t in range(n_frames):
        start = t * HOP_SIZE
        frame = np.fft.irfft(spec[:, t], n=N_FFT)[:WIN_SIZE].real
        frame = frame * window
        wav[start:start + WIN_SIZE] += frame
        overlap[start:start + WIN_SIZE] += window * window  # Hann² COLA

    # 归一化 (Hann + 75% overlap → sum(Hann²) 恒定)
    overlap = np.where(overlap > 1e-10, overlap, 1.0)
    wav = wav / overlap

    # 去除 padding
    pad = WIN_SIZE // 2
    wav = wav[pad:-pad] if pad > 0 else wav

    return wav.astype(np.float32)


def compute_phase_np(wav: np.ndarray) -> np.ndarray:
    """
    计算相位谱

    Args:
        wav: 1D float32 数组, [T]

    Returns:
        phase: 2D float32 数组, [F, T_frame]
    """
    wav = wav.astype(np.float64)
    window = _hann_window(WIN_SIZE).astype(np.float64)

    pad = WIN_SIZE // 2
    wav = np.pad(wav, (pad, pad), mode='reflect')

    T = len(wav)
    n_frames = (T - WIN_SIZE) // HOP_SIZE + 1

    phase_list = []
    for t in range(n_frames):
        start = t * HOP_SIZE
        frame = wav[start:start + WIN_SIZE] * window
        spec = np.fft.rfft(frame, n=N_FFT)
        phase = np.angle(spec)
        phase_list.append(phase)

    return np.stack(phase_list, axis=1).astype(np.float32)  # [F, T]


# ──────────────── PyTorch 实现（训练用，可微分） ────────────────


def stft_magnitude_torch(wav: torch.Tensor) -> torch.Tensor:
    """
    Args:
        wav: [B, T] float32

    Returns:
        mag: [B, 1, F, T_frame] float32
    """
    B = wav.shape[0]
    window = torch.hann_window(WIN_SIZE, device=wav.device)

    spec = torch.stft(
        wav,
        n_fft=N_FFT,
        hop_length=HOP_SIZE,
        win_length=WIN_SIZE,
        window=window,
        center=True,
        pad_mode='reflect',
        normalized=False,
        return_complex=True,
    )
    # spec: [B, F, T]
    mag = torch.abs(spec)  # [B, F, T]
    mag = torch.pow(mag, COMPRESS_FACTOR)
    return mag.unsqueeze(1)  # [B, 1, F, T]


def istft_torch(mag: torch.Tensor, noisy_spec: torch.Tensor) -> torch.Tensor:
    """
    用增强的幅度 + 带噪相位重建波形

    Args:
        mag: 增强幅度 [B, 1, F, T]
        noisy_spec: 带噪复数谱 [B, F, T, 2] (real, imag)

    Returns:
        wav: [B, T]
    """
    B = mag.shape[0]
    mag = mag.squeeze(1)  # [B, F, T]
    mag = torch.pow(mag, 1.0 / COMPRESS_FACTOR)

    # 使用带噪相位
    noisy_real = noisy_spec[..., 0]
    noisy_imag = noisy_spec[..., 1]
    noisy_phase = torch.atan2(noisy_imag, noisy_real + 1e-10)

    # 重建复数谱
    real = mag * torch.cos(noisy_phase)
    imag = mag * torch.sin(noisy_phase)
    complex_spec = torch.complex(real, imag)

    window = torch.hann_window(WIN_SIZE, device=mag.device)
    wav = torch.istft(
        complex_spec,
        n_fft=N_FFT,
        hop_length=HOP_SIZE,
        win_length=WIN_SIZE,
        window=window,
        center=True,
    )
    return wav


def stft_complex_torch(wav: torch.Tensor) -> torch.Tensor:
    """
    返回复数 STFT 谱，用于训练中的相位保留

    Args:
        wav: [B, T]

    Returns:
        spec: [B, F, T, 2] (real, imag)
    """
    window = torch.hann_window(WIN_SIZE, device=wav.device)
    spec = torch.stft(
        wav,
        n_fft=N_FFT,
        hop_length=HOP_SIZE,
        win_length=WIN_SIZE,
        window=window,
        center=True,
        pad_mode='reflect',
        normalized=False,
        return_complex=True,
    )
    # [B, F, T] complex → [B, F, T, 2]
    return torch.view_as_real(spec)
