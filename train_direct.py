"""
直接训练 Conv-LSTM CRN 降噪（IRM 掩码回归 + SI-SNR 辅助）

核心改动:
  - 训练目标从 "noisy_mag*mask → clean_mag" 改为 "mask → clean_mag/noisy_mag"
  - IRM (Ideal Ratio Mask) 目标直接告诉模型每个 T-F 频点的最优抑制比
  - 常数 mask 的 IRM loss 很高 → 模型被迫做频选降噪

用法:
  python train_direct.py --clean_dir ./data/librispeech_clean/LibriSpeech \
                         --noise_dir ./data/noises_expanded \
                         --epochs 20 --batch_size 4
"""
import argparse
import glob
import os
import random
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from models.denoiser_crn import DenoiserCRN

# ─── 参数 ────────────────────────────────────────────────────
SAMPLE_RATE = 16000
N_FFT = 400
HOP_SIZE = 100
WIN_SIZE = 400
COMPRESS_FACTOR = 0.3
N_FREQ_BINS = N_FFT // 2 + 1  # 201


def load_wav(path, sr=16000):
    """加载 WAV，确保单声道 16kHz，归一化到 [-1,1]"""
    wav, sr_ = sf.read(path)
    if sr_ != sr:
        raise ValueError(f'采样率 {sr_} != {sr}')
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = wav / (np.max(np.abs(wav)) + 1e-6)
    return wav.astype(np.float32)


def mix_audio(clean, noise, snr_db):
    """将 clean 和 noise 按 SNR 混合"""
    min_len = min(len(clean), len(noise))
    clean = clean[:min_len]
    noise = noise[:min_len]
    noise = noise / (np.max(np.abs(noise)) + 1e-6)

    energy_clean = np.sum(clean ** 2)
    energy_noise = np.sum(noise ** 2) + 1e-10
    target_noise_energy = energy_clean * (10 ** (-snr_db / 10))
    noise_scale = np.sqrt(target_noise_energy / energy_noise)

    noisy = clean + noise_scale * noise
    noisy = noisy / (np.max(np.abs(noisy)) + 1e-6)
    return noisy.astype(np.float32)


# ─── SI-SNR 损失（可选辅助） ─────────────────────────────────

def si_snr_loss(est, target, eps=1e-8):
    """SI-SNR loss, return scalar (越小越好)"""
    dot = (est * target).sum(dim=1, keepdim=True)
    target_norm = (target * target).sum(dim=1, keepdim=True) + eps
    s_target = dot / target_norm * target
    e_noise = est - s_target
    s_pow = (s_target * s_target).sum(dim=1)
    e_pow = (e_noise * e_noise).sum(dim=1)
    si_snr = 10 * torch.log10(s_pow / (e_pow + eps) + eps)
    return -si_snr.mean()


# ─── 数据集 ──────────────────────────────────────────────────


class DenoisingDataset(Dataset):
    """
    在线混合数据集
    返回: (noisy_mag, clean_mag) 压缩幅度谱 [1, F, T]
    """

    def __init__(self, clean_files, noise_files, chunk_frames=200,
                 snr_range=(-5, 5)):
        self.clean_files = clean_files
        self.noise_files = noise_files
        self.chunk_frames = chunk_frames
        self.snr_range = snr_range
        self._cache_clean = {}

    def __len__(self):
        return len(self.clean_files)

    def __getitem__(self, idx):
        np.random.seed(None)

        # 1. 加载干净语音
        clean_path = self.clean_files[idx % len(self.clean_files)]
        if clean_path in self._cache_clean:
            clean = self._cache_clean[clean_path]
        else:
            clean = load_wav(clean_path)
            if len(self._cache_clean) > 200:
                self._cache_clean.pop(next(iter(self._cache_clean)))
            self._cache_clean[clean_path] = clean

        # 2. 随机选噪声
        noise_path = random.choice(self.noise_files)
        noise = load_wav(noise_path)

        # 3. 随机 SNR
        snr_db = random.uniform(*self.snr_range)

        # 4. 混合
        noisy = mix_audio(clean, noise, snr_db)

        # 5. 随机裁剪 chunk
        chunk_len = self.chunk_frames * HOP_SIZE + WIN_SIZE
        T_min = min(len(clean), len(noisy))
        max_start = max(0, T_min - chunk_len)
        if max_start > 0:
            start = np.random.randint(0, max_start)
        else:
            start = 0

        noisy_chunk = noisy[start:start + chunk_len]
        clean_chunk = clean[start:start + chunk_len]

        # 6. STFT → 压缩幅度谱
        window = np.hanning(WIN_SIZE).astype(np.float32)
        n_frames = self.chunk_frames

        noisy_mag = np.zeros((N_FREQ_BINS, n_frames), dtype=np.float32)
        clean_mag = np.zeros((N_FREQ_BINS, n_frames), dtype=np.float32)

        for t in range(n_frames):
            s = t * HOP_SIZE
            noisy_frame = noisy_chunk[s:s + WIN_SIZE] * window
            clean_frame = clean_chunk[s:s + WIN_SIZE] * window
            noisy_mag[:, t] = np.abs(np.fft.rfft(noisy_frame, n=N_FFT))
            clean_mag[:, t] = np.abs(np.fft.rfft(clean_frame, n=N_FFT))

        # 幅度压缩
        noisy_mag = np.power(noisy_mag + 1e-7, COMPRESS_FACTOR)
        clean_mag = np.power(clean_mag + 1e-7, COMPRESS_FACTOR)

        return (noisy_mag[np.newaxis, :, :],      # [1, F, T]
                clean_mag[np.newaxis, :, :])       # [1, F, T]


# ─── 训练 ──────────────────────────────────────────────────────


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0
    n_batch = 0

    for noisy_mag, clean_mag in loader:
        noisy_mag = noisy_mag.to(device)   # [B, 1, F, T]
        clean_mag = clean_mag.to(device)   # [B, 1, F, T]

        # 1. IRM 训练目标: target_mask = clean / noisy (clamped [0,1])
        target_mask = clean_mag / (noisy_mag + 1e-7)
        target_mask = target_mask.clamp(0.0, 1.0)

        # 2. 模型预测掩码 [B, 1, F, T]
        pred_mask = model(noisy_mag)

        # 3. 主损失: MSE + L1 在 mask 上（直接回归 IRM 目标）
        loss_mse = nn.functional.mse_loss(pred_mask, target_mask)
        loss_l1 = nn.functional.l1_loss(pred_mask, target_mask)

        # 4. 辅助: 重建幅度谱的损失
        enhanced = noisy_mag * pred_mask
        loss_recon = nn.functional.l1_loss(enhanced, clean_mag)

        # 5. 总损失: 权重调优
        loss = loss_mse + 0.5 * loss_l1 + 0.2 * loss_recon

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        optimizer.step()

        total_loss += loss.item()
        n_batch += 1

    return total_loss / n_batch


def main():
    parser = argparse.ArgumentParser(description='直接训练降噪 (IRM)')
    parser.add_argument('--clean_dir', type=str,
                        default='./data/librispeech_clean/LibriSpeech')
    parser.add_argument('--noise_dir', type=str,
                        default='./data/noises/')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--chunk_frames', type=int, default=200)
    parser.add_argument('--snr_low', type=int, default=-5)
    parser.add_argument('--snr_high', type=int, default=5)
    parser.add_argument('--max_files', type=int, default=None)
    parser.add_argument('--checkpoint', type=str, default='./checkpoint_direct')
    args = parser.parse_args()

    os.makedirs(args.checkpoint, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'设备: {device}')

    # ── 数据 ──
    clean_files = sorted(glob.glob(os.path.join(args.clean_dir, '**/*.wav'),
                                   recursive=True))
    noise_files = sorted(glob.glob(os.path.join(args.noise_dir, '*.wav')))

    if not clean_files or not noise_files:
        print('错误: 未找到音频文件')
        return 1

    if args.max_files:
        random.seed(42)
        clean_files = random.sample(clean_files, min(args.max_files, len(clean_files)))

    print(f'干净语音: {len(clean_files)} 个文件')
    print(f'噪声: {len(noise_files)} 个文件')
    print(f'SNR 范围: [{args.snr_low}, {args.snr_high}] dB')

    dataset = DenoisingDataset(clean_files, noise_files,
                               chunk_frames=args.chunk_frames,
                               snr_range=(args.snr_low, args.snr_high))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, pin_memory=True)

    # ── 模型 ──
    model = DenoiserCRN().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'参数量: {n_params:,} ({n_params/1e6:.2f}M)')

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6)

    # ── 训练循环 ──
    print(f'开始训练 ({args.epochs} epochs, loss=IRM MSE)...')
    best_loss = float('inf')

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, loader, optimizer, device)
        scheduler.step()

        print(f'Epoch {epoch:3d}/{args.epochs}  loss={train_loss:.6f}  '
              f'lr={optimizer.param_groups[0]["lr"]:.2e}')

        if train_loss < best_loss:
            best_loss = train_loss
            torch.save(model.state_dict(),
                       os.path.join(args.checkpoint, 'best.pt'))
            print(f'  → best (loss={best_loss:.6f})')

        if epoch % 10 == 0 or epoch == args.epochs:
            torch.save(model.state_dict(),
                       os.path.join(args.checkpoint, f'epoch_{epoch}.pt'))

    # ── 导出 TorchScript ──
    model.eval()
    example = torch.randn(1, 1, N_FREQ_BINS, args.chunk_frames).to(device)
    traced = torch.jit.trace(model, example)
    traced.save(os.path.join(args.checkpoint, 'model_crn.pt'))
    print(f'训练完成! best_loss={best_loss:.6f}')

    return 0


if __name__ == '__main__':
    exit(main())
