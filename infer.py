"""
用法:  python infer.py 输入.wav [输出.wav]
默认输出: 输入_enhanced.wav
"""
import sys, torch, soundfile as sf, numpy as np
from models.denoiser_crn import DenoiserCRN
from models.audio_utils import stft_magnitude_torch, istft_np, compute_phase_np

in_path = sys.argv[1]
out_path = sys.argv[2] if len(sys.argv) > 2 else in_path.replace('.wav', '_enhanced.wav')

model = DenoiserCRN().eval()
model.load_state_dict(torch.load('checkpoint_demand/best.pt', map_location='cpu'))

noisy, sr = sf.read(in_path)
noisy = noisy.astype(np.float32) / (np.max(np.abs(noisy)) + 1e-6)
noisy_t = torch.from_numpy(noisy).float().unsqueeze(0)
mag = stft_magnitude_torch(noisy_t)

frames = []
with torch.no_grad():
    for start in range(0, mag.shape[-1], 100):
        end = min(start + 100, mag.shape[-1])
        chunk = mag[..., start:end]
        if chunk.shape[-1] < 100:
            p = torch.zeros(1, 1, 201, 100)
            p[..., :chunk.shape[-1]] = chunk; chunk = p
        mask = model(chunk)
        frames.append(mag[..., start:end] * mask[..., :end - start])

emag = torch.cat(frames, dim=-1).squeeze().numpy()
phase = compute_phase_np(noisy)
mt = min(emag.shape[1], phase.shape[1])
ewav = istft_np(emag[:, :mt], phase[:, :mt])
sf.write(out_path, (ewav * 32768).astype(np.int16), sr)
print(f'✅ {in_path} → {out_path}')
