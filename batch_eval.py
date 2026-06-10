"""
批量评估: 转换 RKNN → 推理整个测试集 → 计算 PESQ/STOI

用法:
  python batch_eval.py --ckpt ./checkpoint_150/best.pt \\
      --test_dir ./noisy_test_dns/ --ref_dir ./data/ICASSP_2021_DNS_Challenge/target/

注意: PC 仿真模式下不能用 load_rknn，需要完整转换流程。
"""
import argparse
import os
import glob
import time
import numpy as np
import soundfile as sf
from pystoi import stoi
from pesq import pesq
from rknn.api import RKNN

# 音频参数
SAMPLE_RATE = 16000
N_FFT = 400
HOP_SIZE = 100
WIN_SIZE = 400
COMPRESS_FACTOR = 0.3
N_FREQ_BINS = N_FFT // 2 + 1  # 201
CHUNK_FRAMES = 100

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INPUT = os.path.join(CUR_DIR,
    '../my_audio2/speech_zipenhancer_ans_multiloss_16k_base/examples/speech_with_noise.wav')


def load_audio(path, sr=16000):
    wav, sr_ = sf.read(path)
    if sr_ != sr:
        raise ValueError(f'需要 {sr}Hz, 实际 {sr_}Hz')
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = wav / (np.max(np.abs(wav)) + 1e-6)
    return wav.astype(np.float32)


def stft_magnitude_np(wav):
    """numpy STFT → 幅度谱 [F, T]"""
    pad = WIN_SIZE // 2
    wav_pad = np.pad(wav, (pad, pad), mode='reflect')
    hann = np.hanning(WIN_SIZE).astype(np.float64)
    T = (len(wav_pad) - WIN_SIZE) // HOP_SIZE + 1
    mag = np.zeros((N_FREQ_BINS, T), dtype=np.float64)
    for t in range(T):
        start = t * HOP_SIZE
        frame = wav_pad[start:start + WIN_SIZE] * hann
        spec = np.fft.rfft(frame)
        m = np.abs(spec)
        mag[:, t] = np.power(m, COMPRESS_FACTOR)
    return mag.astype(np.float32)


def istft_with_phase(enhanced_mag, noisy_wav):
    """iSTFT 用带噪相位重建波形"""
    pad = WIN_SIZE // 2
    wav_pad = np.pad(noisy_wav, (pad, pad), mode='reflect')
    wav_pad = wav_pad.astype(np.float64)
    hann = np.hanning(WIN_SIZE).astype(np.float64)
    n_frames = enhanced_mag.shape[1]
    expected_len = (n_frames - 1) * HOP_SIZE + WIN_SIZE

    out = np.zeros(expected_len, dtype=np.float64)
    overlap = np.zeros(expected_len, dtype=np.float64)

    for t in range(n_frames):
        start = t * HOP_SIZE
        frame = wav_pad[start:start + WIN_SIZE] * hann
        noisy_spec = np.fft.rfft(frame)
        phase = np.angle(noisy_spec)
        m = np.power(enhanced_mag[:, t], 1.0 / COMPRESS_FACTOR)
        enhanced_spec = m * np.exp(1j * phase)
        frame_out = np.fft.irfft(enhanced_spec).real * hann
        out[start:start + WIN_SIZE] += frame_out
        overlap[start:start + WIN_SIZE] += hann ** 2

    overlap[overlap < 1e-10] = 1.0
    out /= overlap
    return out[pad:pad + len(noisy_wav)]


def make_calibration_dataset(wav_dir, out_path='./dataset.txt', n=3):
    """生成 INT8 量化校准数据 (与 test.py 保持一致)"""
    calib_dir = os.path.join(CUR_DIR, 'calib_data')
    os.makedirs(calib_dir, exist_ok=True)

    # 清除旧校准数据
    for f in glob.glob(os.path.join(calib_dir, '*.npy')):
        os.remove(f)

    lines = []
    sources = []
    if os.path.exists(wav_dir):
        sources = sorted(glob.glob(os.path.join(wav_dir, '*.wav')))[:n]
    if not sources:
        sources = [DEFAULT_INPUT]

    for wp in sources:
        wav_arr = load_audio(wp)
        mag = stft_magnitude_np(wav_arr)
        T = mag.shape[1]
        for t_start in range(0, T, CHUNK_FRAMES):
            chunk = mag[:, t_start:t_start + CHUNK_FRAMES]
            if chunk.shape[1] < CHUNK_FRAMES:
                pad = np.zeros((N_FREQ_BINS, CHUNK_FRAMES), dtype=np.float32)
                pad[:, :chunk.shape[1]] = chunk
                chunk = pad
            # NCHW: [1, 1, F, T]
            chunk_4d = chunk[np.newaxis, np.newaxis, :, :]  # [1, 1, 201, 100]
            idx = len(lines)
            fp = os.path.join(calib_dir, f'calib_{idx}.npy')
            np.save(fp, chunk_4d)
            lines.append(fp)

    with open(out_path, 'w') as f:
        for fp in lines:
            f.write(fp + '\n')
    print(f'校准数据: {len(lines)} 个 chunk → {out_path}')


def infer_rknn(rknn, wav):
    """对单个 wav 用 RKNN 模型推理"""
    mag = stft_magnitude_np(wav)  # [F, T]
    T = mag.shape[1]
    enhanced_frames = []

    for start in range(0, T, CHUNK_FRAMES):
        cur = min(CHUNK_FRAMES, T - start)
        if cur < 10:
            break

        chunk = mag[:, start:start + cur]
        if cur < CHUNK_FRAMES:
            chunk_pad = np.zeros((N_FREQ_BINS, CHUNK_FRAMES), dtype=np.float32)
            chunk_pad[:, :cur] = chunk
            chunk = chunk_pad

        input_tensor = chunk[np.newaxis, :, :, np.newaxis].astype(np.float32)  # [1,F,T,1] NHWC
        outputs = rknn.inference(inputs=[input_tensor])
        mask = outputs[0].reshape(N_FREQ_BINS, CHUNK_FRAMES)[:, :cur]
        enhanced = mag[:, start:start + cur] * np.maximum(mask, 0.0)
        enhanced_frames.append(enhanced)

    enhanced_mag = np.concatenate(enhanced_frames, axis=1)
    return istft_with_phase(enhanced_mag, wav)


def convert_and_init(pt_path, rknn_path='./model_crn.rknn', do_quant=True):
    """转换 TorchScript → RKNN 并初始化 runtime"""
    rknn = RKNN(verbose=False)
    rknn.config(target_platform='rk3588',
                quantized_dtype='w8a8' if do_quant else 'w16a16i',
                mean_values=[], std_values=[])
    rknn.load_pytorch(model=pt_path, input_size_list=[[1, 1, N_FREQ_BINS, CHUNK_FRAMES]])  # NCHW
    # 校准数据
    make_calibration_dataset('./noisy_wavs/', './dataset.txt')
    rknn.build(do_quantization=do_quant, dataset='./dataset.txt')
    rknn.export_rknn(rknn_path)
    rknn.init_runtime()
    return rknn


def main():
    parser = argparse.ArgumentParser(description='批量评估')
    parser.add_argument('--pt', type=str, default='./checkpoint/model_crn.pt',
                        help='TorchScript 模型路径')
    parser.add_argument('--ckpt', type=str, default=None,
                        help='PyTorch checkpoint (替代 --pt)')
    parser.add_argument('--test_dir', type=str, default='./noisy_test_dns/')
    parser.add_argument('--ref_dir', type=str,
                        default='./data/ICASSP_2021_DNS_Challenge/target/')
    parser.add_argument('--out_dir', type=str, default='./eval_output/')
    parser.add_argument('--no_quant', action='store_true')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 确定 pt 路径: 优先用预导出 TorchScript, 避免 ONNX 导出不稳定
    pt_path = args.pt
    if args.ckpt and not os.path.exists(pt_path):
        # fallback: 从 checkpoint 导出 TorchScript
        from models.denoiser_crn import DenoiserCRN
        import torch
        model = DenoiserCRN()
        state = torch.load(args.ckpt, map_location='cpu')
        model.load_state_dict(state)
        model.eval()
        # 需要匹配 input_size_list 的 NHWC 转 NCHW
        example = torch.randn(1, 1, N_FREQ_BINS, CHUNK_FRAMES)
        traced = torch.jit.trace(model, example)
        pt_path = os.path.join(args.out_dir, '_tmp_model.pt')
        traced.save(pt_path)
        print(f'TorchScript 导出: {pt_path}')

    # 转换 + 初始化
    print(f'转换 RKNN: {pt_path}')
    t0 = time.time()
    rknn = convert_and_init(pt_path, './_eval_model.rknn', do_quant=not args.no_quant)
    print(f'转换完成: {time.time()-t0:.1f}s')

    # 收集测试文件
    test_files = sorted(glob.glob(os.path.join(args.test_dir, '*.wav')))
    ref_files = {}
    for f in glob.glob(os.path.join(args.ref_dir, '*.wav')):
        ref_files[os.path.splitext(os.path.basename(f))[0]] = f

    print(f'测试文件: {len(test_files)}')

    pesq_scores = []
    stoi_scores = []
    total_time = 0

    for i, test_path in enumerate(test_files):
        name = os.path.splitext(os.path.basename(test_path))[0]

        ref_key = None
        for rk in ref_files:
            if name.startswith(rk) or rk.startswith(name):
                ref_key = rk
                break
        if ref_key is None:
            print(f'  [{i+1}] {name}: 无参考文件, 跳过')
            continue

        wav, sr = sf.read(test_path)
        if sr != SAMPLE_RATE or wav.ndim > 1:
            continue
        ref_wav, _ = sf.read(ref_files[ref_key])
        if ref_wav.ndim > 1:
            ref_wav = ref_wav.mean(axis=1)

        t0 = time.time()
        enhanced = infer_rknn(rknn, wav)
        t = time.time() - t0
        total_time += t

        out_path = os.path.join(args.out_dir, f'{name}_enhanced.wav')
        sf.write(out_path, (enhanced * 32768).astype(np.int16), SAMPLE_RATE)

        min_len = min(len(enhanced), len(ref_wav))
        enhanced = enhanced[:min_len]
        ref_wav = ref_wav[:min_len]

        enhanced = enhanced / (np.max(np.abs(enhanced)) + 1e-6)
        ref_wav = ref_wav / (np.max(np.abs(ref_wav)) + 1e-6)

        p = None
        try:
            p = pesq(SAMPLE_RATE, ref_wav, enhanced, 'wb')
            pesq_scores.append(p)
        except Exception as e:
            print(f'  PESQ 失败: {e}')

        s = None
        try:
            s = stoi(ref_wav, enhanced, SAMPLE_RATE)
            stoi_scores.append(s)
        except Exception as e:
            print(f'  STOI 失败: {e}')

        p_str = f'{p:.3f}' if p else 'N/A'
        s_str = f'{s:.3f}' if s else 'N/A'
        print(f'  [{i+1}/{len(test_files)}] {name[:30]:30s} PESQ={p_str}  STOI={s_str}  {t:.2f}s')

    print(f'\n=== 汇总 ({len(pesq_scores)} 个样本) ===')
    if pesq_scores:
        print(f'PESQ: {np.mean(pesq_scores):.3f} ± {np.std(pesq_scores):.3f}')
    if stoi_scores:
        print(f'STOI: {np.mean(stoi_scores):.3f} ± {np.std(stoi_scores):.3f}')
    print(f'推理: 总计 {total_time:.1f}s, 平均 {total_time/len(pesq_scores):.2f}s/文件')

    rknn.release()
    os.remove('./_eval_model.rknn')
    if not args.ckpt:
        os.remove(pt_path)
    return 0


if __name__ == '__main__':
    exit(main())
