"""Feature front end (log-mel). Shared by training, own recordings and the comparison with the device.
After changing CFG, run the preprocessing again, otherwise the features do not match."""
from math import gcd
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

CFG = dict(sr=16000, win_ms=25, step_ms=10, n_fft=512,
           n_mels=40, fmin=20.0, fmax=7600.0, eps=1e-6)

_fb_cache = {}

def _hz2mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)

def _mel2hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

def mel_filterbank(cfg=CFG):
    key = (cfg["sr"], cfg["n_fft"], cfg["n_mels"], cfg["fmin"], cfg["fmax"])
    if key in _fb_cache:
        return _fb_cache[key]
    n_bins = cfg["n_fft"] // 2 + 1
    hz = _mel2hz(np.linspace(_hz2mel(cfg["fmin"]), _hz2mel(cfg["fmax"]),
                             cfg["n_mels"] + 2))
    freqs = np.linspace(0, cfg["sr"] / 2, n_bins)
    fb = np.zeros((cfg["n_mels"], n_bins), dtype=np.float32)
    for i in range(cfg["n_mels"]):
        lo, ce, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (freqs - lo) / (ce - lo)
        down = (hi - freqs) / (hi - ce)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    _fb_cache[key] = fb
    return fb

def load_audio(path, sr=16000):
    """Read an audio file -> mono float32 -> resample to sr."""
    x, fs = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if fs != sr:
        g = gcd(int(fs), int(sr))
        x = resample_poly(x, sr // g, fs // g).astype(np.float32)
    return x

def trim_silence(x, sr=16000, frame_ms=20, rel=0.03, pad_ms=100):
    """Trim leading/trailing silence (RMS threshold relative to the loudest part)."""
    n = int(sr * frame_ms / 1000)
    m = len(x) // n
    if m < 2:
        return x
    rms = np.sqrt((x[:m * n].reshape(m, n) ** 2).mean(axis=1))
    idx = np.where(rms > rms.max() * rel)[0]
    if len(idx) == 0:
        return x
    pad = int(pad_ms / frame_ms)
    a = max(0, idx[0] - pad)
    b = min(m, idx[-1] + 1 + pad)
    return x[a * n:b * n]

def logmel(x, cfg=CFG):
    """x: float32 waveform (sample rate cfg['sr']) -> log-mel of shape (frames, n_mels)."""
    win = int(cfg["sr"] * cfg["win_ms"] / 1000)
    hop = int(cfg["sr"] * cfg["step_ms"] / 1000)
    if len(x) < win:
        return np.zeros((0, cfg["n_mels"]), np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    w = np.hanning(win).astype(np.float32)
    spec = np.fft.rfft(frames * w, n=cfg["n_fft"], axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    mel = power @ mel_filterbank(cfg).T
    return np.log(mel + cfg["eps"]).astype(np.float32)
