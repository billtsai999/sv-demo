"""Convert room impulse responses (RIR, e.g. the simulated RIRs of OpenSLR 26) into per-frame, per-mel-band energy kernels
that train_sv.py uses to simulate reverberation on log-mel (convolution over time in the energy domain).
Split into train / test by ROOM (the RIR's folder): evaluation rooms are never seen in training.
Usage: python prep_rir.py --rir sim_rir --out rir_feats"""
import argparse, glob, os
import numpy as np
import frontend as fe


def rir_kernel(x, cfg=fe.CFG, max_sec=1.0):
    """RIR waveform -> (frames, 40) energy kernel, with the front end's 25 ms Hann window, 10 ms hop and mel filters."""
    sr = cfg["sr"]
    peak = int(np.argmax(np.abs(x)))
    x = x[max(0, peak - int(0.001 * sr)):]                 # start 1 ms before the direct sound
    x = x[: int(max_sec * sr)]
    win = int(sr * cfg["win_ms"] / 1000)
    hop = int(sr * cfg["step_ms"] / 1000)
    if len(x) < win:
        x = np.concatenate([x, np.zeros(win - len(x), np.float32)])
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    spec = np.fft.rfft(frames * np.hanning(win).astype(np.float32), n=cfg["n_fft"], axis=1)
    power = (spec.real ** 2 + spec.imag ** 2) @ fe.mel_filterbank(cfg).T          # (K, 40)
    power = power / max(float(power[0].mean()), 1e-20)                             # the direct-sound frame is about 1
    k = len(power)                                                                 # drop the nearly-zero frames at the end
    while k > 1 and power[k - 1].max() < 1e-6:
        k -= 1
    return power[:k].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rir", required=True, help="folder with RIR wav files (searched recursively)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-frac", type=float, default=0.15, help="fraction of rooms kept for evaluation")
    ap.add_argument("--max-files", type=int, default=4000, help="use at most this many RIRs (random sample)")
    ap.add_argument("--max-sec", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    src = os.path.expanduser(a.rir)
    files = sorted(glob.glob(os.path.join(src, "**", "*.wav"), recursive=True))
    if not files:
        raise SystemExit("no wav found: %s" % src)
    rng = np.random.default_rng(a.seed)
    rooms = sorted({os.path.dirname(f) for f in files})
    rooms = [rooms[i] for i in rng.permutation(len(rooms))]
    n_test = max(1, int(round(len(rooms) * a.test_frac)))
    test_rooms = set(rooms[:n_test])
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    for split in ("train", "test"):
        lst = [f for f in files if (os.path.dirname(f) in test_rooms) == (split == "test")]
        cap = a.max_files if split == "train" else max(1, int(a.max_files * a.test_frac))
        if len(lst) > cap:
            lst = [lst[i] for i in sorted(rng.choice(len(lst), cap, replace=False))]
        ks, offs = [], [0]
        for f in lst:
            k = rir_kernel(fe.load_audio(f, fe.CFG["sr"]), max_sec=a.max_sec)
            ks.append(k)
            offs.append(offs[-1] + len(k))
        F = np.concatenate(ks)
        np.savez(os.path.join(out, split + ".npz"), feats=F, offsets=np.array(offs, np.int64),
                 names=np.array([os.path.relpath(f, src) for f in lst]))
        lens = np.diff(offs)
        print("[%s] %d RIRs from %d rooms, median kernel length %d frames (%.0f ms)"
              % (split, len(lst), len({os.path.dirname(f) for f in lst}), int(np.median(lens)), 10 * np.median(lens)))
    print("saved to", out)


if __name__ == "__main__":
    main()
