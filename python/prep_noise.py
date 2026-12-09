"""Precompute log-mel features of a noise database (e.g. MUSAN noise) for feature-domain noise augmentation in train_sv.py.
Split by FILE into train (mixed in during training) and test (noisy evaluation only), so the evaluation noise was never heard in training.
Usage: python prep_noise.py --noise musan/noise --out noise_feats

Files re-recorded with the board's DMIC (already split into train/ and test/ folders):
  python prep_noise.py --noise musan_dmic/noise --out noise_feats_dmic \
      --split-dirs --gain-db 24
  --split-dirs: files under a test folder are for evaluation, the rest for training
  --gain-db:    board recordings are quiet: amplify like the board front end (only moves the log floor, no clipping)
  --floor-db / --min-above: keep only 1 s segments at least min-above dB above the board's noise floor;
                otherwise segments that are almost only microphone self-noise become an unrealistic loud hiss"""
import argparse, glob, os
import numpy as np
import frontend as fe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", required=True, help="folder with noise wav files (searched recursively)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-frac", type=float, default=0.15, help="fraction of files kept for evaluation")
    ap.add_argument("--min-sec", type=float, default=0.5)
    ap.add_argument("--max-sec", type=float, default=60.0, help="use at most this many seconds of each file")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-dirs", action="store_true", help="train/test given by train/ and test/ folders in the path")
    ap.add_argument("--gain-db", type=float, default=0.0, help="digital gain before the features (24 for board recordings)")
    ap.add_argument("--min-rms", type=float, default=1e-4, help="after the gain, files with an RMS below this are skipped as silent")
    ap.add_argument("--floor-db", type=float, default=None, help="noise floor of the recording device (dBFS, before gain), e.g. -75")
    ap.add_argument("--min-above", type=float, default=15.0, help="keep a segment only if its mean power is this many dB above the floor")
    a = ap.parse_args()
    src = os.path.expanduser(a.noise)
    files = sorted(glob.glob(os.path.join(src, "**", "*.wav"), recursive=True))
    if not files:
        raise SystemExit("no wav found: %s" % src)
    rng = np.random.default_rng(a.seed)
    files = [files[i] for i in rng.permutation(len(files))]
    if a.split_dirs:
        is_test = [("test" in os.path.relpath(f, src).replace("\\", "/").split("/")[:-1]) for f in files]
        files = [f for f, t in zip(files, is_test) if t] + [f for f, t in zip(files, is_test) if not t]
        n_test = sum(is_test)
        if n_test == 0:
            raise SystemExit("--split-dirs: no files in a test folder")
    else:
        n_test = max(1, int(round(len(files) * a.test_frac)))
    gain = 10 ** (a.gain_db / 20.0)
    stats = {"kept": 0.0, "total": 0.0}
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    sr = fe.CFG["sr"]
    for split, lst in (("train", files[n_test:]), ("test", files[:n_test])):
        feats, offs, names, skipped = [], [0], [], 0
        for k, f in enumerate(lst):
            x = fe.load_audio(f, sr)[: int(a.max_sec * sr)] * gain
            if len(x) < a.min_sec * sr or np.sqrt(np.mean(x ** 2)) < a.min_rms:
                skipped += 1
                continue
            lm = fe.logmel(x)
            if a.floor_db is not None:                      # keep 1 s segments well above the device floor
                n = len(lm)
                pf = np.array([np.mean(x[t * 160:t * 160 + 400] ** 2) for t in range(n)])
                thr = 10 ** ((a.floor_db + a.min_above) / 10.0) * gain ** 2
                keep = [range(i, min(i + 100, n)) for i in range(0, n, 100) if pf[i:i + 100].mean() >= thr]
                kept_s = sum(len(r) for r in keep) / 100.0
                stats["kept"] += kept_s
                stats["total"] += n / 100.0
                if kept_s < a.min_sec:
                    skipped += 1
                    continue
                lm = lm[np.concatenate([np.array(list(r)) for r in keep])]
            feats.append(lm)
            offs.append(offs[-1] + len(lm))
            names.append(os.path.relpath(f, src))
            if (k + 1) % 100 == 0:
                print("  %s: %d / %d" % (split, k + 1, len(lst)), flush=True)
        F = np.concatenate(feats).astype(np.float32)
        np.savez(os.path.join(out, split + ".npz"), feats=F, offsets=np.array(offs, np.int64), names=np.array(names))
        print("[%s] %d files (%d skipped: too short or silent), %.2f h" % (split, len(names), skipped, len(F) / 100 / 3600))
    if a.floor_db is not None and stats["total"]:
        print("part more than %.0f dB above the floor: %.1f%% (%.1f / %.1f min)" % (a.min_above, 100 * stats["kept"] / stats["total"],
                                                         stats["kept"] / 60, stats["total"] / 60))
    print("saved to", out)


if __name__ == "__main__":
    main()
