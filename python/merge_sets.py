"""Merge several feature files (feats, offsets, spk) into one feature folder for train_sv.py.
Speaker ids of each source are shifted, so speakers of different sources are never treated as the same person.
dev / test are copied from the given files (usually the original feature set), so results stay comparable with older models.

A training file may end with @N: keep only speakers with at least N clips in it, e.g. features_m5/train.npz@10

Example: add all speakers of the Taiwanese Mandarin (zh-TW) set to training
python merge_sets.py --out features_mixtw \\
  --train features_mix/train.npz features_tw/train.npz \\
          features_tw/dev.npz features_tw/test.npz \\
  --dev features_mix/dev.npz --test features_mix/test.npz"""
import argparse, os, shutil
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", nargs="+", required=True, help=".npz files merged into the training set")
    ap.add_argument("--dev", required=True)
    ap.add_argument("--test", required=True)
    a = ap.parse_args()
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    feats, offs, spk = [], [np.zeros(1, np.int64)], []
    n_frames = n_spk = 0
    for spec in a.train:
        p, _, mc = spec.partition("@")
        min_clips = int(mc) if mc else 1
        d = np.load(os.path.expanduser(p))
        F, O, S = d["feats"], d["offsets"].astype(np.int64), d["spk"].astype(np.int64)
        assert O[0] == 0 and O[-1] == len(F) and len(O) == len(S) + 1, "unexpected format: %s" % p
        if min_clips > 1:                                   # keep speakers with at least min_clips clips
            ids, cnt = np.unique(S, return_counts=True)
            keep = np.isin(S, ids[cnt >= min_clips])
            idx = np.where(keep)[0]
            lens = O[idx + 1] - O[idx]
            F = np.concatenate([F[O[i]:O[i + 1]] for i in idx]) if len(idx) else F[:0]
            O = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
            S = S[idx]
        _, S_local = np.unique(S, return_inverse=True)              # 0..k-1 within this file
        feats.append(F)
        offs.append(O[1:] + n_frames)
        spk.append(S_local + n_spk)
        print("  %-55s %6d clips  %5d speakers%s" % (p, len(S), S_local.max() + 1,
                                          "  (at least %d clips)" % min_clips if min_clips > 1 else ""))
        n_frames += len(F)
        n_spk += int(S_local.max()) + 1
    F = np.concatenate(feats)
    np.savez(os.path.join(out, "train.npz"), feats=F, offsets=np.concatenate(offs), spk=np.concatenate(spk))
    for split, src in (("dev", a.dev), ("test", a.test)):
        shutil.copyfile(os.path.expanduser(src), os.path.join(out, split + ".npz"))
    print("training set: %d clips / %d speakers  -> %s  (dev / test copied)" % (sum(len(s) for s in spk), n_spk, out))


if __name__ == "__main__":
    main()
