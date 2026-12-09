"""
HI-MIA (OpenSLR 85) -> near / far wake-word clips of real people, for NAP (nap_eval.py) and for training.

File names: <speakerID>_<pointID>_<micID>_<speed><uttID>.wav
  pointID 7 = HI-FI microphone (close), 2 / 5 / 6 = circular arrays (far, 1 / 3 / 5 m; which is which is not given)
  micID: one channel of the array (any one is enough here); speed S / N / F (slow / normal / fast)
The same utterance is not matched across points by name (the uttIDs differ), so NAP uses speaker means
(nap_eval.py --set ... handles it).

Reads the .tar.gz archives ONCE as a stream (no extraction); the file lists (tar tzf > *_list.txt) choose the clips.
Every clip becomes the board window: 1.6 s ending 0.5 s after the end of the speech (like prep_tts.dmic_examples).

    python prep_himia.py --out himia_set --per-point 40 \\
        --tar himia/train.tar.gz himia/dev.tar.gz --list himia/train_list.txt himia/dev_list.txt
-> himia_set/kd.npz     (feats, offsets, grp, cond, grp_names, cond_names)  for nap_eval.py / kd_stats.py
   himia_set/train.npz  (feats, offsets, spk, paths)                        for merge_sets.py
"""
import argparse
import io
import os
import re
import tarfile
from collections import defaultdict

import numpy as np
from scipy.io import wavfile

import frontend as fe
from room_eval import utterances

SR = 16000
WINDOW = 25840
RE_NAME = re.compile(r"^(SV\d{4})_(\d)_(\d{2})_([SNF])(\d+)\.wav$")
COND = {"7": "himia_near", "2": "himia_p2", "5": "himia_p5", "6": "himia_p6"}


def board_window(x):
    """1.6 s ending 0.5 s after the speech (energy based); falls back to the loudest part"""
    seg = utterances(x.astype(np.float32))
    if seg:
        stop = min(len(x), seg[-1][1] + int(0.5 * SR))
    else:
        hop, win = 160, 400
        n = 1 + (len(x) - win) // hop
        if n < 1:
            return None
        e = np.array([np.mean(x[i * hop:i * hop + win] ** 2) for i in range(n)])
        stop = min(len(x), int(np.argmax(e)) * hop + int(0.8 * SR))
    w = x[max(0, stop - WINDOW):stop]
    if len(w) < WINDOW:
        q = x[: int(0.1 * SR)] if len(x) >= int(0.1 * SR) else np.zeros(int(0.1 * SR))
        w = np.concatenate([np.tile(q, (WINDOW - len(w)) // len(q) + 1)[: WINDOW - len(w)], w])
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tar", nargs="+", required=True)
    ap.add_argument("--list", nargs="+", required=True, help="tar tzf listings, same order as --tar")
    ap.add_argument("--per-point", type=int, default=40, help="clips per speaker and point (7, 2, 5, 6)")
    ap.add_argument("--points", default="7,2,5,6")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    points = a.points.split(",")

    pool = defaultdict(list)                          # (speaker, point) -> file names
    for lst in a.list:
        for line in open(os.path.expanduser(lst), encoding="utf-8"):
            m = RE_NAME.match(os.path.basename(line.strip()))
            if m and m.group(2) in points:
                pool[(m.group(1), m.group(2))].append(os.path.basename(line.strip()))
    wanted = {}
    for (spk, pt), names in pool.items():
        by_utt = {}                                   # one channel per utterance
        for n in rng.permutation(names):
            by_utt.setdefault(RE_NAME.match(n).group(5), n)
        pick = list(by_utt.values())
        for n in rng.permutation(pick)[: a.per_point]:
            wanted[n] = (spk, pt)
    spks = sorted({s for s, _ in pool})
    print("%d speakers; %d clips chosen (%s per speaker and point)" % (len(spks), len(wanted), a.per_point))

    clips, n_bad, n_seen = [], 0, 0
    for t in a.tar:
        print("reading", t, flush=True)
        with tarfile.open(os.path.expanduser(t), "r|gz") as tf:
            for m in tf:
                base = os.path.basename(m.name)
                if not m.isfile() or base not in wanted:
                    continue
                n_seen += 1
                try:
                    sr, x = wavfile.read(io.BytesIO(tf.extractfile(m).read()))
                    x = x.astype(np.float64)
                    if x.ndim > 1:
                        x = x.mean(axis=1)
                    x /= 32768.0 if np.abs(x).max() > 1.5 else 1.0
                    if sr != SR:
                        from math import gcd
                        from scipy.signal import resample_poly
                        g = gcd(int(sr), SR)
                        x = resample_poly(x, SR // g, int(sr) // g)
                    w = board_window(x)
                except Exception:
                    w = None
                if w is None:
                    n_bad += 1
                    continue
                spk, pt = wanted[base]
                clips.append((spk, COND[pt], base, fe.logmel(w.astype(np.float32)).astype(np.float16)))
                if n_seen % 2000 == 0:
                    print("  %d / %d" % (n_seen, len(wanted)), flush=True)
    print("%d clips converted, %d unreadable / silent" % (len(clips), n_bad))

    names = sorted({c[0] for c in clips})
    gid = {g: i for i, g in enumerate(names)}
    conds = [COND[p] for p in points]
    cid = {c: i for i, c in enumerate(conds)}
    feats = [c[3] for c in clips]
    offs = np.zeros(len(feats) + 1, np.int64)
    offs[1:] = np.cumsum([f.shape[0] for f in feats])
    F = np.concatenate(feats)
    grp = np.array([gid[c[0]] for c in clips], np.int32)
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "kd.npz"), feats=F, offsets=offs, grp=grp,
             cond=np.array([cid[c[1]] for c in clips], np.int32), grp_names=np.array(names),
             cond_names=np.array(conds))
    np.savez(os.path.join(out, "train.npz"), feats=F, offsets=offs, spk=grp,
             paths=np.array(["himia:" + c[2] for c in clips]))
    print("-> %s/kd.npz and train.npz: %d clips of %d speakers; %s" % (
        out, len(clips), len(names), ", ".join("%s %d" % (c, sum(x[1] == c for x in clips)) for c in conds)))


if __name__ == "__main__":
    main()
