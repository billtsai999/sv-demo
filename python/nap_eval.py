"""
NAP (nuisance attribute projection): remove the embedding directions in which the SAME person moves when the
microphone is near vs far, learned from real people. In firmware it is one extra 128 x 128 matrix
(P = I - U U^T) applied to the embedding before scoring.

Sources (--set DIR:NEAR:FAR[,FAR...], repeatable; DIR holds a kd.npz with grp / cond / cond_names):
  kd_set:ami_ihm:ami_sdm                               AMI: headset vs table microphone, SAME utterance (pairs)
  himia_set:himia_near:himia_p2,himia_p5,himia_p6      HI-MIA: HI-FI mic vs arrays at 1 / 3 / 5 m
Nuisance vectors: for consecutive near/far pairs of the same person (AMI) the difference of the pair; otherwise
each far clip minus the mean of that person's near clips (HI-MIA). All sets are pooled.

1) learn U from half of the people of every set, check on the other half
2) write P for each k (learned from ALL people) to <run-dir>/<prefix>_k<k>.npy for SV_PROJ / --proj

    python nap_eval.py --run-dir runs/v1xpd80 --set kd_set:ami_ihm:ami_sdm --prefix nap --k 2,3,4,6,8
    python nap_eval.py --run-dir runs/v1xpd80 --set himia_set:himia_near:himia_p2,himia_p5,himia_p6 --prefix nap_himia
    python nap_eval.py --run-dir runs/v1xpd80 --set kd_set:ami_ihm:ami_sdm \\
        --set himia_set:himia_near:himia_p2,himia_p5,himia_p6 --prefix nap_both
(the old --kd-dir DIR still works and means --set DIR:ami_ihm:ami_sdm)
"""
import argparse
import os
from collections import defaultdict

import numpy as np


def drop_stats(E, spk, near):
    """same person near-near / far-far, near<->far, different people (unit embeddings)"""
    S = E @ E.T
    same = spk[:, None] == spk[None, :]
    nn = near[:, None] & near[None, :]
    ff = ~near[:, None] & ~near[None, :]
    nf = near[:, None] != near[None, :]
    iu = np.triu(np.ones_like(S, bool), 1)
    within = S[same & iu & (nn | ff)].mean()
    cross = S[same & iu & nf].mean()
    imp = S[~same & iu].mean()
    imp99 = np.percentile(S[~same & iu], 99)
    return within, cross, imp, imp99, (within - cross) / (within - imp)


def projector(D, k):
    if k == 0:
        return np.eye(D.shape[1], dtype=np.float32)
    w, V = np.linalg.eigh(D.T @ D / len(D))
    U = V[:, np.argsort(w)[::-1][:k]]
    return (np.eye(D.shape[1]) - U @ U.T).astype(np.float32)


def apply(P, E):
    X = E @ P.T
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


class Source:
    def __init__(self, spec, em, max_eval, rng, tag):
        d, near, far = spec.split(":")
        z = np.load(os.path.join(os.path.expanduser(d), "kd.npz"))
        cn = [str(c) for c in z["cond_names"]]
        self.near = {cn.index(near)}
        self.far = {cn.index(f) for f in far.split(",")}
        grp, cond, feats, offs = z["grp"], z["cond"], z["feats"], z["offsets"]
        idx = [i for i in range(len(grp)) if cond[i] in self.near | self.far]
        print("%s: embedding %d clips ..." % (d, len(idx)), flush=True)
        self.E = {i: em.embed_lm(feats[offs[i]:offs[i + 1]].astype(np.float32)) for i in idx}
        self.grp = {i: int(grp[i]) for i in idx}
        self.isnear = {i: cond[i] in self.near for i in idx}
        self.pairs = [i for i in idx[:-1] if cond[i] in self.near and cond[i + 1] in self.far
                      and grp[i] == grp[i + 1] and (i + 1) in self.E]
        if len(self.pairs) < 0.9 * sum(1 for i in idx if cond[i] in self.near):
            self.pairs = []                           # not stored as near/far pairs (HI-MIA): use speaker means
        people = sorted(set(self.grp.values()))
        self.half = set(rng.permutation(people)[: len(people) // 2].tolist())
        self.tag, self.max_eval, self.rng = tag, max_eval, rng
        print("  %d people, %d near / %d far clips, %s" % (
            len(people), sum(self.isnear.values()), len(idx) - sum(self.isnear.values()),
            "%d same-utterance pairs" % len(self.pairs) if self.pairs else "speaker-mean differences"))

    def nuisance(self, which):
        """which: 'train' (half), 'all'"""
        keep = (lambda g: g in self.half) if which == "train" else (lambda g: True)
        if self.pairs:
            return [self.E[i + 1] - self.E[i] for i in self.pairs if keep(self.grp[i])]
        near_mean = defaultdict(list)
        for i, g in self.grp.items():
            if self.isnear[i] and keep(g):
                near_mean[g].append(self.E[i])
        near_mean = {g: np.mean(v, axis=0) for g, v in near_mean.items()}
        return [self.E[i] - near_mean[g] for i, g in self.grp.items()
                if not self.isnear[i] and g in near_mean]

    def heldout(self):
        ids = [i for i, g in self.grp.items() if g not in self.half]
        if len(ids) > self.max_eval:
            ids = list(self.rng.choice(ids, self.max_eval, replace=False))
        return (np.stack([self.E[i] for i in ids]), np.array([self.grp[i] for i in ids]),
                np.array([self.isnear[i] for i in ids]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--set", action="append", default=[], help="DIR:NEAR_COND:FAR_COND[,FAR_COND...]")
    ap.add_argument("--kd-dir", default="", help="old form: same as --set DIR:ami_ihm:ami_sdm")
    ap.add_argument("--k", default="2,3,4,6,8")
    ap.add_argument("--prefix", default="nap", help="output file name: <run-dir>/<prefix>_k<k>.npy")
    ap.add_argument("--max-eval", type=int, default=3000, help="held-out clips per set for the check")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sets = list(a.set) + (["%s:ami_ihm:ami_sdm" % a.kd_dir] if a.kd_dir else [])
    if not sets:
        raise SystemExit("give --set (or --kd-dir)")
    from room_eval import Embedder
    em = Embedder(os.path.expanduser(a.run_dir))
    rng = np.random.default_rng(a.seed)
    srcs = [Source(s, em, a.max_eval, rng, os.path.basename(os.path.normpath(s.split(":")[0]))) for s in sets]

    Dtr = np.stack([d for s in srcs for d in s.nuisance("train")])
    ks = [0] + [int(k) for k in a.k.split(",")]
    print("\nlearned on half of the people (%d nuisance vectors), checked on the other half (raw cosine)" % len(Dtr))
    for s in srcs:
        E, spk, near = s.heldout()
        print("--- %s" % s.tag)
        print("%4s %9s %9s %9s %10s %10s" % ("k", "within", "near-far", "others", "others99", "drop"))
        for k in ks:
            w, c, i, i99, d = drop_stats(apply(projector(Dtr, k), E), spk, near)
            print("%4d %9.3f %9.3f %9.3f %10.3f %10.2f" % (k, w, c, i, i99, d))

    Dall = np.stack([d for s in srcs for d in s.nuisance("all")])
    for k in ks[1:]:
        np.save(os.path.join(os.path.expanduser(a.run_dir), "%s_k%d.npy" % (a.prefix, k)), projector(Dall, k))
    print("\nP written: %s/%s_k{%s}.npy  (use: SV_PROJ=... or big_model_eval.py --proj)" % (a.run_dir, a.prefix, a.k))


if __name__ == "__main__":
    main()
