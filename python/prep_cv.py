"""Common Voice subset -> log-mel feature files (train/dev/test)."""
import argparse, csv, json, os, random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tqdm import tqdm
import frontend as fe

MIN_SEC = 1.6   # clips shorter than this after trimming silence are dropped

def work(a):
    path, max_sec = a
    try:
        sr = fe.CFG["sr"]
        x = fe.load_audio(path, sr)
        x = fe.trim_silence(x, sr)
        if len(x) < MIN_SEC * sr:
            return None
        x = x[: int(max_sec * sr)]
        return fe.logmel(x).astype(np.float16)
    except Exception:
        return None

def read_tsv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))

def select(rows, max_spk, per_spk, min_clips, seed):
    rng = random.Random(seed)
    by = defaultdict(list)
    for r in rows:
        by[r["client_id"]].append(r["path"])
    spk = sorted(s for s, v in by.items() if len(v) >= min_clips)
    rng.shuffle(spk)
    spk = spk[:max_spk]
    items = []
    for s in spk:
        paths = sorted(by[s])
        rng.shuffle(paths)
        items += [(s, p) for p in paths[:per_spk]]
    return spk, items

def run_split(split, args, pool):
    rows = read_tsv(os.path.join(args.data, f"{split}.tsv"))
    if split == "train":
        spk, items = select(rows, args.max_speakers, args.clips_per_speaker,
                            args.min_clips, args.seed)
    else:
        spk, items = select(rows, 10**9, args.clips_per_speaker, 5, args.seed)
    spk_id = {s: i for i, s in enumerate(spk)}
    jobs = [(os.path.join(args.data, "clips", p), args.max_sec) for _, p in items]
    feats, labels, paths = [], [], []
    for (s, p), f in zip(items, tqdm(pool.map(work, jobs, chunksize=32),
                                     total=len(jobs), desc=split)):
        if f is None:
            continue
        feats.append(f); labels.append(spk_id[s]); paths.append(p)
    offs = np.zeros(len(feats) + 1, np.int64)
    offs[1:] = np.cumsum([f.shape[0] for f in feats])
    allf = np.concatenate(feats)
    np.savez(os.path.join(args.out, f"{split}.npz"), feats=allf, offsets=offs,
             spk=np.array(labels, np.int32), paths=np.array(paths))
    with open(os.path.join(args.out, f"speakers_{split}.json"), "w") as f:
        json.dump(spk, f)
    hours = offs[-1] * fe.CFG["step_ms"] / 1000 / 3600
    print(f"[{split}] {len(feats)} clips (failed/too short {len(jobs)-len(feats)}), "
          f"{len(set(labels))} speakers, about {hours:.1f} h, "
          f"mean {offs[-1]/max(1,len(feats)):.0f} frames")
    return allf

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("data"))
    ap.add_argument("--out", default=os.path.expanduser("features"))
    ap.add_argument("--max-speakers", type=int, default=2000)
    ap.add_argument("--clips-per-speaker", type=int, default=25)
    ap.add_argument("--min-clips", type=int, default=10)
    ap.add_argument("--max-sec", type=float, default=4.0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(dict(cfg=fe.CFG, max_sec=args.max_sec, min_sec=MIN_SEC,
                       max_speakers=args.max_speakers,
                       clips_per_speaker=args.clips_per_speaker), f, indent=2)
    with ProcessPoolExecutor(args.workers) as pool:
        tr = run_split("train", args, pool)
        for s in ("dev", "test"):
            run_split(s, args, pool)
    t = tr.astype(np.float32)
    np.savez(os.path.join(args.out, "stats.npz"), mean=t.mean(0), std=t.std(0) + 1e-5)
    print("global statistics saved to stats.npz; features in", args.out)
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        d = np.load(os.path.join(args.out, "train.npz"))
        o = d["offsets"]
        m = d["feats"][o[0]:o[1]].astype(np.float32).T
        plt.figure(figsize=(8, 3)); plt.imshow(m, origin="lower", aspect="auto")
        plt.xlabel("frame (10ms)"); plt.ylabel("mel bin"); plt.colorbar()
        plt.tight_layout(); plt.savefig(os.path.join(args.out, "sample_logmel.png"))
        print("example spectrogram: sample_logmel.png")
    except Exception as e:
        print("(plot skipped)", e)

if __name__ == "__main__":
    main()
