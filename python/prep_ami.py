"""
AMI meeting corpus -> log-mel features for train_sv.py, with the SAME person recorded close (headset, IHM, ~2-3 cm
from the mouth) and far (table array, SDM, ~1 m) for the same utterance. Both versions get the person's class, so
the model learns that near and far speech is one speaker. Output format = prep_vox.py (feats, offsets, spk, paths),
merge with merge_sets.py.

Download (Hugging Face copy of AMI, CC BY 4.0, about 18 GB for the train split of both microphones):
    pip install huggingface_hub soundfile
    python -c "from huggingface_hub import snapshot_download as s; s('edinburghcstr/ami', repo_type='dataset', \\
        local_dir='ami', allow_patterns=['audio/ihm/train/*', 'audio/sdm/train/*'])"

    python prep_ami.py --root ami --out features_ami --per-speaker 60

Segments are read straight from the per-meeting .tar.gz archives (no extraction). The far microphone also hears the
other people in the room, so a segment is used only if no other speaker talks within --guard seconds of it.
"""
import argparse
import glob
import io
import os
import re
import tarfile
from collections import defaultdict

import numpy as np

import frontend as fe

RE = re.compile(r"(?:[a-z]+_)?ami_([a-z]{2}\d{4}[a-z])_([a-z0-9]+)_([a-z]{2,3}\d{3,4})_(\d+)_(\d+)\.wav$", re.I)
MIN_SEC = 1.6


def index(root, mic):
    """(meeting, speaker, begin, end) -> (tar path, member name)"""
    out = {}
    tars = sorted(glob.glob(os.path.join(root, "audio", mic, "train", "*.tar.gz")))
    if not tars:
        raise SystemExit("no archives in %s/audio/%s/train" % (root, mic))
    for t in tars:
        with tarfile.open(t, "r:gz") as tf:
            for m in tf.getmembers():
                g = RE.search(os.path.basename(m.name))
                if m.isfile() and g:
                    out[(g.group(1).lower(), g.group(3).upper(), int(g.group(4)), int(g.group(5)))] = (t, m.name)
    print("%s: %d segments in %d meetings" % (mic, len(out), len(tars)))
    return out


def index_parquet(root, mic):
    """Parquet copy of the dataset (<mic>/train-*.parquet with meeting_id, speaker_id, begin_time, end_time, audio):
    (meeting, speaker, begin, end) -> (parquet file, row group, row in group)"""
    files = sorted(glob.glob(os.path.join(root, "**", mic, "train*.parquet"), recursive=True)) or \
        sorted(glob.glob(os.path.join(root, "**", mic, "train", "*.parquet"), recursive=True))
    if not files:
        return None
    import pyarrow.parquet as pq
    out = {}
    for f in files:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["meeting_id", "speaker_id", "begin_time", "end_time"]).to_pydict()
            for r, (m, sp, b, e) in enumerate(zip(t["meeting_id"], t["speaker_id"], t["begin_time"], t["end_time"])):
                out[(str(m).lower(), str(sp).upper(), int(round(float(b) * 100)), int(round(float(e) * 100)))] = \
                    ("pq", f, rg, r)
    print("%s: %d segments in %d parquet files" % (mic, len(out), len(files)))
    return out


def isolated(keys, guard):
    """segments without any other speaker within guard seconds (times in 1/100 s)"""
    by_m = defaultdict(list)
    for k in keys:
        by_m[k[0]].append(k)
    ok, g = set(), int(guard * 100)
    for m, segs in by_m.items():
        segs.sort(key=lambda k: k[2])
        for i, k in enumerate(segs):
            clash = False
            for j in range(max(0, i - 30), min(len(segs), i + 30)):
                o = segs[j]
                if o[1] != k[1] and o[2] < k[3] + g and o[3] > k[2] - g:
                    clash = True
                    break
            if not clash:
                ok.add(k)
    return ok


def load(tf_cache, where):
    import soundfile as sf
    if where[0] == "pq":                                  # parquet: cache one row group's audio column
        import pyarrow.parquet as pq
        _, f, rg, r = where
        key = (f, rg)
        if key not in tf_cache:
            for old in list(tf_cache):
                v = tf_cache.pop(old)
                if hasattr(v, "close"):
                    v.close()
            tf_cache[key] = pq.ParquetFile(f).read_row_group(rg, columns=["audio"]).column("audio").to_pylist()
        data = tf_cache[key][r]["bytes"]
    else:
        t, name = where
        if t not in tf_cache:
            for old in list(tf_cache):
                v = tf_cache.pop(old)
                if hasattr(v, "close"):
                    v.close()
            tf_cache[t] = tarfile.open(t, "r:gz")
        data = tf_cache[t].extractfile(name).read()
    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != fe.CFG["sr"]:
        from math import gcd
        from scipy.signal import resample_poly
        q = gcd(int(sr), fe.CFG["sr"])
        x = resample_poly(x, fe.CFG["sr"] // q, int(sr) // q).astype(np.float32)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder with audio/ihm/train and audio/sdm/train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-speaker", type=int, default=60, help="utterances per person (x2: near + far)")
    ap.add_argument("--min-dur", type=float, default=2.0, help="segment length in s (before silence trimming)")
    ap.add_argument("--max-sec", type=float, default=4.0)
    ap.add_argument("--guard", type=float, default=0.5, help="no other speaker within this many s")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root = os.path.expanduser(a.root)
    ihm, sdm = index_parquet(root, "ihm"), index_parquet(root, "sdm")
    if ihm is None or sdm is None:
        ihm, sdm = index(root, "ihm"), index(root, "sdm")
    both = [k for k in ihm if k in sdm and (k[3] - k[2]) >= a.min_dur * 100]
    iso = isolated(list(ihm), a.guard)
    cand = [k for k in both if k in iso]
    print("pairs: %d with both microphones and >= %.1f s, %d of them without other speakers nearby"
          % (len(both), a.min_dur, len(cand)))
    rng = np.random.default_rng(a.seed)
    per = defaultdict(lambda: defaultdict(list))
    for k in cand:
        per[k[1]][k[0]].append(k)
    chosen = []
    for spk in sorted(per):                               # round robin over the person's meetings
        pools = {m: list(rng.permutation(len(v))) for m, v in per[spk].items()}
        take, ms = [], sorted(pools)
        while len(take) < a.per_speaker and any(pools.values()):
            for m in ms:
                if pools[m] and len(take) < a.per_speaker:
                    take.append(per[spk][m][pools[m].pop()])
        if len(take) >= 4:
            chosen += take
    chosen.sort(key=lambda k: ihm[k][:3] if ihm[k][0] == "pq" else ihm[k][:1])                  # read archive by archive
    spk_ids = {s: i for i, s in enumerate(sorted({k[1] for k in chosen}))}
    print("selected %d utterances of %d people" % (len(chosen), len(spk_ids)))
    feats, labels, names, cache, n_bad = [], [], [], {}, 0
    for i, k in enumerate(chosen):
        pair = []
        for mic, idx in (("ihm", ihm), ("sdm", sdm)):
            try:
                x = fe.trim_silence(load(cache, idx[k]), fe.CFG["sr"])
            except Exception:
                x = np.zeros(0, np.float32)
            if len(x) < MIN_SEC * fe.CFG["sr"]:
                break
            pair.append((mic, fe.logmel(x[: int(a.max_sec * fe.CFG["sr"])]).astype(np.float16)))
        if len(pair) < 2:                                  # keep only complete near/far pairs
            n_bad += 1
            continue
        for mic, f in pair:
            feats.append(f)
            labels.append(spk_ids[k[1]])
            names.append("ami:%s/%s_%s_%d_%d" % (mic, k[0], k[1], k[2], k[3]))
        if (i + 1) % 500 == 0:
            print("  %d / %d" % (i + 1, len(chosen)), flush=True)
    for t in cache.values():
        if hasattr(t, "close"):
            t.close()
    if not feats:
        raise SystemExit("nothing converted")
    _, labels = np.unique(np.array(labels), return_inverse=True)
    offs = np.zeros(len(feats) + 1, np.int64)
    offs[1:] = np.cumsum([f.shape[0] for f in feats])
    os.makedirs(os.path.expanduser(a.out), exist_ok=True)
    out = os.path.join(os.path.expanduser(a.out), "train.npz")
    np.savez(out, feats=np.concatenate(feats), offsets=offs, spk=labels.astype(np.int32), paths=np.array(names))
    hours = offs[-1] * fe.CFG["step_ms"] / 1000 / 3600
    print("%d examples (near + far) of %d people, %.1f h, %d pairs dropped (too short after trimming) -> %s"
          % (len(feats), labels.max() + 1, hours, n_bad, out))


if __name__ == "__main__":
    main()
