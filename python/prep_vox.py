"""VoxCeleb -> log-mel feature files in the prep_cv.py format (feats, offsets, spk, paths), ready for merge_sets.py.

Reads the split archive parts (vox2_dev_aac_partaa ... partah) directly, no need to cat them into one 77 GB zip.
Utterances are picked evenly from DIFFERENT videos per speaker (different video = different device and room), which is what makes VoxCeleb valuable here.

Training (VoxCeleb2 dev, about 6,000 speakers):
  python prep_vox.py --zip voxceleb/vox2/vox2_dev_aac_part* \\
      --out features_vox2 --per-speaker 16 --max-per-video 4

Evaluation (VoxCeleb1 test, 40 speakers, all utterances):
  python prep_vox.py --zip voxceleb/vox1/vox1_test_wav.zip \\
      --out features_vox1test --per-speaker 100000 --max-per-video 100000 --eval-set
  --eval-set writes the data as dev.npz / test.npz (plus a tiny train.npz),
  so any model can be evaluated with train_sv.py --eval-only --feat-dir features_vox1test.

Needs PyAV to decode AAC:  pip install av
"""
import argparse
import io
import json
import os
import random
import re
import struct
import zipfile
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from tqdm import tqdm

import frontend as fe

MIN_SEC = 1.6   # as in prep_cv.py: utterances shorter than this after trimming silence are dropped
RE_NAME = re.compile(r"(id\d+)/([^/]+)/([^/]+)\.(m4a|wav)$", re.I)


class MultiPartFile(io.RawIOBase):
    """Read consecutive split files (partaa, partab, ...) as one seekable file."""

    def __init__(self, paths):
        super().__init__()
        self.paths = list(paths)
        self.sizes = [os.path.getsize(p) for p in self.paths]
        self.starts = np.concatenate([[0], np.cumsum(self.sizes)]).astype(np.int64)
        self.total = int(self.starts[-1])
        self.pos = 0
        self.fh = [open(p, "rb") for p in self.paths]

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = off
        elif whence == io.SEEK_CUR:
            self.pos += off
        else:
            self.pos = self.total + off
        self.pos = max(0, min(self.pos, self.total))
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.total - self.pos
        out = bytearray()
        while n > 0 and self.pos < self.total:
            k = int(np.searchsorted(self.starts, self.pos, side="right") - 1)
            inner = self.pos - int(self.starts[k])
            take = min(n, self.sizes[k] - inner)
            self.fh[k].seek(inner)
            chunk = self.fh[k].read(take)
            if not chunk:
                break
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)

    def close(self):
        for f in self.fh:
            f.close()
        super().close()


# ---------------------------------------------------------------------------------------- workers
_ARCHIVE = None


def _init_worker(paths):
    global _ARCHIVE
    _ARCHIVE = MultiPartFile(paths)


def _read_member(header_offset, compress_size, compress_type):
    f = _ARCHIVE
    f.seek(header_offset)
    h = f.read(30)
    if h[:4] != b"PK\x03\x04":
        raise ValueError("bad local header")
    name_len, extra_len = struct.unpack("<HH", h[26:30])
    f.seek(header_offset + 30 + name_len + extra_len)
    data = f.read(compress_size)
    if compress_type == zipfile.ZIP_STORED:
        return data
    if compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompressobj(-15).decompress(data)
    raise ValueError("unsupported compression %d" % compress_type)


def _decode(data, ext, sr):
    if ext == "wav":
        import soundfile as sf
        x, fs = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        x = x.mean(axis=1)
    else:
        import av
        out = []
        with av.open(io.BytesIO(data)) as c:
            res = av.AudioResampler(format="flt", layout="mono", rate=sr)
            for frame in c.decode(c.streams.audio[0]):
                out += [f.to_ndarray().reshape(-1) for f in res.resample(frame)]
            out += [f.to_ndarray().reshape(-1) for f in res.resample(None)]
        x = np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)
        fs = sr
    if fs != sr:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(fs), int(sr))
        x = resample_poly(x, sr // g, fs // g).astype(np.float32)
    return x


def work(job):
    header_offset, compress_size, compress_type, ext, max_sec = job
    try:
        sr = fe.CFG["sr"]
        x = _decode(_read_member(header_offset, compress_size, compress_type), ext, sr)
        x = fe.trim_silence(x, sr)
        if len(x) < MIN_SEC * sr:
            return None
        return fe.logmel(x[: int(max_sec * sr)]).astype(np.float16)
    except Exception:
        return None


# ---------------------------------------------------------------------------------------- selection
def select(infos, per_speaker, max_per_video, seed):
    """For each speaker take one utterance per video in turn until per_speaker (at most max_per_video per video)."""
    rng = random.Random(seed)
    by = defaultdict(lambda: defaultdict(list))
    for zi in infos:
        m = RE_NAME.search(zi.filename)
        if m and not zi.is_dir():
            by[m.group(1)][m.group(2)].append(zi)
    items = []
    for spk in sorted(by):
        vids = sorted(by[spk])
        rng.shuffle(vids)
        pools = {v: sorted(by[spk][v], key=lambda z: z.filename) for v in vids}
        for v in vids:
            rng.shuffle(pools[v])
            pools[v] = pools[v][:max_per_video]
        chosen = []
        while len(chosen) < per_speaker and any(pools[v] for v in vids):
            for v in vids:
                if pools[v] and len(chosen) < per_speaker:
                    chosen.append(pools[v].pop())
        items += [(spk, zi) for zi in chosen]
    return sorted(by), items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", nargs="+", required=True, help="zip file, or the split parts in order (partaa partab ...)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-speaker", type=int, default=16)
    ap.add_argument("--max-per-video", type=int, default=4)
    ap.add_argument("--max-sec", type=float, default=4.0)
    ap.add_argument("--eval-set", action="store_true", help="write dev/test (for evaluation), see the top of this file")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    paths = sorted(os.path.expanduser(p) for p in a.zip)
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)

    print("reading the index:", ", ".join(os.path.basename(p) for p in paths))
    arch = MultiPartFile(paths)
    infos = zipfile.ZipFile(arch).infolist()
    print("%d entries in the archive" % len(infos))
    spk_all, items = select(infos, a.per_speaker, a.max_per_video, a.seed)
    spk_id = {s: i for i, s in enumerate(spk_all)}
    n_vid = len({(s, RE_NAME.search(z.filename).group(2)) for s, z in items})
    print("selected %d speakers, %d utterances from %d videos (%.1f videos per speaker)"
          % (len(spk_all), len(items), n_vid, n_vid / max(1, len(spk_all))))
    jobs = [(z.header_offset, z.compress_size, z.compress_type, RE_NAME.search(z.filename).group(4).lower(), a.max_sec)
            for _, z in items]

    feats, labels, names = [], [], []
    with ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(paths,)) as pool:
        for (s, z), f in zip(items, tqdm(pool.map(work, jobs, chunksize=64), total=len(jobs), desc="decode")):
            if f is None:
                continue
            feats.append(f)
            labels.append(spk_id[s])
            names.append(z.filename)
    if not feats:
        raise SystemExit("no utterance converted (is PyAV installed? pip install av)")
    # renumber, so speakers without utterances take no class
    _, labels = np.unique(np.array(labels), return_inverse=True)
    offs = np.zeros(len(feats) + 1, np.int64)
    offs[1:] = np.cumsum([f.shape[0] for f in feats])
    allf = np.concatenate(feats)
    data = dict(feats=allf, offsets=offs, spk=labels.astype(np.int32), paths=np.array(names))
    splits = ("dev", "test") if a.eval_set else ("train",)
    for sp in splits:
        np.savez(os.path.join(out, sp + ".npz"), **data)
    if a.eval_set:                    # train_sv.py --eval-only also reads train.npz: give it a tiny one
        k = int(np.searchsorted(labels, 2))
        k = max(1, min(k, len(feats)))
        np.savez(os.path.join(out, "train.npz"), feats=allf[:offs[k]], offsets=offs[:k + 1],
                 spk=labels[:k].astype(np.int32), paths=np.array(names[:k]))
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(dict(source=[os.path.basename(p) for p in paths], per_speaker=a.per_speaker,
                       max_per_video=a.max_per_video, max_sec=a.max_sec, min_sec=MIN_SEC, cfg=fe.CFG), f, indent=2)
    hours = offs[-1] * fe.CFG["step_ms"] / 1000 / 3600
    print("[%s] %d clips (failed/too short %d), %d speakers, about %.1f h, mean %.0f frames -> %s"
          % ("/".join(splits), len(feats), len(jobs) - len(feats), len(set(labels.tolist())), hours,
             offs[-1] / len(feats), out))


if __name__ == "__main__":
    main()
