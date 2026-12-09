"""
Pick a subset of MUSAN (noise / music / speech) to play to the board, keeping the train/test split that
prep_noise.py already used (read from its train.npz / test.npz), cut each file to --sec seconds and normalise the
loudness so every file plays at a similar volume. Output: <out>/<category>/train|test/<original path>.wav

    cd .
    python select_musan.py --src musan/noise          --feats noise_feats  \
        --category noise  --n-train 170 --n-test 30 --out musan_play
    python select_musan.py --src musan_full/musan/music  --feats music_feats  \
        --category music  --n-train 50  --n-test 10 --out musan_play
    python select_musan.py --src musan_full/musan/speech --feats babble_feats \
        --category speech --n-train 70  --n-test 10 --out musan_play

Then copy musan_play to the Windows PC and run dmic_record.py on it.
"""
import argparse
import os
import wave

import numpy as np

import frontend as fe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="MUSAN folder that prep_noise.py was run on")
    ap.add_argument("--feats", required=True, help="prep_noise.py output for that folder (train.npz, test.npz)")
    ap.add_argument("--category", required=True, help="output sub-folder name: noise, music or speech")
    ap.add_argument("--n-train", type=int, required=True)
    ap.add_argument("--n-test", type=int, required=True)
    ap.add_argument("--sec", type=float, default=30.0, help="seconds kept from the start of each file")
    ap.add_argument("--rms-db", type=float, default=-22.0, help="playback loudness (dBFS, before the peak limit)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    src, feats = os.path.expanduser(a.src), os.path.expanduser(a.feats)
    rng = np.random.default_rng(a.seed)
    total = 0.0
    for split, n in (("train", a.n_train), ("test", a.n_test)):
        names = [str(x) for x in np.load(os.path.join(feats, split + ".npz"))["names"]]
        pick = [names[i] for i in rng.permutation(len(names))]
        done = 0
        for rel in pick:
            if done >= n:
                break
            x = fe.load_audio(os.path.join(src, rel), 16000)[: int(a.sec * 16000)].astype(np.float64)
            rms = np.sqrt(np.mean(x ** 2)) if len(x) else 0.0
            if len(x) < 16000 * 3 or rms < 1e-4:
                continue                                     # too short or silent: take the next one
            x *= 10 ** (a.rms_db / 20.0) / rms
            peak = np.abs(x).max()
            if peak > 0.89:                                  # peak limit -1 dBFS
                x *= 0.89 / peak
            out = os.path.join(os.path.expanduser(a.out), a.category, split, os.path.splitext(rel)[0] + ".wav")
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with wave.open(out, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(np.round(x * 32767).astype(np.int16).tobytes())
            done += 1
            total += len(x) / 16000
        print("[%s/%s] %d files" % (a.category, split, done))
    print("%.1f minutes of audio -> %s (playing it takes as long)" % (total / 60, os.path.join(a.out, a.category)))


if __name__ == "__main__":
    main()
