"""
Synthetic wake word voices -> training features (same format as prep_cv.py / prep_vox.py), so merge_sets.py can add
them to the training set. Every example is exactly the 1.6 s window the board analyses (160 frames: the word plus
the silence / room sound around it), not a silence-trimmed clip.

Two sources, one speaker label per synthetic voice (the same voice in both sources is the same class):
  digital   the gen_tts.py clips: random loudness, a noise floor like the board's, random position of the word in
            the window (the board's timing varies) -> --windows N windows per clip
  board     clips played to the board with tts_play.py while sv_demo.py saved the audio: the real loudspeaker ->
            room -> DMIC channel. --board LOG RESULTS [LOG RESULTS ...]

    python prep_tts.py --dir tts_hi --out features_tts
    python prep_tts.py --dir tts_hi --out features_tts \
        --board tts_play_log.csv sv_logs/<session>_results.csv

Levels: the PC front-end uses eps 1e-6, the board (SV_FE_LOG_EPS 3.98e-9) is +24 dB more sensitive, so board audio
gets --board-gain-db 24 like dump_eval.py; the digital clips are set to levels as they are after that gain.
"""
import argparse
import csv
import datetime as dt
import glob
import os
import re
import zlib
from collections import defaultdict

import numpy as np
from scipy.io import wavfile

import frontend as fe
from room_eval import utterances

SR = 16000
WINDOW = 25840                       # (160 - 1) * 160 + 400 samples = 160 frames
FMT = "%Y-%m-%d %H:%M:%S.%f"
RE_CLIP = re.compile(r"^(.+)_(\d+)\.wav$")


def window_at(x, end, tail_s):
    stop = min(len(x), end + int(tail_s * SR))
    first = max(0, stop - WINDOW)
    w = x[first:first + WINDOW]
    if len(w) < WINDOW:
        w = np.concatenate([np.zeros(WINDOW - len(w)), w])
    return w


def digital_examples(path, n, rng, a):
    x = fe.load_audio(path, SR).astype(np.float64)
    # room before / after the word: short clips (gen_tts.py --lead 0.15) would otherwise be padded with digital
    # zeros in front of the 1.6 s window; this way the noise floor below covers the whole window, like the board
    x = np.concatenate([np.zeros(SR), x, np.zeros(SR // 2)])
    seg = utterances(x.astype(np.float32))
    if seg:
        s, e = seg[0][0], seg[-1][1]
    else:                                   # short clips (little silence around the word): frames above -40 dB rel.
        b = len(x) // 160
        db = 10 * np.log10((x[: b * 160].reshape(b, 160) ** 2).mean(axis=1) + 1e-12)
        on = np.where(db > db.max() - 40)[0]
        if len(on) == 0:
            return []
        s, e = on[0] * 160, (on[-1] + 1) * 160
    out = []
    for _ in range(n):
        speech_db = rng.uniform(*a.speech_db)
        y = x * 10 ** (speech_db / 20.0) / (np.sqrt(np.mean(x[s:e] ** 2)) + 1e-12)
        y = y + rng.standard_normal(len(y)) * 10 ** (rng.uniform(*a.floor_db) / 20.0)
        w = window_at(y, e, rng.uniform(0.3, 0.7))
        w = np.clip(np.round(w * 32768), -32768, 32767) / 32768.0            # 16-bit, like the PDM samples
        out.append(fe.logmel(w.astype(np.float32)))
    return out


def find_wav(csv_path, audio_id):
    d = os.path.dirname(os.path.abspath(csv_path))
    base = os.path.basename(csv_path).replace("_results.csv", "")
    for p in (os.path.join(d, base + "_audio", "%s_%05d.wav" % (base, audio_id)),
              os.path.join(d, "%s_%05d.wav" % (base, audio_id))):
        if os.path.exists(p):
            return p
    return None


def board_examples(log, results, gain_db):
    """(voice, log-mel) for every played clip that woke the board and has its audio dump."""
    plays = list(csv.DictReader(open(os.path.expanduser(log), encoding="utf-8")))
    for p in plays:
        p["t0"] = dt.datetime.strptime(p["start"], FMT)
        p["t1"] = dt.datetime.strptime(p["end"], FMT)
    plays.sort(key=lambda p: p["t0"])
    rows = []
    for r in csv.DictReader(open(os.path.expanduser(results), encoding="utf-8-sig")):
        if r.get("event") == "verify" and r.get("audio_id"):
            rows.append((dt.datetime.strptime(r["pc_time"], FMT), int(r["audio_id"])))
    rows.sort()
    got = {}
    for t, aid in rows:
        k = max((i for i, p in enumerate(plays) if t >= p["t0"]), default=None)
        if k is not None and (t - plays[k]["t1"]).total_seconds() <= 9.0:
            got.setdefault(k, aid)                # first verify after the clip started
    out, missing = [], 0
    g = 10 ** (gain_db / 20.0)
    for k, aid in sorted(got.items()):
        p = find_wav(results, aid)
        if p is None:
            missing += 1
            continue
        sr, x = wavfile.read(p)
        w = x.astype(np.float64)[-WINDOW:] / 32768.0 * g
        out.append((plays[k]["voice"], fe.logmel(w.astype(np.float32))))
    print("%s: %d clips played, %d verified, %d with audio%s" % (os.path.basename(results), len(plays), len(got),
          len(out), (", %d audio files missing" % missing) if missing else ""))
    return out


def board_audio_examples(log, audio_dir, gain_db, delay_s=1.0):
    """Like board_examples, without the results csv: each dumped .wav belongs to the latest clip that started at
    least delay_s before the file was written (the dump finishes ~2-3 s after the board's decision)."""
    plays = list(csv.DictReader(open(os.path.expanduser(log), encoding="utf-8")))
    for p in plays:
        p["t0"] = dt.datetime.strptime(p["start"], FMT)
        p["t1"] = dt.datetime.strptime(p["end"], FMT)
    plays.sort(key=lambda p: p["t0"])
    wavs = sorted(glob.glob(os.path.join(os.path.expanduser(audio_dir), "*.wav")))
    got, before, late = {}, 0, 0
    for w in wavs:
        t = dt.datetime.fromtimestamp(os.path.getmtime(w))
        k = max((i for i, p in enumerate(plays) if (t - p["t0"]).total_seconds() >= delay_s), default=None)
        if k is None:
            before += 1
            continue
        if (t - plays[k]["t1"]).total_seconds() > 9.0:
            late += 1
            continue
        got.setdefault(k, w)
    out = []
    g = 10 ** (gain_db / 20.0)
    for k, w in sorted(got.items()):
        sr, x = wavfile.read(w)
        out.append((plays[k]["voice"], fe.logmel((x.astype(np.float64)[-WINDOW:] / 32768.0 * g).astype(np.float32))))
    print("%s: %d clips played, %d .wav files, %d matched to a clip (%d before the first clip, %d too late)"
          % (os.path.basename(os.path.normpath(audio_dir)), len(plays), len(wavs), len(out), before, late))
    return out


def dmic_examples(folder, gain_db):
    """dmic_record.py --sync output: every <voice>/<voice>_<k>_dmic.wav is one 2 s board chunk with the word in it.
    The window ends 0.5 s after the word, like the board's (the board window runs until shortly after the word)."""
    folder = os.path.expanduser(folder)
    ends = {}
    man = os.path.join(folder, "manifest.csv")
    if os.path.exists(man):
        for r in csv.DictReader(open(man, encoding="utf-8")):
            if r.get("word_end_s"):
                ends[os.path.normpath(r["dmic"])] = float(r["word_end_s"])
    out, g = [], 10 ** (gain_db / 20.0)
    for f in sorted(glob.glob(os.path.join(folder, "*", "*_dmic.wav"))):
        m = RE_CLIP.match(os.path.basename(f).replace("_dmic.wav", ".wav"))
        if not m:
            continue
        sr, x = wavfile.read(f)
        x = x.astype(np.float64) / 32768.0
        e = ends.get(os.path.normpath(os.path.relpath(f, folder)))
        if e is None:
            seg = utterances(x.astype(np.float32))
            if not seg:
                continue
            e = seg[-1][1] / SR
        stop = min(len(x), int((e + 0.5) * SR))
        w = x[max(0, stop - WINDOW):stop]
        if len(w) < WINDOW:                          # the chunk starts less than 1.6 s before: pad with its own room
            q = x[: int(0.1 * SR)]                   # sound (the 0.1 s before the word), not digital silence
            w = np.concatenate([np.tile(q, (WINDOW - len(w)) // len(q) + 1)[: WINDOW - len(w)], w])
        out.append((m.group(1), fe.logmel((w * g).astype(np.float32))))
    print("%s: %d board recordings" % (os.path.basename(os.path.normpath(folder)), len(out)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="gen_tts.py output")
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", type=int, default=2, help="digital examples per clip (other level / timing)")
    ap.add_argument("--speech-db", type=float, nargs=2, default=(-40.0, -22.0))
    ap.add_argument("--floor-db", type=float, nargs=2, default=(-56.0, -46.0))
    ap.add_argument("--board", nargs="*", default=[], help="pairs: tts_play log, sv_demo results csv")
    ap.add_argument("--board-audio", nargs="*", default=[],
                    help="pairs: tts_play log, *_audio folder - when the results csv is missing (matched by file time)")
    ap.add_argument("--dmic", nargs="*", default=[], help="dmic_record.py --sync output folder(s)")
    ap.add_argument("--board-gain-db", type=float, default=24.0)
    ap.add_argument("--board-repeat", type=int, default=1,
                    help="store every board recording N times (the training draws it N times more often; the noise /"
                         " SpecAugment augmentation makes the copies differ)")
    ap.add_argument("--no-digital", action="store_true", help="only the board recordings")
    ap.add_argument("--exclude", default="", help="text file, one voice per line: left out completely (held-out test"
                                                  " voices for xplace_eval.py)")
    a = ap.parse_args()
    if len(a.board) % 2 or len(a.board_audio) % 2:
        raise SystemExit("--board takes pairs: LOG RESULTS [LOG RESULTS ...]")
    src = os.path.expanduser(a.dir)
    data = defaultdict(list)                                     # voice -> [(source, path, logmel)]
    if not a.no_digital:
        files = sorted(glob.glob(os.path.join(src, "*", "*.wav")))
        for i, f in enumerate(files):
            m = RE_CLIP.match(os.path.basename(f))
            if not m:
                continue
            rng = np.random.default_rng(zlib.crc32(os.path.basename(f).encode()))
            for lm in digital_examples(f, a.windows, rng, a):
                data[m.group(1)].append(("digital", os.path.relpath(f, src), lm))
            if (i + 1) % 1000 == 0:
                print("  digital %d/%d" % (i + 1, len(files)))
        n_dig = sum(1 for v in data.values() for t in v if t[0] == "digital")
        print("digital: %d .wav in %s, %d examples" % (len(files), os.path.join(src, "*", "*.wav"), n_dig))
        if files and not n_dig:
            print("  WARNING: no digital example made - is --dir the gen_tts.py output?")
    n_board = 0
    for log, res in zip(a.board[0::2], a.board[1::2]):
        for v, lm in board_examples(log, res, a.board_gain_db):
            data[v] += [("board", os.path.basename(res), lm)] * a.board_repeat
            n_board += 1
    for log, ad in zip(a.board_audio[0::2], a.board_audio[1::2]):
        for v, lm in board_audio_examples(log, ad, a.board_gain_db):
            data[v] += [("board", os.path.basename(os.path.normpath(ad)), lm)] * a.board_repeat
            n_board += 1
    for d in a.dmic:
        for v, lm in dmic_examples(d, a.board_gain_db):
            data[v] += [("board", os.path.basename(os.path.normpath(d)), lm)] * a.board_repeat
            n_board += 1
    if a.exclude:
        ex = {l.split()[0] for l in open(os.path.expanduser(a.exclude), encoding="utf-8") if l.strip()}
        n_ex = sum(1 for v in list(data) if v in ex and data.pop(v))
        print("excluded %d held-out voices (%s)" % (n_ex, a.exclude))
    voices = sorted(v for v in data if len(data[v]) >= 2)
    if not voices:
        raise SystemExit("nothing to write")
    feats, labels, names = [], [], []
    for i, v in enumerate(voices):
        for s, p, lm in data[v]:
            feats.append(lm.astype(np.float16))
            labels.append(i)
            names.append("%s:%s" % (s, p))
    offs = np.zeros(len(feats) + 1, np.int64)
    offs[1:] = np.cumsum([f.shape[0] for f in feats])
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "train.npz"), feats=np.concatenate(feats), offsets=offs,
             spk=np.array(labels, np.int32), paths=np.array(names))
    print("%d voices, %d examples (%d board recordings x %d), %d frames each -> %s/train.npz"
          % (len(voices), len(feats), n_board, a.board_repeat, feats[0].shape[0], out))


if __name__ == "__main__":
    main()
