"""
Offline replay of the meeting-room tests with the SAME int8 model and front-end as the board,
plus three mitigations that need no retraining. Run it on the Mac in .:

    mkdir -p meeting          # put the 8 .m4a recordings in this folder
    python room_eval.py --dir meeting --run-dir runs/v1mix_m04_L160

The .m4a files are converted with macOS "afconvert" (built in). The recordings come from a phone, not
from the PDM microphone of the board, so the absolute scores differ from the board: compare the
numbers with each other, not with the board's threshold.

What it prints
  1. the score of every utterance against every enrolled voiceprint (who could pass as whom)
  2. the four tests you did, utterance by utterance, with the decision at several thresholds
  3. genuine vs impostor separation (EER, best threshold) for:
       baseline   cosine to the voiceprint (what the board does now)
       center     subtract the mean embedding of OTHER people recorded in the same room first
       asnorm     adaptive score normalisation against the other people recorded in the room
Only 3 speakers and a few dozen utterances: treat the results as an indication, not a measurement.

--auto-labels   take speaker and role from the file names instead of the fixed table below:
                "<Name>_register..._<n>.m4a" = <Name> enrolls, "<Name>_test..._<n>.m4a" = <Name> speaks and is
                compared with the latest earlier registration (the board's situation), e.g. SpeakerA_register_1,
                SpeakerB_test_2, SpeakerB_register_4, SpeakerA_test_5 ...
--cohort FILE   score normalisation against a FIXED cohort of other speakers (e.g. Common Voice dev.npz),
                something the board could store (about 25 KB for 200 voiceprints):
                  cv-znorm   (score - mean) / std of the voiceprint against the cohort (computed once, at enrollment)
                  cv-asnorm  adaptive symmetric normalisation with the top-k most similar cohort speakers
"""
import argparse
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np

import frontend as fe

# trailing number of the file name -> (speaker, role, voiceprint name created / voiceprint tested against)
FILES = {
    1: ("SpeakerA", "enroll", "B1"),
    2: ("SpeakerB", "test", "B1"),
    3: ("SpeakerB", "enroll", "M3"),
    4: ("SpeakerA", "test", "M3"),
    5: ("SpeakerC", "enroll", "S5"),
    6: ("SpeakerA", "test", "S5"),
    7: ("SpeakerA", "enroll", "B7"),
    8: ("SpeakerC", "test", "B7"),
}
SR = 16000
FRAMES = 160
WIN = (FRAMES - 1) * 160 + 400            # samples in one 1.6 s analysis window
TAIL_S = 0.5                              # the board fires ~0.5 s after the word ends (from its energy profile log)


# ----------------------------------------------------------------------------------------- audio
def to_wav(path):
    if path.lower().endswith(".wav"):
        return path
    out = os.path.splitext(path)[0] + "_16k.wav"
    if os.path.exists(out):
        return out
    if shutil.which("afconvert"):
        cmd = ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", path, out]
    elif shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", path, "-ac", "1", "-ar", "16000", out]
    else:
        sys.exit("need afconvert (macOS) or ffmpeg to read %s" % path)
    subprocess.run(cmd, check=True)
    return out


def utterances(x, thr_db=15.0, merge_s=0.35, min_s=0.4):
    """Energy based segmentation -> list of (start, end) sample indices."""
    hop, win = 160, 400
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    db = 10 * np.log10(np.mean(x[idx] ** 2, axis=1) + 1e-12)
    on = db > np.percentile(db, 10) + thr_db
    segs, s = [], None
    for i, v in enumerate(on):
        if v and s is None:
            s = i
        if not v and s is not None:
            segs.append([s, i])
            s = None
    if s is not None:
        segs.append([s, len(on)])
    merged = []
    for a, b in segs:
        if merged and (a - merged[-1][1]) * 0.01 < merge_s:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a * hop, b * hop + win) for a, b in merged if (b - a) * 0.01 >= min_s]


def speech_only(lm, rise=2.0, pad=3):
    """Keep only the frames of the word (mean log-mel more than `rise` nats ~ 9 dB above the window's
    floor) and repeat them to fill the window, like the training data (silence trimmed, short clips
    repeated). Without this, ~half of the 1.6 s window is background noise of the room."""
    e = lm.mean(axis=1)
    idx = np.where(e > np.percentile(e, 10) + rise)[0]
    if len(idx) < 20:
        return lm
    a, b = max(0, idx[0] - pad), min(len(lm), idx[-1] + 1 + pad)
    seg = lm[a:b]
    return np.tile(seg, (-(-len(lm) // len(seg)), 1))[:len(lm)]


def board_window(x, start, end):
    """The 1.6 s the board would analyse: it ends ~0.5 s after the word."""
    stop = min(len(x), end + int(TAIL_S * SR))
    first = stop - WIN
    if first < 0:
        first, stop = 0, min(len(x), WIN)
    w = x[first:stop]
    if len(w) < WIN:
        w = np.concatenate([w, np.zeros(WIN - len(w), np.float32)])
    return w


# ----------------------------------------------------------------------------------------- model
class Embedder:
    def __init__(self, run_dir, speech=False):
        import tensorflow as tf
        self.speech = speech
        nj = json.load(open(os.path.join(run_dir, "norm.json")))
        self.scale = nj["scale"]
        self.cmn_speech = nj.get("cmn") == "speech"                              # train_sv.py --cmn speech
        tfl = glob.glob(os.path.join(run_dir, "*_int8.tflite"))[0]
        self.it = tf.lite.Interpreter(model_path=tfl)
        self.it.allocate_tensors()
        self.i_d, self.o_d = self.it.get_input_details()[0], self.it.get_output_details()[0]
        print("model:", tfl)
        pj = os.environ.get("SV_PROJ", "")
        self.proj = np.load(os.path.expanduser(pj)).astype(np.float32) if pj else None
        if pj:
            print("projection (SV_PROJ):", pj)

    def embed(self, w):
        pcm = np.clip(np.round(w * 32768), -32768, 32767).astype(np.int16)        # like the PDM samples
        return self.embed_lm(fe.logmel(pcm.astype(np.float32) / 32768.0))        # (160, 40)

    def embed_lm(self, lm):
        if self.speech:
            lm = speech_only(lm)
        if self.cmn_speech:                                                       # mean of the louder half of the frames
            e = lm.mean(axis=1)
            mu = lm[e >= np.median(e)].mean(axis=0, keepdims=True)
        else:
            mu = lm.mean(axis=0, keepdims=True)
        xn = (lm - mu) / self.scale                                               # CMN + scale, as on the board
        si, zi = self.i_d["quantization"]
        so, zo = self.o_d["quantization"]
        q = np.clip(np.round(xn / si + zi), -128, 127).astype(np.int8).T[None, :, :, None]
        self.it.set_tensor(self.i_d["index"], q)
        self.it.invoke()
        e = (self.it.get_tensor(self.o_d["index"])[0].astype(np.float32) - zo) * so
        if self.proj is not None:                                                  # NAP (nap_eval.py), env SV_PROJ
            e = self.proj @ e
        return e / (np.linalg.norm(e) + 1e-9)


# ----------------------------------------------------------------------------------------- scoring
def l2(v):
    return v / (np.linalg.norm(v) + 1e-9)


def eer(gen, imp):
    s = np.concatenate([gen, imp])
    y = np.concatenate([np.ones(len(gen), bool), np.zeros(len(imp), bool)])
    o = np.argsort(-s)
    y = y[o]
    frr = 1 - np.cumsum(y) / max(1, y.sum())
    far = np.cumsum(~y) / max(1, (~y).sum())
    i = int(np.argmin(np.abs(frr - far)))
    return (frr[i] + far[i]) / 2, s[o][i]


def summarize(name, gen, imp):
    gen, imp = np.asarray(gen), np.asarray(imp)
    e, th = eer(gen, imp)
    safe = imp.max() + 1e-6                      # lowest threshold with no impostor accepted
    print("  %-9s genuine %.3f [%.3f..%.3f]  impostor %.3f [%.3f..%.3f]  EER %4.1f%% (thr %.3f)  "
          "no-impostor thr %.3f -> genuine pass %3.0f%%"
          % (name, gen.mean(), gen.min(), gen.max(), imp.mean(), imp.min(), imp.max(),
             e * 100, th, safe, 100 * np.mean(gen >= safe)))
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="folder with the recordings (.m4a or .wav)")
    ap.add_argument("--run-dir", default=os.path.expanduser("runs/v1mix_m04_L160"))
    ap.add_argument("--enroll-n", type=int, default=0, help="use only the first N utterances to enroll (0 = all)")
    ap.add_argument("--thresholds", default="0.60,0.70,0.80,0.85,0.90")
    ap.add_argument("--auto-labels", action="store_true", help="speaker / role from the file names (see top)")
    ap.add_argument("--cohort", default="", help="features .npz (feats, offsets, spk) used as a fixed cohort")
    ap.add_argument("--cohort-n", type=int, default=200, help="number of cohort speakers (one clip each)")
    ap.add_argument("--speech-only", action="store_true",
                    help="use only the frames of the word (repeated to 1.6 s) instead of the whole window")
    a = ap.parse_args()
    emb = Embedder(os.path.expanduser(a.run_dir), speech=a.speech_only)
    print("window:", "speech frames only (repeated)" if a.speech_only else "whole 1.6 s window (as the board does now)")
    run_test(a, emb)


def auto_labels(paths):
    """{n: (speaker, role, voiceprint name)} from names like SpeakerA_register_1 / SpeakerB_test_2."""
    out = {}
    for k in sorted(paths):
        base = os.path.basename(paths[k])
        spk = re.split(r"[ _\-]+", base)[0].capitalize()
        role = "enroll" if re.search(r"regist", base, re.I) else "test"
        out[k] = [spk, role, "%s%d" % (spk[0], k) if role == "enroll" else None]
    last = None
    for k in sorted(out):
        if out[k][1] == "enroll":
            last = out[k][2]
        else:
            out[k][2] = last
    return {k: tuple(v) for k, v in out.items()}


def load_cohort(path, n, emb, L=160):
    d = np.load(os.path.expanduser(path))
    F, O, S = d["feats"], d["offsets"], d["spk"]
    seen, E = set(), []
    for i in range(len(S)):
        if S[i] in seen or O[i + 1] - O[i] < L:
            continue
        a = int(O[i]) + (int(O[i + 1] - O[i]) - L) // 2
        E.append(emb.embed_lm(F[a:a + L].astype(np.float32)))
        seen.add(S[i])
        if len(E) >= n:
            break
    print("cohort: %d speakers from %s" % (len(E), path))
    return np.stack(E)


def run_test(a, emb):
    files = {}
    for p in sorted(glob.glob(os.path.join(os.path.expanduser(a.dir), "*"))):
        m = re.search(r"(?<!\d)(\d+)\.(m4a|wav)$", os.path.basename(p), re.I)
        if not m or "_16k" in p:
            continue
        k = int(m.group(1))
        if k in files:
            print("WARNING: two recordings numbered %d (%s, %s): keep one test series per folder; using the first"
                  % (k, os.path.basename(files[k]), os.path.basename(p)))
            continue
        files[k] = p
    labels = auto_labels(files) if getattr(a, "auto_labels", False) else FILES
    files = {k: p for k, p in files.items() if k in labels}
    missing = sorted(set(labels) - set(files))
    if missing:
        print("missing recordings:", missing)

    data = {}                                             # k -> (speaker, role, name, [embeddings])
    for k in sorted(files):
        spk, role, name = labels[k]
        x = fe.load_audio(to_wav(files[k]), SR)
        segs = utterances(x)
        hop, win = 160, 400
        n = 1 + (len(x) - win) // hop
        fr = x[np.arange(win)[None, :] + hop * np.arange(n)[:, None]]
        noise_db = np.percentile(10 * np.log10(np.mean(fr ** 2, axis=1) + 1e-12), 10)
        E = np.stack([emb.embed(board_window(x, s, e)) for s, e in segs]) if segs else np.zeros((0, 128))
        data[k] = (spk, role, name, E)
        print("file %d %-8s %-6s %2d utterances  background %5.1f dB  (%s)"
              % (k, spk, role, len(segs), noise_db, os.path.basename(files[k])))

    templates = {}
    for k, (spk, role, name, E) in data.items():
        if role == "enroll" and len(E):
            use = E[:a.enroll_n] if a.enroll_n else E
            templates[name] = (spk, k, l2(use.mean(axis=0)))

    # ---------------------------------------------------------------- 1. score matrix
    print("\n1) score of each recording's utterances against each voiceprint (mean [min..max])")
    print("   %-24s" % "" + "".join("%-22s" % ("%s (%s)" % (t, templates[t][0])) for t in templates))
    rows = []
    for k, (spk, role, name, E) in data.items():
        line = "   %-24s" % ("file %d %s" % (k, spk))
        for t, (tspk, tk, T) in templates.items():
            if tk == k or not len(E):
                line += "%-22s" % "-"
                continue
            s = E @ T
            line += "%-22s" % ("%.2f [%.2f..%.2f]%s" % (s.mean(), s.min(), s.max(), " *" if tspk == spk else ""))
            for j, v in enumerate(s):
                rows.append(dict(file=k, speaker=spk, utt=j, voiceprint=t, owner=tspk, genuine=int(tspk == spk),
                                 score=float(v)))
        print(line)
    print("   (* = same person)")

    # ---------------------------------------------------------------- 2. the four live tests
    ths = [float(v) for v in a.thresholds.split(",")]
    print("\n2) the tests you did, utterance by utterance (A = would be accepted)")
    for k, (spk, role, name, E) in data.items():
        if role != "test" or name not in templates:
            continue
        T = templates[name][2]
        s = E @ T
        print("   file %d: %s says the word, voiceprint %s (%s)" % (k, spk, name, templates[name][0]))
        print("      scores: " + " ".join("%.2f" % v for v in s))
        for th in ths:
            print("      thr %.2f: %s" % (th, "".join("A" if v >= th else "." for v in s)))

    # ---------------------------------------------------------------- 3. mitigations
    allE = [(spk, k, e) for k, (spk, role, name, E) in data.items() for e in E]

    def trials(score_fn):
        gen, imp = [], []
        for t, (tspk, tk, T) in templates.items():
            for spk, k, e in allE:
                if k == tk:
                    continue
                (gen if spk == tspk else imp).append(score_fn(e, T, tspk, spk))
        return gen, imp

    def others(*spks):
        return np.stack([e for s, k, e in allE if s not in spks])

    def base(e, T, ts, s):
        return float(e @ T)

    def center(e, T, ts, s):
        mu = others(ts, s).mean(axis=0)
        return float(l2(e - mu) @ l2(T - mu))

    def asnorm(e, T, ts, s):
        C = others(ts, s)
        se, st = C @ e, C @ T
        raw = float(e @ T)
        return 0.5 * ((raw - se.mean()) / (se.std() + 1e-6) + (raw - st.mean()) / (st.std() + 1e-6))

    methods = [("baseline", base), ("center", center), ("asnorm", asnorm)]
    if getattr(a, "cohort", ""):
        C = load_cohort(a.cohort, a.cohort_n, emb)
        k_top = min(100, len(C))
        cstats = {}

        def topk(v):
            sc = np.sort(C @ v)[-k_top:]
            return sc.mean(), sc.std() + 1e-6

        def cv_znorm(e, T, ts, s):
            key = id(T)
            if key not in cstats:
                sc = C @ T
                cstats[key] = (sc.mean(), sc.std() + 1e-6)
            m, sd = cstats[key]
            return (float(e @ T) - m) / sd

        def cv_asnorm(e, T, ts, s):
            raw = float(e @ T)
            me, se = topk(e)
            mt, st = topk(T)
            return 0.5 * ((raw - me) / se + (raw - mt) / st)
        methods += [("cv-znorm", cv_znorm), ("cv-asnorm", cv_asnorm)]

    print("\n3) genuine vs impostor (all trials; only 'baseline' is on the cosine scale of the board)")
    res = {}
    for nm, fn in methods:
        g, i = trials(fn)
        if not g or not i:
            print("  not enough trials")
            return
        res[nm] = summarize(nm, g, i)
        if nm == "baseline":            # the board compares the cosine with a threshold: show the trade-off
            g, i = np.asarray(g), np.asarray(i)
            for th in sorted(set(ths + [0.50, 0.55, 0.65])):
                print("      thr %.2f: genuine pass %3.0f%% (%d/%d)   impostor accepted %4.1f%% (%d/%d)"
                      % (th, 100 * np.mean(g >= th), int((g >= th).sum()), len(g),
                         100 * np.mean(i >= th), int((i >= th).sum()), len(i)))
    print("\n   lower EER = better separation. 'center' and 'asnorm' only use OTHER people's recordings")
    print("   from the same room, which the board would have to collect in the field (see notes).")

    out = os.path.join(os.path.expanduser(a.dir), "room_eval_scores.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nper-utterance scores written to", out)


if __name__ == "__main__":
    main()
