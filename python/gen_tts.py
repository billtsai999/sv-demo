"""
Generate a wake word ("Hi Nordic") spoken by many synthetic voices (Piper TTS, runs offline on the Mac CPU).

    pip install piper-tts scipy
    mkdir -p piper && cd piper
    python -m piper.download_voices en_US-libritts_r-medium          # 904 speakers, about 80 MB
    cd ..
    python gen_tts.py --voice piper/en_US-libritts_r-medium.onnx --out tts_hi --speakers 200 --per-speaker 8

    "hi nordic", short clips for dmic_record.py --sync (the whole clip must fit in the board's 2 s capture):
    python gen_tts.py --voice piper/en_US-libritts_r-medium.onnx --out tts_nordic --phrase nordic \
        --speakers 300 --per-speaker 6 --lead 0.15 --tail 0.35

Output (16 kHz mono int16, like the board):
    tts_hi/<voice>_s<id>/<voice>_s<id>_<k>.wav     1.2 s silence, the phrase, 0.8 s silence
    tts_hi/manifest.csv                             text and synthesis settings of every file
Each file of a speaker uses another spelling / speed / prosody setting, so the clips of one voice are not identical
(like a person saying it several times). Several --voice models can be given; speaker ids are picked at random.
"""
import argparse
import csv
import io
import os
import wave

import numpy as np
from scipy.signal import resample_poly

PHRASES = {
    "nordic": ["Hi Nordic", "Hi, Nordic", "hi nordic!", "Hi Nordic.", "Hi Nordic?", "Hi, Nordic!"],
    # similar-sounding phrases that must NOT wake the board (negatives for the keyword model)
    "nordic_neg": ["Hi Nora", "Hi Norton", "Hey Norman", "Nordic", "Hi Doctor", "Hi Nordstrom", "I know Dick",
                   "Hi Norway", "Hi Morning", "Hi Nerdy"],
}
SR = 16000


def synth(voice, cfg_cls, text, spk, ls, ns, nw):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        voice.synthesize_wav(text, w, syn_config=cfg_cls(speaker_id=spk, length_scale=ls, noise_scale=ns,
                                                        noise_w_scale=nw))
    buf.seek(0)
    with wave.open(buf, "rb") as r:
        sr = r.getframerate()
        x = np.frombuffer(r.readframes(r.getnframes()), np.int16).astype(np.float64) / 32768.0
    if sr != SR:
        from math import gcd
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g)
    return x


def trim(x, rel_db=-40.0):
    """Cut the TTS's own leading / trailing silence (frames more than 40 dB below the loudest one)."""
    n = len(x) // 160
    if n == 0:
        return x
    db = 10 * np.log10((x[: n * 160].reshape(n, 160) ** 2).mean(axis=1) + 1e-12)
    on = np.where(db > db.max() + rel_db)[0]
    return x[on[0] * 160:(on[-1] + 1) * 160] if len(on) else x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", nargs="+", required=True, help="Piper .onnx model(s) (the .onnx.json must be beside it)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--speakers", type=int, default=200, help="voices per model (at most its number of speakers)")
    ap.add_argument("--per-speaker", type=int, default=8)
    ap.add_argument("--rms-db", type=float, default=-24.0, help="loudness of the phrase (dBFS)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--phrase", default="nordic", help="nordic, nordic_neg, or your own: \"Text 1|Text 2|...\"")
    ap.add_argument("--lead", type=float, default=1.2, help="seconds of silence before the phrase")
    ap.add_argument("--tail", type=float, default=0.8, help="seconds of silence after the phrase")
    a = ap.parse_args()
    texts = PHRASES.get(a.phrase) or [t.strip() for t in a.phrase.split("|") if t.strip()]
    print("phrases:", " / ".join(texts))
    from piper import PiperVoice, SynthesisConfig

    rng = np.random.default_rng(a.seed)
    out = os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)
    man_path = os.path.join(out, "manifest.csv")
    new = not os.path.exists(man_path)
    man = open(man_path, "a", newline="", encoding="utf-8")
    wr = csv.writer(man)
    if new:
        wr.writerow(["file", "voice", "speaker_id", "text", "length_scale", "noise_scale", "noise_w", "speech_s"])
    lead, tail = np.zeros(int(a.lead * SR)), np.zeros(int(a.tail * SR))
    for vp in a.voice:
        vp = os.path.expanduser(vp)
        voice = PiperVoice.load(vp)
        name = os.path.basename(vp).replace(".onnx", "")
        n_spk = max(1, int(voice.config.num_speakers))
        ids = sorted(rng.permutation(n_spk)[: min(a.speakers, n_spk)].tolist())
        print("%s: %d speakers in the model, using %d" % (name, n_spk, len(ids)))
        for j, spk in enumerate(ids):
            d = os.path.join(out, "%s_s%03d" % (name, spk))
            os.makedirs(d, exist_ok=True)
            for k in range(a.per_speaker):
                f = os.path.join(d, "%s_s%03d_%d.wav" % (name, spk, k))
                text = texts[k % len(texts)]
                ls, ns, nw = rng.uniform(0.85, 1.25), rng.uniform(0.4, 0.9), rng.uniform(0.5, 1.0)
                if os.path.exists(f):
                    continue
                x = trim(synth(voice, SynthesisConfig, text, spk if n_spk > 1 else None, ls, ns, nw))
                x *= 10 ** (a.rms_db / 20.0) / (np.sqrt(np.mean(x ** 2)) + 1e-9)
                x *= min(1.0, 0.89 / (np.abs(x).max() + 1e-9))
                y = np.concatenate([lead, x, tail])
                with wave.open(f, "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(SR)
                    w.writeframes(np.round(y * 32767).astype(np.int16).tobytes())
                wr.writerow([os.path.relpath(f, out), name, spk, text, "%.2f" % ls, "%.2f" % ns, "%.2f" % nw,
                             "%.2f" % (len(x) / SR)])
            man.flush()
            if (j + 1) % 20 == 0 or j + 1 == len(ids):
                print("  %d/%d speakers done" % (j + 1, len(ids)))
    print("done ->", out)


if __name__ == "__main__":
    main()
