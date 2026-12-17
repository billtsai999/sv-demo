"""
Board test with synthetic voices: play the gen_tts.py clips through the loudspeaker while sv_demo.py is running
(normal wake-word mode, someone's voiceprint enrolled), then match sv_demo's results with what was played.

1. play (sv_demo.py open and connected, "Confirm speaker each time" OFF, speaker label e.g. "tts"):
     python tts_play.py play --dir tts_hi --list tts_hi/closest_voices.txt --top 20 --log tts_play_log.csv
   Every clip is played once, then --gap seconds of silence (the board verifies and dumps the audio meanwhile).
   Stop with Ctrl+C; running it again continues after the last clip in the log.

2. match (after closing sv_demo, or at any time - it only reads the files):
     python tts_play.py match --log tts_play_log.csv --results sv_logs/<session>_results.csv --threshold 0.93
   A "verify" row belongs to the latest clip that ended before it (at most --window seconds before).
   Prints: how many clips woke the board, the score of every voice, how many passed the threshold.

3. session: the owner and synthetic impostors TAKE TURNS under several backgrounds, and every row is labelled
   automatically afterwards (no switching of the speaker label in sv_demo):
     python tts_play.py session --log s1.csv --owner-dir owner_clips --owner-name owner --owner-clips 0,1,2,3,4 \
         --tts-dir tts_nordic --tts-list tts_nordic/closest_voices.txt --tts-per-cond 10 \
         --cond quiet white:0.15 pink:0.15 babble:0.3 music:0.3 noise:0.3
   conditions: quiet | white:VOL | pink:VOL | babble:VOL (MUSAN speech test) | music:VOL | noise:VOL |
               dir=FOLDER:VOL  (VOL = afplay volume 0..1 of the background; the voices play at --voice-vol)
   growing background: VOL as LOW-HIGHxN, e.g. white:0.02-0.5x5 = 5 steps from 0.02 to 0.5 (log-spaced), the
   condition's clips are spread over the steps (owner and synthetic in every step); label then writes e.g.
   "white@0.05" as the location, so dump_eval.py --by-loc shows one row per loudness step
   then
     python tts_play.py label --log s1.csv --results sv_logs/<session>_results.csv
   writes speaker (owner name / tts), same_person and location (= condition) into the results csv (backup: .bak).

Run both on the computer the board is connected to (sv_demo's pc_time and this log use that computer's clock).

Background (macOS): --bg-dir FOLDER plays random .wav files from FOLDER (searched recursively) at the same time,
looping, at a random volume from --bg-vol, changing track and volume every --bg-every clips. Use TRAINING files
(e.g. musan_play/music/train), never the test ones that dump_eval.py --test-noise uses. Example, 300 voices x 4
clips with music, for training data (prep_tts.py --board):
     python tts_play.py play --dir tts_hi --top 300 --clips 0,1,2,3 --log tts_play_music.csv \
         --bg-dir musan_play/music/train --voice-vol 0.5 --bg-vol 0.03 0.5
"""
import argparse
import csv
import glob
import math
import random
import datetime as dt
import os
import subprocess
import sys
import time
from collections import defaultdict

import numpy as np

FMT = "%Y-%m-%d %H:%M:%S.%f"


def play_file(path, vol=1.0):
    if sys.platform.startswith("win"):
        import winsound
        winsound.PlaySound(path, winsound.SND_FILENAME)
    elif sys.platform == "darwin":
        subprocess.run(["afplay", "-v", "%.3f" % vol, path], check=True)
    else:
        subprocess.run(["aplay", "-q", path], check=True)


def now():
    return dt.datetime.now().strftime(FMT)[:-3]


class Background:
    """A looping background track played with afplay at the same time as the clips (macOS only)."""

    def __init__(self, folder, vol, every, seed=0):
        self.files = sorted(glob.glob(os.path.join(os.path.expanduser(folder), "**", "*.wav"), recursive=True))
        if not self.files:
            raise SystemExit("no .wav in " + folder)
        if sys.platform != "darwin":
            raise SystemExit("--bg-dir needs macOS (afplay)")
        self.vol, self.every, self.rng = vol, every, random.Random(seed)
        self.proc, self.cur, self.v, self.n = None, "", 0.0, 0
        print("background: %d files from %s, volume %.2f..%.2f, new track every %d clips"
              % (len(self.files), folder, vol[0], vol[1], every))

    def _start(self):
        self.stop()
        self.proc = subprocess.Popen(["afplay", "-v", "%.3f" % self.v, self.cur],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def tick(self):
        """Call before each clip: new track every `every` clips; restart the track if it ended (loop)."""
        if self.n % self.every == 0:
            self.cur = self.rng.choice(self.files)
            lo, hi = math.log(self.vol[0]), math.log(self.vol[1])
            self.v = math.exp(self.rng.uniform(lo, hi))        # log-uniform: every dB step equally likely
            self._start()
            time.sleep(1.0)                                 # let the music start before the voice
        elif self.proc is None or self.proc.poll() is not None:
            self._start()
            time.sleep(1.0)
        self.n += 1
        return os.path.basename(self.cur), self.v

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
        self.proc = None


def cmd_play(a):
    d = os.path.expanduser(a.dir)
    bg = Background(a.bg_dir, a.bg_vol, a.bg_every) if a.bg_dir else None
    voices = []
    if a.list:
        for line in open(os.path.expanduser(a.list), encoding="utf-8"):
            if line.strip():
                voices.append(line.split("\t")[0].strip())
        voices = voices[a.start: a.start + a.top]
    else:
        voices = sorted(v for v in os.listdir(d) if os.path.isdir(os.path.join(d, v)))[a.start: a.start + a.top]
    clips = [int(k) for k in a.clips.split(",")]
    todo = [(v, os.path.join(d, v, "%s_%d.wav" % (v, k))) for v in voices for k in clips]
    todo = [t for t in todo if os.path.exists(t[1])]
    log = os.path.expanduser(a.log)
    done = set()
    if os.path.exists(log):
        done = {r["file"] for r in csv.DictReader(open(log, encoding="utf-8"))}
    new = not os.path.exists(log)
    f = open(log, "a", newline="", encoding="utf-8")
    wr = csv.writer(f)
    if new:
        wr.writerow(["start", "end", "voice", "file", "bg", "bg_vol"])
    if not a.again:                          # resume: skip what this log already has
        todo = [t for t in todo if os.path.relpath(t[1], d) not in done]
    print("%d voices x %d clips: %d to play, about %.0f min" % (len(voices), len(clips), len(todo),
                                                               len(todo) * (a.gap + 2.5) / 60))
    try:
        for i, (v, p) in enumerate(todo):
            b, bv = bg.tick() if bg else ("", 0.0)
            t0 = now()
            play_file(p, a.voice_vol)
            t1 = now()
            wr.writerow([t0, t1, v, os.path.relpath(p, d), b, "%.3f" % bv if bg else ""])
            f.flush()
            print("[%d/%d] %s%s" % (i + 1, len(todo), os.path.basename(p), ("  (bg %s %.2f)" % (b, bv)) if bg else ""))
            time.sleep(a.gap)
    finally:
        if bg:
            bg.stop()
    print("done ->", log)


def make_noise(kind, out_dir, sec=30, rms_db=-18.0):
    """white or pink noise .wav (16 kHz) for a 'white' / 'pink' background"""
    import wave
    os.makedirs(out_dir, exist_ok=True)
    f = os.path.join(out_dir, "%s.wav" % kind)
    if not os.path.exists(f):
        rng = np.random.default_rng(1)
        n = int(sec * 16000)
        x = rng.standard_normal(n)
        if kind == "pink":
            X = np.fft.rfft(x)
            fr = np.fft.rfftfreq(n, 1 / 16000.0)
            X[1:] /= np.sqrt(fr[1:] / fr[1])
            X[0] = 0
            x = np.fft.irfft(X, n)
        x *= 10 ** (rms_db / 20.0) / np.sqrt(np.mean(x ** 2))
        x = np.clip(x, -0.99, 0.99)
        with wave.open(f, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(np.round(x * 32767).astype(np.int16).tobytes())
    return out_dir


def cond_background(spec, gen_dir):
    """'quiet' -> None; 'white:0.15' -> (folder, volume, name)"""
    if spec == "quiet":
        return None
    name, _, vol = spec.rpartition(":")
    if "-" in vol:                            # ramp "0.02-0.5x5": 5 log-spaced levels from 0.02 to 0.5
        rng_, _, nl = vol.partition("x")
        lo, hi = map(float, rng_.split("-"))
        nl = int(nl or 5)
        vol = [math.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * i / max(1, nl - 1)) for i in range(nl)]
    else:
        vol = [float(vol)]
    if name in ("white", "pink"):
        d = os.path.join(gen_dir, name)
        make_noise(name, d)
        return d, vol, name
    folders = {"babble": "musan_play/speech/test", "music": "musan_play/music/test", "noise": "musan_play/noise/test"}
    if name in folders:
        return folders[name], vol, name
    if name.startswith("dir="):
        return name[4:], vol, os.path.basename(os.path.normpath(name[4:]))
    raise SystemExit("unknown condition " + spec)


def cmd_session(a):
    bd, td = os.path.expanduser(a.owner_dir), os.path.expanduser(a.tts_dir)
    owner = [os.path.join(bd, a.owner_name, "%s_%d.wav" % (a.owner_name, k)) for k in map(int, a.owner_clips.split(","))]
    owner = [p for p in owner if os.path.exists(p)]
    voices = [l.split("\t")[0].strip() for l in open(os.path.expanduser(a.tts_list), encoding="utf-8") if l.strip()]
    voices = voices[: a.tts_top]
    tclips = list(map(int, a.tts_clips.split(",")))
    pool = [os.path.join(td, v, "%s_%d.wav" % (v, k)) for k in tclips for v in voices]
    pool = [p for p in pool if os.path.exists(p)]
    if not owner or not pool:
        raise SystemExit("no clips: %d owner, %d synthetic" % (len(owner), len(pool)))
    log = os.path.expanduser(a.log)
    new = not os.path.exists(log)
    f = open(log, "a", newline="", encoding="utf-8")
    wr = csv.writer(f)
    if new:
        wr.writerow(["start", "end", "voice", "file", "bg", "bg_vol", "cond", "speaker"])
    ti = 0
    per = a.tts_per_cond
    n_total = len(a.cond) * (len(owner) + per)
    print("%d conditions x (%d owner + %d synthetic) = %d clips, about %.0f min"
          % (len(a.cond), len(owner), per, n_total, n_total * (a.gap + 2.5) / 60))
    k = 0
    for spec in a.cond:
        bgc = cond_background(spec, os.path.join(os.path.dirname(log) or ".", "bg_generated"))
        levels = bgc[1] if bgc else [0.0]
        bg = Background(bgc[0], (levels[0], levels[0]), 10 ** 6) if bgc else None
        # owner and synthetic take turns: spread the owner's clips evenly between the synthetic ones
        tts = [pool[(ti + j) % len(pool)] for j in range(per)]
        ti += per
        nb, tot = len(owner), len(owner) + per
        pos = {int((j + 0.5) * tot / nb) for j in range(nb)}          # owner slots spread evenly
        seq, bi, tj = [], iter(owner), iter(tts)
        for j in range(tot):
            seq.append((a.owner_name, next(bi)) if j in pos else ("tts", next(tj)))
        print("== condition %s" % spec)
        try:
            for j, (spk, p) in enumerate(seq):
                lv = levels[min(len(levels) - 1, j * len(levels) // len(seq))]
                if bg and len(levels) > 1 and abs(bg.v - lv) > 1e-9 and bg.n > 0:
                    bg.v = lv                                  # louder step: restart the track at the new volume
                    bg._start()
                    time.sleep(1.0)
                b, bv = bg.tick() if bg else ("", 0.0)
                t0 = now()
                play_file(p, a.voice_vol)
                t1 = now()
                voice = os.path.basename(os.path.dirname(p))
                cname = spec.split(":")[0] + ("@%.2f" % bv if bg and len(levels) > 1 else "")
                if a.tag:
                    cname = a.tag + "/" + cname
                wr.writerow([t0, t1, voice, p, b, "%.3f" % bv if bg else "", cname, spk])
                f.flush()
                k += 1
                print("[%d/%d] %-6s %s" % (k, n_total, spk, os.path.basename(p)))
                time.sleep(a.gap)
        finally:
            if bg:
                bg.stop()
        time.sleep(2.0)
    print("done ->", log)


def cmd_label(a):
    plays = list(csv.DictReader(open(os.path.expanduser(a.log), encoding="utf-8")))
    for p in plays:
        p["t0"] = dt.datetime.strptime(p["start"], FMT)
        p["t1"] = dt.datetime.strptime(p["end"], FMT)
    plays.sort(key=lambda p: p["t0"])
    path = os.path.expanduser(a.results)
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    fields = list(rows[0].keys())
    import shutil
    shutil.copy(path, path + ".bak")
    n, used = 0, set()
    for r in rows:
        if r.get("event") != "verify":
            continue
        t = dt.datetime.strptime(r["pc_time"], FMT)
        k = max((i for i, p in enumerate(plays) if t >= p["t0"]), default=None)
        if k is None or (t - plays[k]["t1"]).total_seconds() > a.window or k in used:
            continue
        used.add(k)
        spk = plays[k]["speaker"]
        r["speaker"] = spk
        r["same_person"] = "1" if spk.lower() == (r.get("enrolled") or "").lower() else "0"
        r["location"] = plays[k]["cond"]
        n += 1
    w = csv.DictWriter(open(path, "w", newline="", encoding="utf-8"), fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
    by = defaultdict(lambda: [0, 0])
    for i, p in enumerate(plays):
        by[(p["cond"], p["speaker"])][1] += 1
        by[(p["cond"], p["speaker"])][0] += i in used
    print("%d verify rows labelled (backup %s.bak)" % (n, os.path.basename(path)))
    for (c, s_), (u, t_) in sorted(by.items()):
        print("   %-10s %-6s woke %d of %d" % (c, s_, u, t_))


def cmd_match(a):
    plays = list(csv.DictReader(open(os.path.expanduser(a.log), encoding="utf-8")))
    for p in plays:
        p["t1"] = dt.datetime.strptime(p["end"], FMT)
        p["t0"] = dt.datetime.strptime(p["start"], FMT)
    rows, snr = [], {}
    for rp in a.results:
        for r in csv.DictReader(open(os.path.expanduser(rp), encoding="utf-8-sig")):
            if r.get("event") == "verify" and r.get("score"):
                rows.append((dt.datetime.strptime(r["pc_time"], FMT), float(r["score"]), r.get("enrolled", "")))
                try:
                    snr[rows[-1][0]] = float(r["speech_db"]) - float(r["background_db"])
                except (KeyError, TypeError, ValueError):
                    pass
    rows.sort()
    plays.sort(key=lambda p: p["t1"])
    t_first = dt.datetime.strptime(plays[0]["start"], FMT) if plays else None
    t_last = plays[-1]["t1"] if plays else None
    got = {}                                   # play index -> row index (first verify after that clip)
    delays, outside, late = [], 0, 0
    for j, (t, s, en) in enumerate(rows):
        if t_first is None or t < t_first or (t - t_last).total_seconds() > a.window:
            outside += 1                       # before the first / long after the last clip: not part of this test
            continue
        # the board answers ~0.5 s after the word, often before afplay has returned: use the clip START
        k = max((i for i, p in enumerate(plays) if t >= p["t0"]), default=None)
        if k is None:
            outside += 1
            continue
        d = (t - plays[k]["t1"]).total_seconds()
        if d > a.window:
            late += 1
            continue
        delays.append(d)
        got.setdefault(k, j)
    per_voice = defaultdict(list)
    enrolled = set()
    for i, p in enumerate(plays):
        j = got.get(i)
        per_voice[p["voice"]].append(None if j is None else rows[j][1])
        if j is not None:
            enrolled.add(rows[j][2])
    woke = len(got)
    print("enrolled voiceprint(s): %s" % (", ".join(sorted(e for e in enrolled if e)) or "?"))
    print("%d clips played, %d woke the board and were verified (%.0f%%)"
          % (len(plays), woke, 100.0 * woke / max(1, len(plays))))
    if delays:
        print("delay clip end -> verify row: median %.1f s, max %.1f s; %d extra rows after the same clip"
              % (sorted(delays)[len(delays) // 2], max(delays), len(delays) - woke))
    if late or outside:
        print("verify rows not used: %d more than %.0f s after a clip, %d outside the test (before / after it)"
              % (late, a.window, outside))
    d_snr = [snr[rows[j][0]] for j in got.values() if rows[j][0] in snr]
    if d_snr:
        h = np.histogram(d_snr, bins=[-99, 0, 5, 10, 15, 20, 99])[0]
        print("speech - background (dB) of the verified clips: <0: %d  0-5: %d  5-10: %d  10-15: %d  15-20: %d  >20: %d"
              % tuple(h))
    s_all = [s for t, s, _ in rows]
    if s_all:
        print("all %d verify rows in the results file: max score %.3f" % (len(s_all), max(s_all)))
    print("\n%-34s %5s %6s %6s  scores (- = no wake-up)" % ("voice", "woke", "max", "pass"))
    allv = []
    for v in sorted(per_voice, key=lambda v: -max([x for x in per_voice[v] if x is not None] or [0])):
        s = per_voice[v]
        ok = [x for x in s if x is not None]
        allv += ok
        print("%-34s %2d/%-2d %6s %6d  %s" % (v[-34:], len(ok), len(s), "%.3f" % max(ok) if ok else "-",
                                           sum(x >= a.threshold for x in ok),
                                           " ".join("%.2f" % x if x is not None else "-" for x in s)))
    if allv:
        n_pass = sum(x >= a.threshold for x in allv)
        n_vpass = sum(any(x is not None and x >= a.threshold for x in s) for s in per_voice.values())
        print("\nthreshold %.2f: %d of %d verified clips passed (%.1f%%); %d of %d voices passed at least once"
              % (a.threshold, n_pass, len(allv), 100.0 * n_pass / len(allv), n_vpass, len(per_voice)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("play")
    p.add_argument("--dir", required=True)
    p.add_argument("--list", default="", help="closest_voices.txt from tts_eval.py (else: the first voices by name)")
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--start", type=int, default=0, help="skip the first N voices (use other voices than last time)")
    p.add_argument("--clips", default="0,1,2,3,4,5,6,7")
    p.add_argument("--gap", type=float, default=8.0, help="seconds between clips (verification + audio dump)")
    p.add_argument("--log", default="tts_play_log.csv")
    p.add_argument("--again", action="store_true", help="play every clip even if the log already has it")
    p.add_argument("--bg-dir", default="", help="background .wav files played at the same time (macOS)")
    p.add_argument("--bg-vol", type=float, nargs=2, default=(0.03, 0.5),
                   help="background afplay volume range (0..1, log-uniform)")
    p.add_argument("--voice-vol", type=float, default=0.5,
                   help="afplay volume of the voice clips (macOS); below 1 leaves room for loud music")
    p.add_argument("--bg-every", type=int, default=8, help="new background track / volume every N clips")
    m = sub.add_parser("match")
    m.add_argument("--log", required=True)
    m.add_argument("--results", nargs="+", required=True)
    m.add_argument("--threshold", type=float, default=0.93)
    m.add_argument("--window", type=float, default=9.0, help="max seconds from a clip's end to its verify row")
    se = sub.add_parser("session")
    se.add_argument("--log", required=True)
    se.add_argument("--owner-dir", default="owner_clips")
    se.add_argument("--owner-name", default="owner")
    se.add_argument("--owner-clips", default="0,1,2,3,4")
    se.add_argument("--tts-dir", default="tts_nordic")
    se.add_argument("--tts-list", default="tts_nordic/closest_voices.txt")
    se.add_argument("--tts-top", type=int, default=20)
    se.add_argument("--tts-clips", default="0,1,2,3,4,5")
    se.add_argument("--tts-per-cond", type=int, default=10)
    se.add_argument("--cond", nargs="+", default=["quiet", "white:0.15", "babble:0.3", "music:0.3"])
    se.add_argument("--voice-vol", type=float, default=1.0)
    se.add_argument("--tag", default="", help="placement / place label put in front of the condition, e.g. liv_100cm")
    se.add_argument("--gap", type=float, default=8.0)
    lb = sub.add_parser("label")
    lb.add_argument("--log", required=True)
    lb.add_argument("--results", required=True)
    lb.add_argument("--window", type=float, default=9.0)
    a = ap.parse_args()
    {"play": cmd_play, "match": cmd_match, "session": cmd_session, "label": cmd_label}[a.cmd](a)


if __name__ == "__main__":
    main()
