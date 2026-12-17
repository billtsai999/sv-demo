"""
Play audio files through a loudspeaker and store what the board's DMIC heard, as <same name>_dmic.wav.

Needs the firmware's CAPTURE mode (sv_app.c, Button 3 toggles it): the board then sends 2.0 s chunks of raw audio
continuously (ids from 1000000). This script plays each file, keeps the chunks recorded while it was playing,
joins them and saves them with the same relative path:

    <src>/noise/train/free-sound/noise-free-sound-0001.wav
 -> <out>/noise/train/free-sound/noise-free-sound-0001_dmic.wav

There are gaps between chunks (the board stops recording while it sends a chunk), so a 30 s file gives about
15 to 20 s of board audio at 1,000,000 baud. That is fine for noise / music / babble augmentation.

Usage (close sv_demo.py first: the COM port can only be opened once):
    python dmic_record.py --src musan_play --out musan_dmic --check        # set the speaker volume first
    python dmic_record.py --src musan_play --out musan_dmic                # then record everything
Stopping and starting again continues where it stopped (files already recorded are skipped).

Playback: Windows uses the built-in winsound, macOS afplay, Linux aplay. Requires: pip install pyserial

--sync: for SHORT clips (a wake word, e.g. gen_tts.py --phrase nordic --lead 0.15 --tail 0.35): each clip is played
right after the board finished sending a chunk, i.e. when it has just started recording the next 2 s, so the
whole clip lands in ONE chunk. That 2 s chunk is saved as <name>_dmic.wav (the word plus the room around it).
A chunk where the word touches the start or the end (cut off) is recorded again (--retries). One clip per
capture cycle: about 6 s per clip at 1,000,000 baud.
    python dmic_record.py --src tts_nordic --out tts_nordic_dmic --sync --check     # level check first
    python dmic_record.py --src tts_nordic --out tts_nordic_dmic --sync
"""
import argparse
import array
import base64
import binascii
import csv
import math
import os
import re
import subprocess
import sys
import threading
import time
import wave
import zlib

import serial
from serial.tools import list_ports

CAPTURE_ID_BASE = 1000000
CHUNK_S = 2.0
RE_BEGIN = re.compile(r"SVDUMP,BEGIN,id=(\d+),samples=(\d+),rate=(\d+)")
RE_DATA = re.compile(r"SVD,(\d+),(\d+),([A-Za-z0-9+/=]+)")
RE_END = re.compile(r"SVDUMP,END,id=(\d+),crc=([0-9a-fA-F]{8})")
RE_CAP = re.compile(r"SVCAPTURE,([01])")


class Receiver(threading.Thread):
    """Reads the board's log and collects complete capture chunks: (receive time of BEGIN, int16 bytes)."""

    def __init__(self, port, baud):
        super().__init__(daemon=True)
        self.ser = serial.Serial(port, baud, timeout=0.2)
        self.lock = threading.Lock()
        self.chunks = []                 # (t_begin, pcm bytes)
        self.cur = {}                    # id -> dict
        self.bad = 0
        self.capture_state = None
        self.last_rx = time.monotonic()
        self.end_evt = threading.Event()         # set at every chunk END (the board starts recording again)
        self.end_t = 0.0

    def run(self):
        buf = b""
        while True:
            data = self.ser.read(4096)
            if not data:
                continue
            self.last_rx = time.monotonic()
            buf += data
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                self.on_line(line.decode("utf-8", "replace"))

    def on_line(self, s):
        if "SVD" not in s:
            m = RE_CAP.search(s)
            if m:
                self.capture_state = int(m.group(1))
            return
        m = RE_DATA.search(s)
        if m:
            d = self.cur.get(int(m.group(1)))
            if d is not None:
                try:
                    d["chunks"][int(m.group(2))] = base64.b64decode(m.group(3), validate=True)
                except (ValueError, binascii.Error):
                    pass
            return
        m = RE_BEGIN.search(s)
        if m:
            i = int(m.group(1))
            if i >= CAPTURE_ID_BASE:
                self.cur[i] = {"t": time.monotonic(), "samples": int(m.group(2)), "chunks": {}}
            return
        m = RE_END.search(s)
        if m:
            if int(m.group(1)) >= CAPTURE_ID_BASE:
                self.end_t = time.monotonic()
                self.end_evt.set()
            d = self.cur.pop(int(m.group(1)), None)
            if d is None:
                return
            need = -(-d["samples"] * 2 // 96)
            if any(k not in d["chunks"] for k in range(need)):
                self.bad += 1
                return
            pcm = b"".join(d["chunks"][k] for k in range(need))
            if len(pcm) != d["samples"] * 2 or (zlib.crc32(pcm) & 0xFFFFFFFF) != int(m.group(2), 16):
                self.bad += 1
                return
            with self.lock:
                self.chunks.append((d["t"], pcm))

    def take(self, t_from, t_to):
        """Chunks whose 2 s of audio lie completely inside [t_from, t_to]."""
        with self.lock:
            return [p for t, p in self.chunks if t - CHUNK_S >= t_from and t <= t_to]

    def pending_before(self, t_to):
        return any(d["t"] <= t_to for d in list(self.cur.values()))

    def prune(self, t):
        with self.lock:
            self.chunks = [c for c in self.chunks if c[0] > t]


def play(path):
    if sys.platform.startswith("win"):
        import winsound
        winsound.PlaySound(path, winsound.SND_FILENAME)
    elif sys.platform == "darwin":
        subprocess.run(["afplay", path], check=True)
    else:
        subprocess.run(["aplay", "-q", path], check=True)


def join(chunks, fade=160):
    """Join 2 s chunks with a 10 ms cross-fade (the board stopped recording between them)."""
    out = array.array("h")
    for pcm in chunks:
        x = array.array("h")
        x.frombytes(pcm)
        if out and len(out) >= fade:
            for k in range(fade):
                w = (k + 1) / (fade + 1)
                out[len(out) - fade + k] = int(round(out[len(out) - fade + k] * (1 - w) + x[k] * w))
            out.extend(x[fade:])
        else:
            out.extend(x)
    return out


def levels(x):
    """(loud level, quiet level, peak) in dBFS: 90th / 10th percentile of 10 ms frame power."""
    n = len(x) // 160
    if n == 0:
        return -120.0, -120.0, 0
    p = sorted(sum(v * v for v in x[i * 160:(i + 1) * 160]) / 160.0 for i in range(n))
    db = lambda v: 10 * math.log10(v / 32768.0 ** 2 + 1e-12)
    return db(p[int(0.9 * (n - 1))]), db(p[int(0.1 * (n - 1))]), max(abs(v) for v in x)


def save(path, x):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path + ".part", "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(x.tobytes())
    os.replace(path + ".part", path)


def pick_port(name):
    if name:
        return name
    ports = list(list_ports.comports())
    good = [p for p in ports if re.search(r"jlink|j-link|segger|nrf", (p.description or "") + (p.manufacturer or ""), re.I)]
    for p in ports:
        print("  %s  %s" % (p.device, p.description))
    if not good:
        sys.exit("no J-Link / nRF COM port found: use --port COMxx")
    print("using", good[0].device)
    return good[0].device


def record_one(rx, path, lead):
    t0 = time.monotonic()
    play(path)
    t1 = time.monotonic()
    deadline = time.monotonic() + 20
    while rx.pending_before(t1) and time.monotonic() < deadline:
        time.sleep(0.1)                                    # chunks recorded during playback still arriving
    got = rx.take(t0 + lead, t1 - 0.05)
    rx.prune(t1)
    return got, t1 - t0


def speech_span(x, rel_db=12.0):
    """(first, last, n) 10 ms blocks of the word: blocks more than rel_db above the chunk's quiet level."""
    n = len(x) // 160
    p = [sum(v * v for v in x[i * 160:(i + 1) * 160]) / 160.0 + 1e-9 for i in range(n)]
    db = [10 * math.log10(v) for v in p]
    floor = sorted(db)[n // 10]
    on = [i for i, v in enumerate(db) if v > floor + rel_db]
    return (on[0], on[-1], n) if on else (None, None, n)


def record_one_sync(rx, path, lead_s, retries):
    """Play the clip just after a chunk END and return the 2 s chunk that contains it (pcm, first_s, last_s, tries)."""
    for k in range(retries + 1):
        rx.end_evt.clear()
        if not rx.end_evt.wait(15):
            return None, "no chunk END from the board for 15 s (capture mode off?)", k + 1
        time.sleep(lead_s)
        t_play = time.monotonic()
        play(path)
        deadline = time.monotonic() + 12
        got = None
        while time.monotonic() < deadline and got is None:
            with rx.lock:
                later = [c for c in rx.chunks if c[0] > t_play]
            if later:
                got = min(later)[1]
            else:
                time.sleep(0.05)
        with rx.lock:
            rx.chunks = [c for c in rx.chunks if c[0] > t_play + 0.5]
        if got is None:
            continue
        x = array.array("h")
        x.frombytes(got)
        a, b, n = speech_span(x)
        if a is not None and a >= 3 and b <= n - 4:
            return x, (a * 0.01, (b + 1) * 0.01), k + 1
    return None, "word cut off or not found in %d tries (clip longer than ~1.6 s, or too quiet?)" % (retries + 1), retries + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder with the .wav files to play (searched recursively)")
    ap.add_argument("--out", required=True, help="where the _dmic.wav files go (same sub-folders)")
    ap.add_argument("--port", default="", help="COM port (default: the J-Link / nRF port)")
    ap.add_argument("--baud", type=int, default=1000000)
    ap.add_argument("--gap", type=float, default=1.5, help="seconds of silence between files")
    ap.add_argument("--lead", type=float, default=0.4, help="seconds ignored after playback starts")
    ap.add_argument("--check", action="store_true", help="measure the board's noise floor, play one file, report")
    ap.add_argument("--check-file", default="", help="file (relative to --src) to play for --check")
    ap.add_argument("--sync", action="store_true", help="short clips: one clip per 2 s capture chunk (see top)")
    ap.add_argument("--sync-lead", type=float, default=0.05, help="--sync: seconds after the chunk END to start")
    ap.add_argument("--retries", type=int, default=2, help="--sync: tries again when the word was cut off")
    a = ap.parse_args()
    src, out = os.path.abspath(os.path.expanduser(a.src)), os.path.abspath(os.path.expanduser(a.out))
    files = sorted(os.path.join(r, f) for r, _, fs in os.walk(src) for f in fs
                   if f.lower().endswith(".wav") and not f.lower().endswith("_dmic.wav"))
    if not files:
        sys.exit("no .wav in " + src)
    rx = Receiver(pick_port(a.port), a.baud)
    rx.start()

    print("waiting for capture chunks from the board (press Button 3 if capture mode is off) ...")
    t = time.monotonic()
    while not rx.chunks and time.monotonic() - t < 15:
        time.sleep(0.2)
    if not rx.chunks:
        sys.exit("no capture chunks received: check Button 3 (capture mode), the COM port and the baud rate"
                 + (" (bad chunks: %d)" % rx.bad if rx.bad else ""))
    floor = levels(join([rx.chunks[-1][1]]))
    print("board is sending audio. silence level: %.1f dBFS" % floor[0])

    if a.check and a.sync:
        f0 = os.path.join(src, a.check_file) if a.check_file else files[0]
        x, info, tries = record_one_sync(rx, f0, a.sync_lead, a.retries)
        if x is None:
            sys.exit("check failed: " + info)
        loud, quiet, peak = levels(x)
        print("played %s: word at %.2f..%.2f s of the 2 s chunk (%d tries), %.1f dBFS, %.1f dB above silence, peak %d"
              % (os.path.basename(f0), info[0], info[1], tries, loud, loud - floor[0], peak))
        chk = os.path.join(out, "_check_dmic.wav")
        save(chk, x)
        print("   recording saved for listening:", chk)
        if peak >= 32000:
            print("-> CLIPPING: turn the speaker down")
        elif loud - floor[0] < 20:
            print("-> too quiet: turn the speaker up (at least 20 dB above silence)")
        else:
            print("-> level OK")
        return
    if a.check:
        f0 = os.path.join(src, a.check_file) if a.check_file else files[0]
        files = [f0]
        got, dur = record_one(rx, f0, a.lead)
        if not got:
            sys.exit("nothing recorded while playing (file shorter than about 3 s?)")
        x = join(got)
        loud, quiet, peak = levels(x)
        print("played %s (%.1f s): board heard %.1f dBFS (quiet parts %.1f), peak %d, %.1f dB above silence"
              % (os.path.basename(files[0]), dur, loud, quiet, peak, loud - floor[0]))
        big = [i for i, v in enumerate(x) if abs(v) >= 16384]
        if big:
            print("   samples above half scale: %d, first at %.2f s, last at %.2f s of %.1f s recorded"
                  % (len(big), big[0] / 16000, big[-1] / 16000, len(x) / 16000))
        chk = os.path.join(out, "_check_dmic.wav")
        save(chk, x)
        print("   recording saved for listening:", chk)
        if peak >= 32000:
            print("-> CLIPPING: turn the speaker down")
        elif loud < -45 or loud - floor[0] < 20:
            print("-> too quiet: turn the speaker up (aim for about -40 to -25 dBFS, at least 20 dB above silence)")
        else:
            print("-> level OK")
        return

    man_path = os.path.join(out, "manifest.csv")
    os.makedirs(out, exist_ok=True)
    new = not os.path.exists(man_path)
    man = open(man_path, "a", newline="", encoding="utf-8")
    wr = csv.writer(man)
    if new:
        wr.writerow(["source", "dmic", "word_start_s" if a.sync else "played_s",
                     "word_end_s" if a.sync else "recorded_s", "loud_db", "quiet_db", "peak"])
    todo = [f for f in files if not os.path.exists(
        os.path.join(out, os.path.splitext(os.path.relpath(f, src))[0] + "_dmic.wav"))]
    print("%d files, %d already recorded, %d to go" % (len(files), len(files) - len(todo), len(todo)))
    t_start = time.monotonic()
    for k, f in enumerate(todo):
        rel = os.path.relpath(f, src)
        dst = os.path.join(out, os.path.splitext(rel)[0] + "_dmic.wav")
        if a.sync:
            x, info, tries = record_one_sync(rx, f, a.sync_lead, a.retries)
            if x is None:
                print("[%d/%d] %s: %s - skipped" % (k + 1, len(todo), rel, info))
                continue
            loud, quiet, peak = levels(x)
            save(dst, x)
            wr.writerow([rel, os.path.relpath(dst, out), "%.2f" % info[0], "%.2f" % info[1], "%.1f" % loud,
                         "%.1f" % quiet, peak])
            man.flush()
            el = time.monotonic() - t_start
            print("[%d/%d] %s: word %.2f..%.2f s, %.1f dBFS%s%s, about %.0f min left"
                  % (k + 1, len(todo), rel, info[0], info[1], loud, "  CLIPPING" if peak >= 32000 else "",
                     "" if tries == 1 else "  (%d tries)" % tries, el / (k + 1) * (len(todo) - k - 1) / 60))
            continue
        got, dur = record_one(rx, f, a.lead)
        if time.monotonic() - rx.last_rx > 5:
            print("WARNING: nothing received from the board for 5 s")
        if not got:
            print("[%d/%d] %s: nothing recorded (too short, or capture mode off) - skipped" % (k + 1, len(todo), rel))
        else:
            x = join(got)
            loud, quiet, peak = levels(x)
            save(dst, x)
            wr.writerow([rel, os.path.relpath(dst, out), "%.1f" % dur, "%.1f" % (len(x) / 16000),
                         "%.1f" % loud, "%.1f" % quiet, peak])
            man.flush()
            el = time.monotonic() - t_start
            print("[%d/%d] %s: %.1f s recorded of %.1f s, %.1f dBFS%s, about %.0f min left"
                  % (k + 1, len(todo), rel, len(x) / 16000, dur, loud, "  CLIPPING" if peak >= 32000 else "",
                     el / (k + 1) * (len(todo) - k - 1) / 60))
        time.sleep(a.gap)
    print("done. bad chunks (dropped): %d" % rx.bad)


if __name__ == "__main__":
    main()
