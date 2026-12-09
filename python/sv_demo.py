#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Speaker verification demo viewer for the nRF54LM20B (COM port log -> live UI).

Shows
  * REGISTER / NORMAL mode
  * enrollment progress (n / N) and how close each new sample is to the previous ones
    (and, when re-registering, to the voiceprint that is currently stored)
  * NORMAL mode: wake word detected -> ACCEPTED / REJECTED, with score and threshold
  * a live waveform animation driven by the "SVAUDIO,<min>,<max>,<rms>" lines of the firmware

Run:        python sv_demo.py                (finds the board by itself: probes every COM port)
            python sv_demo.py --port COM5    (optional: use one specific port, no probing)
            python sv_demo.py --simulate     (no hardware: built-in simulator)
            python sv_demo.py --selftest     (check the log parser, no window)
Needs:      Python 3.8+, pyserial  ->  pip install pyserial        (tkinter ships with Python on Windows)
Logs:       every connection is also saved to  <folder of this script>/sv_logs/<date>_<port>.log
"""
import argparse
import collections
import datetime
import base64
import json
import math
import os
import queue
import random
import re
import subprocess
import sys
import threading
import time
import wave
import zlib

try:
    import serial
    import serial.tools.list_ports
except ImportError:          # the simulator still works without pyserial
    serial = None

# ---------------------------------------------------------------------------------------------
# Texts
# ---------------------------------------------------------------------------------------------
WAKE_WORD_DEFAULT = "Hi Nordic"

TXT = {
    "en": {
        "title": "Speaker Verification Demo  ·  nRF54LM20B",
        "port": "COM port", "auto": "Auto detect", "refresh": "Refresh", "connect": "Connect", "disconnect": "Disconnect",
        "off": "Disconnected", "on": "Connected", "scanning": "Scanning {p}…", "scan_idle": "Scanning…",
        "no_device": "No device found, still scanning…", "busy": "{p} is in use by another program (close any serial terminal)",
        "auto_found": "Found {p} automatically", "demo": "Demo simulator", "demo_stop": "Stop simulator",
        "savelog": "Save log", "openlog": "Open folder", "showlog": "Show log",
        "wakeword": "Wake word",
        "mode_register": "REGISTER MODE", "mode_normal": "NORMAL MODE", "mode_wait": "Waiting for device…",
        "reg_hint": "Say \"{ww}\" {n} times, about 2 s apart",
        "reg_progress": "Enrolled {k} / {n}",
        "first_sample": "Reference", "vs_prev": "vs previous", "vs_stored": "stored",
        "legend": "Number = similarity to the previous sample (closer to 1 = more alike)   stored = vs the voiceprint currently stored",
        "adapt_info": "Voiceprint updates: {n}", "adapt_now": "✓ Voiceprint updated by use",
        "very_close": "Very close", "close": "Close", "ok": "Acceptable", "far": "Too different",
        "sample_rejected": "Sample rejected: too different from the previous ones ({c:.2f} < {m:.2f}). Please say it again",
        "complete": "Enrollment complete", "stored": "Voiceprint stored in RRAM",
        "store_fail": "Could not write the voiceprint to RRAM (lost at reset)",
        "normal_wait": "Waiting for the wake word \"{ww}\"", "detected": "Wake word detected, checking speaker…",
        "accepted": "ACCEPTED  enrolled user", "rejected": "REJECTED  not the enrolled user",
        "too_noisy": "TOO NOISY  please try again",
        "score": "Score", "threshold": "Threshold", "history": "Recent results",
        "cleared": "Enrolled voiceprint cleared", "loaded": "Enrolled voiceprint loaded", "no_enrolled": "No enrolled user: please register",
        "bank_stored": "This place was learned (voiceprint bank {n}/40)",
        "no_history": "Less than 1.6 s of audio since boot, please try again", "too_soon": "Please wait at least 2 s between utterances",
        "mic": "Microphone", "silence": "silence", "no_pyserial": "pyserial not found: run  pip install pyserial",
        "enrolled_lbl": "Enrolled", "speaker_lbl": "Speaking now", "location_lbl": "Location", "env_lbl": "Environment",
        "envs": "quiet,normal,noisy", "stats": "Owner accepted {ga}/{gt}   Impostor accepted {ia}/{it}",
        "reset_stats": "Reset stats", "no_speaker": "Choose who is speaking now (top bar) so results can be labelled",
        "fw_lbl": "Firmware", "fw_auto": "Updated from the device: {k} = {v}",
        "level": "Level {s:.1f} dBFS   background {f:.1f} dBFS (gap {n:.1f} dB)", "level_low": "   low: too far from the microphone?",
        "sample_quiet": "Too quiet ({l:.1f} dBFS < {m:.0f} dBFS): please come closer and say it again",
        "dump_prog": "↓ receiving audio #{i}  {p:.0f}%", "dump_ok": "✓ audio #{i} saved", "dump_bad": "✗ audio #{i} incomplete, not saved",
        "dump_nolog": "audio #{i} received but 'Save log' is off: not saved",
        "who_spoke": "Who said it?", "who_default": "recorded as '{d}' in {s} s", "who_none": "left unlabelled in {s} s",
        "skip": "Skip", "confirm_each": "Confirm speaker each time",
        "fw_bad": "CONFIG_SV_ACCEPT_THRESHOLD must be an integer 0..1000 (650 means 0.65)",
        "conn_fail": "Cannot open {p}: {e}", "lost": "Connection lost: {e}", "heard": "Wake word heard",
        "confirm_offer": "Was this you?  Press Button 1 within {s} s to learn this voice",
        "confirm_offer_sub": "score {sc:.2f} (threshold {th:.2f})  -  this attempt stays rejected, say it again after learning",
        "confirm_stored": "Voice learned ({c} confirmed, bank {b}/40)  -  please say the wake word again",
        "confirm_expired": "Not confirmed: nothing learned",
        "confirm_denied_rate": "Not learned: only one confirmation per minute",
        "confirm_denied": "Not learned ({r})",
        "confirm_skip_anchor": "Close, but too different from the enrolled voice to learn (anchor {a:.2f})",
        "confirm_skip_snr": "Close, but too noisy to learn ({x:.0f} dB above background)",
    },
}

# ---------------------------------------------------------------------------------------------
# Log parser: text lines of the firmware -> events
# ---------------------------------------------------------------------------------------------
ANSI = re.compile(r"(?:\x1b)?\[[0-9;]*m")        # colour codes (some terminals drop the ESC byte)
RE_AUDIO = re.compile(r"SVAUDIO,(-?\d+),(-?\d+),(\d+)")
RE_CONFIG = re.compile(r"SVCONFIG,thr=(\d+),speech_only=([01])(?:,min_level=(-?\d+))?")
RE_LEVEL = re.compile(r"SVLEVEL,(-?[0-9.]+),(-?[0-9.]+)(?:,id=(\d+))?")
RE_DUMP_DATA = re.compile(r"SVD,(\d+),(\d+),([A-Za-z0-9+/=]+)")
RE_DUMP_BEGIN = re.compile(r"SVDUMP,BEGIN,id=(\d+),samples=(\d+),rate=(\d+),window=(\d+)")
RE_DUMP_END = re.compile(r"SVDUMP,END,id=(\d+),crc=([0-9a-fA-F]{8})")
RE_QUIET = re.compile(r"Sample rejected: too quiet \(speech\s*(-?[0-9.]+) dBFS\s*<\s*(-?\d+)")
RE_STATE = re.compile(r"SVSTATE,(REGISTER|NORMAL),(\d+),(\d+),([01])(?:,(\d+))?")
RE_ADAPT = re.compile(r"SVADAPT,(\d+),(-?[0-9.]+),([0-9.]+),(-?[0-9.]+)")
RE_REG = re.compile(r"REGISTER mode: say the wake word (\d+) times")
RE_NORMAL = re.compile(r"NORMAL mode")
RE_SAVED = re.compile(r"Enrollment sample saved \((\d+)/(\d+)\)")
RE_CONS = re.compile(r"Consistency with previous samples:\s*(-?[0-9.]+)")
RE_STORED_SIM = re.compile(r"Similarity to the stored voiceprint:\s*(-?[0-9.]+)")
RE_REJECT = re.compile(r"Sample rejected.*?cosine\s*(-?[0-9.]+)\s*<\s*([0-9.]+)")
RE_COMPLETE = re.compile(r"Enrollment complete \((\d+)/(\d+)\)")
RE_RESULT = re.compile(r"Speaker check: score\s*(-?[0-9.]+), threshold\s*([0-9.]+)\s*->\s*(ACCEPTED|REJECTED)")
RE_BUTTON = re.compile(r"Button (\d):")
RE_BANK = re.compile(r"SVBANK,anchor=(-?[0-9.]+),final=(-?[0-9.]+),n=(\d+)")
RE_BANK_STORED = re.compile(r"SVBANK,stored,slot=(\d+),n=(\d+)")
RE_CONFIRM = re.compile(r"SVCONFIRM,(offer|skip|stored|denied|expired),?(.*)")


def kv(text):
    """'id=7,score=0.743,reason=rate' -> dict (values as str)"""
    out = {}
    for part in text.split(","):
        k, _, v = part.strip().partition("=")
        if k and _:
            out[k] = v.split()[0] if v.split() else v
    return out


def clean_line(raw):
    return ANSI.sub("", raw).strip()


def parse_line(raw):
    """Returns a list of event tuples for one log line (usually 0 or 1)."""
    s = clean_line(raw)
    if not s:
        return []
    if "SVD" in s:
        m = RE_DUMP_DATA.search(s)
        if m:
            return [("dump_data", int(m.group(1)), int(m.group(2)), m.group(3))]
        m = RE_DUMP_BEGIN.search(s)
        if m:
            return [("dump_begin", int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)))]
        m = RE_DUMP_END.search(s)
        if m:
            return [("dump_end", int(m.group(1)), int(m.group(2), 16))]
    m = RE_AUDIO.search(s)
    if m:
        return [("audio", int(m.group(1)), int(m.group(2)), int(m.group(3)))]
    m = RE_CONFIG.search(s)
    if m:
        return [("config", int(m.group(1)), int(m.group(2)),
                 int(m.group(3)) if m.group(3) is not None else None)]
    m = RE_LEVEL.search(s)
    if m:
        return [("level", float(m.group(1)), float(m.group(2)),
                 int(m.group(3)) if m.group(3) is not None else None)]
    m = RE_QUIET.search(s)
    if m:
        return [("quiet", float(m.group(1)), float(m.group(2)))]
    m = RE_STATE.search(s)
    if m:
        return [("state", m.group(1), int(m.group(2)), int(m.group(3)), m.group(4) == "1",
                 int(m.group(5)) if m.group(5) is not None else None)]
    m = RE_ADAPT.search(s)
    if m:
        return [("adapt", int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)))]
    m = RE_RESULT.search(s)
    if m:
        ev = ("result", float(m.group(1)), float(m.group(2)), m.group(3) == "ACCEPTED")
        return [ev + (True,)] if "too noisy" in s else [ev]       # noise gate (CONFIG_SV_VERIFY_MIN_SNR_DB)
    m = RE_SAVED.search(s)
    if m:
        return [("saved", int(m.group(1)), int(m.group(2)))]
    m = RE_CONS.search(s)
    if m:
        return [("consistency", float(m.group(1)))]
    m = RE_STORED_SIM.search(s)
    if m:
        return [("stored_sim", float(m.group(1)))]
    m = RE_REJECT.search(s)
    if m:
        return [("rejected", float(m.group(1)), float(m.group(2)))]
    m = RE_COMPLETE.search(s)
    if m:
        return [("complete", int(m.group(2)))]
    m = RE_REG.search(s)
    if m:
        return [("mode_register", int(m.group(1)))]
    if RE_NORMAL.search(s):
        return [("mode_normal",)]
    if "Wake word detected" in s:
        return [("detected",)]
    m = RE_BANK.search(s)
    if m:
        return [("bank", float(m.group(1)), float(m.group(2)), int(m.group(3)))]
    m = RE_BANK_STORED.search(s)
    if m:
        return [("bank_stored", int(m.group(1)), int(m.group(2)))]
    m = RE_CONFIRM.search(s)
    if m:                                                   # button-confirmed learning (sv_app.c SV_CONFIRM_ENABLE)
        d = kv(m.group(2))
        num = lambda k, f=float, dflt=0: f(d[k]) if k in d else dflt                     # noqa: E731
        kind = m.group(1)
        if kind == "offer":
            return [("confirm_offer", num("id", int), num("score"), num("anchor"), num("window", int, 10))]
        if kind == "stored":
            return [("confirm_stored", num("id", int), num("n", int), num("confirmed", int))]
        if kind == "skip":
            return [("confirm_skip", num("id", int), d.get("reason", ""), num("anchor"), num("snr"))]
        if kind == "denied":
            return [("confirm_denied", num("id", int), d.get("reason", ""))]
        return [("confirm_expired", num("id", int), d.get("reason", ""))]
    if "Not enough audio history" in s:
        return [("no_history",)]
    if "Ignored (too soon" in s:
        return [("too_soon",)]
    if "Voiceprint stored in RRAM" in s:
        return [("stored", True)]
    if "Could not write the voiceprint" in s:
        return [("stored", False)]
    if "voiceprint cleared" in s:
        return [("cleared",)]
    if "Enrolled voiceprint loaded" in s:
        return [("loaded",)]
    if "No enrolled user" in s:
        return [("no_enrolled",)]
    m = RE_BUTTON.search(s)
    if m:
        return [("button", int(m.group(1)))]
    return []


class DumpCollector:
    """Rebuilds the audio windows the board sends as SVDUMP/SVD lines and writes them as .wav files."""
    CHUNK = 96

    def __init__(self):
        self.cur = {}            # id -> dict(samples, rate, window, chunks)

    def begin(self, i, samples, rate, window):
        self.cur[i] = {"samples": samples, "rate": rate, "window": window, "chunks": {}}

    def data(self, i, seq, b64):
        d = self.cur.get(i)
        if d is not None:
            try:
                d["chunks"][seq] = base64.b64decode(b64, validate=True)
            except (ValueError, base64.binascii.Error):
                pass

    def progress(self, i):
        d = self.cur.get(i)
        if not d:
            return None
        need = -(-d["samples"] * 2 // self.CHUNK)
        return 100.0 * len(d["chunks"]) / max(1, need)

    def end(self, i, crc):
        """-> (pcm bytes, rate, window) if complete and the CRC matches, else None."""
        d = self.cur.pop(i, None)
        if d is None:
            return None
        need = -(-d["samples"] * 2 // self.CHUNK)
        if any(k not in d["chunks"] for k in range(need)):
            return None
        pcm = b"".join(d["chunks"][k] for k in range(need))
        if len(pcm) != d["samples"] * 2 or (zlib.crc32(pcm) & 0xFFFFFFFF) != crc:
            return None
        return pcm, d["rate"], d["window"]

    @staticmethod
    def write_wav(path, pcm, rate):
        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(pcm)


# ---------------------------------------------------------------------------------------------
# UI state (no GUI code here, so it can be tested headless)
# ---------------------------------------------------------------------------------------------
class DemoState:
    HOLD_RESULT = 4.0       # seconds the ACCEPTED / REJECTED card stays big
    DETECT_TIMEOUT = 3.0
    COMPLETE_HOLD = 2.5     # the firmware switches to NORMAL right after "Enrollment complete":
                            # keep the "complete" screen visible for a moment before switching

    def __init__(self):
        self.mode = None            # None / "REGISTER" / "NORMAL"
        self.total = 5
        self.samples = []           # dicts: cons (float|None), stored (float|None)
        self.pend_cons = None
        self.pend_stored = None
        self.min_cos = 0.5
        self.reject = None          # (cos, min, t)
        self.complete_t = None
        self.stored = None          # True / False / None
        self.nstate = "idle"        # idle / detected / accepted / rejected
        self.n_t = 0.0
        self.score = None
        self.thr = None
        self.history = collections.deque(maxlen=10)
        self.notice = None          # (key, t)
        self.level = None           # (speech dBFS, background dBFS, t) of the last detection
        self.min_level = None       # CONFIG_SV_ENROLL_MIN_LEVEL_DB reported by the board (None = unknown)
        self.heard_t = 0.0
        self.defer_normal = False
        self.adapt_n = 0            # how many times the voiceprint has been updated by use (implicit enrollment)
        self.adapt_t = 0.0
        self.offer = None           # rejected attempt waiting for Button 1: dict(id, score, t0, deadline)

    def _pad_samples(self, n):
        """samples that happened before we connected: shown as done, without details"""
        while len(self.samples) < n:
            self.samples.append({"cons": None, "stored": None, "unknown": True})

    def _apply_state(self, mode, n, total):
        if self.defer_normal:                       # keep the "complete" screen visible for a moment
            return
        if mode == "REGISTER":
            if self.mode != "REGISTER":
                self.mode = "REGISTER"
                self.samples = []
                self.nstate = "idle"
                self.complete_t = None
            self.total = total
            self._pad_samples(n)
            del self.samples[n:]
        elif self.mode != "NORMAL":
            self._enter_normal()

    def _enter_normal(self):
        self.mode = "NORMAL"
        self.nstate = "idle"
        self.reject = None
        self.defer_normal = False

    def apply(self, ev, now):
        k = ev[0]
        if self.defer_normal and k in ("detected", "result", "mode_register", "cleared"):
            self._enter_normal()
        if self.mode is None:                       # connected in the middle of a session: infer the mode
            if k in ("saved", "rejected", "quiet", "consistency", "stored_sim"):
                self.mode = "REGISTER"
                if k == "saved":
                    self._pad_samples(ev[1] - 1)
            elif k == "result":
                self.mode = "NORMAL"
        if k == "state":
            self._apply_state(ev[1], ev[2], ev[3])
            if ev[5] is not None and not self.defer_normal:
                self.adapt_n = ev[5]
        elif k == "adapt":
            self.adapt_n = ev[1]
            self.adapt_t = now
        elif k == "mode_register":
            self.adapt_n = 0
            self.mode = "REGISTER"
            self.total = ev[1]
            self.samples = []
            self.pend_cons = self.pend_stored = None
            self.reject = None
            self.complete_t = None
            self.stored = None
            self.nstate = "idle"
        elif k == "mode_normal":
            if self.complete_t is not None and self.mode == "REGISTER" and now - self.complete_t < self.COMPLETE_HOLD:
                self.defer_normal = True
            else:
                self._enter_normal()
        elif k == "consistency":
            self.pend_cons = ev[1]
        elif k == "stored_sim":
            self.pend_stored = ev[1]
        elif k == "saved":
            self.total = ev[2]
            self.samples.append({"cons": self.pend_cons if len(self.samples) > 0 else None,
                                 "stored": self.pend_stored})
            self.pend_cons = self.pend_stored = None
            self.reject = None
        elif k == "rejected":
            self.reject = (ev[1], ev[2], now)
            self.min_cos = ev[2]
            self.pend_cons = self.pend_stored = None
        elif k == "quiet":
            self.reject = (ev[1], ev[2], now, "quiet")
            self.min_level = ev[2]
            self.pend_cons = self.pend_stored = None
        elif k == "level":
            self.level = (ev[1], ev[2], now, ev[3] if len(ev) > 3 else None)
        elif k == "config":
            if len(ev) > 3 and ev[3] is not None:
                self.min_level = ev[3] if ev[3] > -100 else None
        elif k == "complete":
            self.complete_t = now
        elif k == "stored":
            self.stored = ev[1]
        elif k == "detected":
            if self.mode == "NORMAL":
                self.nstate = "detected"
                self.n_t = now
            else:
                self.heard_t = now
        elif k == "result":
            self.score, self.thr = ev[1], ev[2]
            self.nstate = "accepted" if ev[3] else "rejected"
            self.noisy = len(ev) > 4 and bool(ev[4])
            self.n_t = now
            self.history.append((ev[1], ev[3], now))
        elif k == "cleared":
            self.adapt_n = 0
            self.notice = ("cleared", now)
        elif k == "loaded":
            self.notice = ("loaded", now)
        elif k == "no_enrolled":
            self.notice = ("no_enrolled", now)
        elif k == "no_history":
            self.notice = ("no_history", now)
        elif k == "too_soon":
            self.notice = ("too_soon", now)
        elif k == "confirm_offer":
            self.offer = {"id": ev[1], "score": ev[2], "t0": now, "deadline": now + ev[4]}
            self.nstate, self.n_t = "rejected", now        # keep the REJECTED card up while the offer is open
        elif k in ("confirm_stored", "confirm_denied", "confirm_expired"):
            self.offer = None
        if k in ("cleared", "mode_register"):
            self.offer = None

    def tick(self, now):
        if self.defer_normal and self.complete_t is not None and now - self.complete_t >= self.COMPLETE_HOLD:
            self._enter_normal()
        if self.nstate == "detected" and now - self.n_t > self.DETECT_TIMEOUT:
            self.nstate = "idle"
        if self.offer and now > self.offer["deadline"] + 1.0:   # the firmware's "expired" line was missed
            self.offer = None
        if self.nstate in ("accepted", "rejected") and now - self.n_t > self.HOLD_RESULT and not self.offer:
            self.nstate = "idle"


# ---------------------------------------------------------------------------------------------
# Simulator: produces firmware-like log lines (for demos without hardware and for testing)
# ---------------------------------------------------------------------------------------------
class Simulator(threading.Thread):
    def __init__(self, out_q, stop_evt, speed=1.0):
        super().__init__(daemon=True)
        self.q, self.stop, self.speed = out_q, stop_evt, speed
        self.rng = random.Random(7)
        self.t0 = time.time()
        self.speech = []            # (start, end) in simulated seconds

    def line(self, msg, lvl="inf"):
        t = (time.time() - self.t0) * self.speed + 10
        color = "\x1b[1;31m" if lvl == "err" else "\x1b[0m"
        ts = "[00:%02d:%02d.%03d,%03d]" % (int(t // 60) % 60, int(t) % 60, int(t * 1000) % 1000, self.rng.randint(0, 999))
        self.q.put(("line", "%s %s<%s> sv: %s\x1b[0m" % (ts, color, lvl, msg)))

    def script(self):
        """list of (sim_time, message)"""
        ev, speech = [], []
        t = 1.0
        ev.append((t, "No enrolled user, entering register mode"))
        ev.append((t, "REGISTER mode: say the wake word 5 times, about 2 s apart (0/5)"))
        t += 3.0
        cons = [None, 0.95, 0.96, 0.97, 0.97]
        n = 0
        attempts = 0
        while n < 5:
            speech.append((t, t + 0.9))
            ev.append((t + 1.5, "Wake word detected"))
            ev.append((t + 1.55, "SVLEVEL,%.1f,%.1f (speech dBFS, background dBFS)"
                       % (-27.0 - 3 * self.rng.random(), -56.0 - 2 * self.rng.random())))
            attempts += 1
            if n == 2 and attempts == 3:
                ev.append((t + 1.6, "Sample rejected: too different from the previous samples (cosine 0.31 < 0.50), please try again"))
            else:
                if cons[n] is not None:
                    ev.append((t + 1.6, "Consistency with previous samples: %.2f" % cons[n]))
                n += 1
                ev.append((t + 1.6, "Enrollment sample saved (%d/5)" % n))
            t += 4.2
        ev.append((t - 2.5, "Voiceprint stored in RRAM"))
        ev.append((t - 2.5, "Enrollment complete (5/5)"))
        ev.append((t - 2.5, "NORMAL mode: waiting for the wake word"))
        t += 1.5
        n_adapt = 0
        for who in ("owner", "other", "owner", "other", "owner"):
            speech.append((t, t + 0.9))
            ev.append((t + 1.5, "Wake word detected"))
            ev.append((t + 1.55, "SVLEVEL,%.1f,%.1f (speech dBFS, background dBFS)"
                       % (-26.0 - 6 * self.rng.random(), -56.0 - 2 * self.rng.random())))
            if who == "owner":
                sc = self.rng.uniform(0.92, 0.98)
                ev.append((t + 1.6, "Speaker check: score %.3f, threshold 0.600 -> ACCEPTED (enrolled user)" % sc))
                n_adapt += 1
                ev.append((t + 1.65, "SVADAPT,%d,%.3f,%.2f,0.998" % (n_adapt, sc, min(0.5, 0.05 * n_adapt))))
            else:
                sc = self.rng.uniform(0.18, 0.45)
                ev.append((t + 1.6, "Speaker check: score %.3f, threshold 0.600 -> REJECTED (not the enrolled user)" % sc))
            t += 5.5
        ev.append((t, "Button 2: enrolled voiceprint cleared"))
        ev.append((t, "No enrolled user, entering register mode"))
        ev.append((t, "REGISTER mode: say the wake word 5 times, about 2 s apart (0/5)"))
        ev.append((t + 30.0, "SIM-END"))
        self.speech = speech
        return sorted(ev, key=lambda e: e[0])

    def amp(self, t):
        a = 40.0
        for s, e in self.speech:
            if s <= t <= e:
                x = (t - s) / (e - s)
                a = max(a, 4500 * math.sin(math.pi * x) ** 0.7 * (0.55 + 0.45 * abs(math.sin(t * 17))))
        return a * (0.9 + 0.2 * self.rng.random())

    def track(self, msg):
        m = re.search(r"Enrollment sample saved \((\d+)/", msg)
        if "REGISTER mode" in msg:
            self.mode, self.n = "REGISTER", 0
        elif m:
            self.n = int(m.group(1))
        elif "NORMAL mode" in msg:
            self.mode, self.have = "NORMAL", 1
        elif "voiceprint cleared" in msg:
            self.have, self.nimp = 0, 0
        elif msg.startswith("SVADAPT,"):
            self.nimp = int(msg.split(",")[1])

    def run(self):
        events = self.script()
        i, next_audio, next_state = 0, 0.0, 0.0
        self.mode, self.n, self.have, self.nimp = "REGISTER", 0, 0, 0
        while not self.stop.is_set():
            t = (time.time() - self.t0) * self.speed
            while i < len(events) and events[i][0] <= t:
                if events[i][1] != "SIM-END":
                    self.line(events[i][1])
                    self.track(events[i][1])
                i += 1
            if t >= next_state and i > 0:
                self.line("SVSTATE,%s,%d,5,%d,%d" % (self.mode, self.n, self.have, self.nimp))
                next_state = t + 1.0
            if i >= len(events):
                self.t0 = time.time()             # restart the show
                events, i, next_audio, next_state = self.script(), 0, 0.0, 0.0
                continue
            if t >= next_audio:
                a = self.amp(t)
                self.line("SVAUDIO,%d,%d,%d" % (-a * self.rng.uniform(0.6, 1), a * self.rng.uniform(0.6, 1), a * 0.35))
                next_audio = t + 0.05
            time.sleep(0.005)


# ---------------------------------------------------------------------------------------------
# Serial port: auto detection + reader thread
# ---------------------------------------------------------------------------------------------
# Lines that only this firmware prints: used to recognise the right COM port.
RE_DEVICE = re.compile(r"SVAUDIO,|<(?:inf|wrn|err|dbg)> (?:sv|sv_store|ww|main)\b|Speaker (?:verification|check)"
                       r"|REGISTER mode|NORMAL mode")


def looks_like_device(text):
    return bool(RE_DEVICE.search(text))


def open_serial(port, baud):
    """Open a port without toggling DTR/RTS (so boards that reset on DTR are left alone)."""
    ser = serial.Serial()
    ser.port, ser.baudrate, ser.timeout = port, baud, 0.05
    try:
        ser.dtr = False
        ser.rts = False
    except Exception:                                       # noqa: BLE001
        pass
    try:
        ser.open()
    except serial.SerialException:
        ser = serial.Serial(port, baud, timeout=0.05)      # fall back to the plain open (raises again if busy)
    return ser


def list_candidates(last=None):
    """COM ports worth probing, most likely first (J-Link / nRF / Nordic first, Bluetooth links skipped)."""
    if serial is None:
        return []
    items = []
    for p in serial.tools.list_ports.comports():
        desc = ("%s %s %s" % (p.description or "", p.manufacturer or "", p.product or "")).lower()
        if "bluetooth" in desc:
            continue
        likely = (p.vid in (0x1366, 0x1915)) or any(k in desc for k in ("jlink", "j-link", "segger", "nrf", "nordic"))
        rank = 0 if p.device == last else (1 if likely else 2)
        items.append((rank, len(p.device), p.device))
    items.sort()
    return [d for _, _, d in items]


class AutoConnector(threading.Thread):
    """Finds the board by itself and then streams its log lines into the queue.

    Auto mode:   probes every candidate COM port (115200 baud first, then a few other speeds) for about
                 probe_s seconds each; the port that prints this firmware's log lines is kept open.
    Fixed mode:  fixed_port given -> just open that port, no probing.
    If the board is unplugged / the port disappears, it goes back to scanning by itself.
    Messages put into the queue:  ("scan", (port, baud)), ("scan_none", None), ("busy", port),
                                  ("connected", (port, baud)), ("disconnected", (port, error)), ("line", text)
    """
    BAUDS = (115200, 1000000, 921600, 460800, 230400)

    def __init__(self, out_q, stop_evt, fixed_port=None, bauds=None, probe_s=1.2, candidates_fn=None):
        super().__init__(daemon=True)
        self.q, self.stop = out_q, stop_evt
        self.fixed = fixed_port
        self.bauds = tuple(bauds) if bauds else self.BAUDS
        self.probe_s = probe_s
        self.candidates_fn = candidates_fn or list_candidates
        self.last = None

    def emit(self, kind, payload=None):
        self.q.put((kind, payload))

    def run(self):
        while not self.stop.is_set():
            hit = self.find_device()
            if hit is None:
                if not self.stop.is_set():
                    self.emit("scan_none")
                    self.stop.wait(1.5)
                continue
            port, baud, ser, buf, lines = hit
            self.last = port
            self.emit("connected", (port, baud))
            for ln in lines:
                self.emit("line", ln)
            err = self.pump(ser, buf)
            self.emit("disconnected", (port, err))
            self.stop.wait(1.0)

    def find_device(self):
        ports = [self.fixed] if self.fixed else self.candidates_fn(self.last)
        for baud in (self.bauds[:1] if self.fixed else self.bauds):
            for port in ports:
                if self.stop.is_set():
                    return None
                self.emit("scan", (port, baud))
                try:
                    ser = open_serial(port, baud)
                except Exception:                           # noqa: BLE001
                    self.emit("busy", port)
                    continue
                if self.fixed:
                    return port, baud, ser, b"", []
                res = self.probe(ser)
                if res is not None:
                    return port, baud, ser, res[0], res[1]
                try:
                    ser.close()
                except Exception:                           # noqa: BLE001
                    pass
        return None

    def probe(self, ser):
        buf, lines = b"", []
        t_end = time.time() + self.probe_s
        while time.time() < t_end and not self.stop.is_set():
            try:
                data = ser.read(4096)
            except Exception:                               # noqa: BLE001
                return None
            if not data:
                continue
            buf += data
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                ln = raw.decode("utf-8", "replace").rstrip("\r")
                lines.append(ln)
                if looks_like_device(clean_line(ln)):
                    return buf, lines
        return None

    def pump(self, ser, buf):
        err = None
        try:
            while not self.stop.is_set():
                data = ser.read(4096)
                if not data:
                    continue
                buf += data
                while b"\n" in buf:
                    raw, buf = buf.split(b"\n", 1)
                    self.emit("line", raw.decode("utf-8", "replace").rstrip("\r"))
        except Exception as e:                              # noqa: BLE001
            err = str(e)
        finally:
            try:
                ser.close()
            except Exception:                               # noqa: BLE001
                pass
        return err


# ---------------------------------------------------------------------------------------------
# Waveform envelope
# ---------------------------------------------------------------------------------------------
class Envelope:
    def __init__(self, n=420):
        self.cols = collections.deque([(0.0, 0.0)] * n, maxlen=n)
        self.tmin = self.tmax = 0.0
        self.cmin = self.cmax = 0.0
        self.rms = 0.0
        self.last = 0.0
        self.ref = 1500.0
        self.phase = 0.0

    def on_audio(self, mn, mx, rms, now):
        self.tmin, self.tmax, self.rms, self.last = float(mn), float(mx), float(rms), now

    def step(self, now):
        if now - self.last > 0.4:            # no data: let the level fall back to zero
            self.tmin = self.tmax = self.rms = 0.0
        self.cmin += (self.tmin - self.cmin) * 0.45
        self.cmax += (self.tmax - self.cmax) * 0.45
        self.phase += 1.0
        # cosmetic: a little shimmer so the envelope looks like a waveform; the amplitude is real
        shimmer = 0.9 + 0.1 * math.sin(self.phase * 1.7) * math.sin(self.phase * 0.31)
        self.cols.append((self.cmin * shimmer, self.cmax * shimmer))
        peak = max(abs(self.cmin), abs(self.cmax))
        self.ref = max(1200.0, self.ref * 0.997, peak * 1.1)     # slow auto-gain


# ---------------------------------------------------------------------------------------------
# The application window
# ---------------------------------------------------------------------------------------------
BG, PANEL, FG, DIM = "#0b1220", "#111a2e", "#e5e7eb", "#8b9bb5"
AMBER, BLUE, GREEN, RED, TEAL, GRAY = "#f59e0b", "#38bdf8", "#22c55e", "#ef4444", "#2dd4bf", "#475569"


def lerp_color(c1, c2, t):
    t = max(0.0, min(1.0, t))
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def ease_out(t):
    t = max(0.0, min(1.0, t))
    return 1 - (1 - t) ** 3


class App:
    FPS_MS = 33

    def __init__(self, root, args):
        import tkinter as tk
        import tkinter.font as tkfont
        from tkinter import ttk
        self.tk, self.ttk, self.tkfont = tk, ttk, tkfont
        self.root = root
        self.lang = "en"
        self.ww = args.wakeword
        self.q = queue.Queue()
        self.stop_evt = threading.Event()
        self.conn = None                     # AutoConnector thread (scanning or connected)
        self.connected_baud = 0
        self.scan_port, self.scan_none, self.busy_seen = None, False, set()
        self.bauds = AutoConnector.BAUDS
        self.sim = None
        self.sim_stop = threading.Event()
        self.state = DemoState()
        self.env = Envelope()
        self.logfile = None
        self.line_count = 0
        self.connected_port = None
        self.ports = {}

        fams = set(tkfont.families())
        self.family = next((f for f in ("Segoe UI", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans")
                            if f in fams), "TkDefaultFont")
        root.configure(bg=BG)
        root.geometry("1120x800")
        root.minsize(940, 700)
        self.build_topbar()
        self.body = tk.Frame(root, bg=BG)
        self.body.pack(fill="both", expand=True)
        self.left = tk.Frame(self.body, bg=BG)
        self.left.pack(side="left", fill="both", expand=True)
        self.stage = tk.Canvas(self.left, bg=BG, height=450, highlightthickness=0)
        self.stage.pack(fill="both", expand=True, padx=14, pady=(8, 0))
        self.wave = tk.Canvas(self.left, bg=PANEL, height=150, highlightthickness=0)
        self.wave.pack(fill="x", padx=14, pady=(8, 12))
        self.build_logpanel()
        root.bind("<F11>", lambda e: root.attributes("-fullscreen", not root.attributes("-fullscreen")))
        root.bind("<Escape>", lambda e: root.attributes("-fullscreen", False))
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.apply_lang()
        self.refresh_ports()
        self.root.after(self.FPS_MS, self.frame)
        self.root.after(15, self.poll)

    # ------------------------------------------------------------------ helpers
    def t(self, key, **kw):
        s = TXT[self.lang].get(key, key)
        kw.setdefault("ww", self.ww)
        kw.setdefault("n", self.state.total)
        try:
            return s.format(**kw)
        except (KeyError, IndexError, ValueError):
            return s

    def font(self, size, bold=False):
        return (self.family, size, "bold" if bold else "normal")

    # ------------------------------------------------------------------ top bar
    def build_topbar(self):
        tk, ttk = self.tk, self.ttk
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:                                   # noqa: BLE001
            pass
        style.configure("TCombobox", fieldbackground=PANEL, background=PANEL, foreground=FG,
                        arrowcolor=FG, bordercolor=GRAY, lightcolor=PANEL, darkcolor=PANEL,
                        selectbackground=PANEL, selectforeground=FG)
        style.map("TCombobox", fieldbackground=[("readonly", PANEL)], foreground=[("readonly", FG)],
                  selectbackground=[("readonly", PANEL)], selectforeground=[("readonly", FG)])
        self.root.option_add("*TCombobox*Listbox.background", PANEL)
        self.root.option_add("*TCombobox*Listbox.foreground", FG)
        bar = tk.Frame(self.root, bg=BG)
        bar.pack(fill="x", padx=14, pady=(12, 0))
        self.bar = bar

        def lab(text=""):
            return tk.Label(bar, text=text, bg=BG, fg=DIM, font=self.font(10))

        self.l_port = lab()
        self.l_port.grid(row=0, column=0, sticky="w")
        self.port_var = tk.StringVar()
        self.port_cb = ttk.Combobox(bar, textvariable=self.port_var, width=36, state="readonly", font=self.font(10))
        self.port_cb.grid(row=0, column=1, padx=(6, 6))
        self.btn_refresh = self.mkbtn(bar, "", self.refresh_ports)
        self.btn_refresh.grid(row=0, column=2, padx=3)
        self.btn_conn = self.mkbtn(bar, "", self.toggle_connect, accent=True)
        self.btn_conn.grid(row=0, column=3, padx=6)
        self.btn_demo = self.mkbtn(bar, "", self.toggle_sim)
        self.btn_demo.grid(row=0, column=4, padx=3)
        self.status = tk.Label(bar, text="", bg=BG, fg=RED, font=self.font(10, True))
        self.status.grid(row=0, column=5, padx=14, sticky="w")
        bar.grid_columnconfigure(6, weight=1)
        # second row (right aligned): options
        bar2 = tk.Frame(self.root, bg=BG)
        bar2.pack(fill="x", padx=14, pady=(4, 0))
        self.bar2 = bar2
        self.show_var = tk.BooleanVar(value=False)
        self.cb_show = tk.Checkbutton(bar2, variable=self.show_var, command=self.toggle_log, bg=BG, fg=DIM,
                                      selectcolor=PANEL, activebackground=BG, activeforeground=FG, font=self.font(10))
        self.cb_show.pack(side="right", padx=(8, 0))
        self.btn_open = self.mkbtn(bar2, "", self.open_logdir)
        self.btn_open.pack(side="right", padx=3)
        self.save_var = tk.BooleanVar(value=True)
        self.cb_save = tk.Checkbutton(bar2, variable=self.save_var, bg=BG, fg=DIM, selectcolor=PANEL,
                                      activebackground=BG, activeforeground=FG, font=self.font(10))
        self.cb_save.pack(side="right", padx=(8, 0))
        self.build_labelbar()

    # ------------------------------------------------------------------ test labels (who / where)
    ENV_CODES = ("quiet", "normal", "noisy")

    def build_labelbar(self):
        """Third row: who is enrolled, who is speaking now, where. Written to the log and to *_results.csv."""
        tk, ttk = self.tk, self.ttk
        bar3 = tk.Frame(self.root, bg=BG)
        bar3.pack(fill="x", padx=14, pady=(6, 0))
        self.labels = self.load_labels()
        self.enrolled_var = tk.StringVar(value="")
        self.speaker_var = tk.StringVar(value="")
        self.place_var = tk.StringVar(value=self.labels["places"][0] if self.labels["places"] else "")
        self.env_var = tk.StringVar()

        def lab(row_text_key):
            w = tk.Label(bar3, text="", bg=BG, fg=DIM, font=self.font(10))
            w.key = row_text_key
            return w
        self.l_enr, self.l_spk, self.l_place, self.l_env = (lab(k) for k in ("enrolled_lbl", "speaker_lbl",
                                                                             "location_lbl", "env_lbl"))
        self.cb_enr = ttk.Combobox(bar3, textvariable=self.enrolled_var, width=10, font=self.font(10))
        self.cb_spk = ttk.Combobox(bar3, textvariable=self.speaker_var, width=10, font=self.font(10))
        self.cb_place = ttk.Combobox(bar3, textvariable=self.place_var, width=12, font=self.font(10))
        self.cb_env = ttk.Combobox(bar3, textvariable=self.env_var, width=6, state="readonly", font=self.font(10))
        for w in (self.l_enr, self.cb_enr, self.l_spk, self.cb_spk, self.l_place, self.cb_place, self.l_env, self.cb_env):
            w.pack(side="left", padx=(0, 6))
        for cb in (self.cb_enr, self.cb_spk, self.cb_place, self.cb_env):
            cb.bind("<<ComboboxSelected>>", self.on_label_change)
            cb.bind("<Return>", self.on_label_change)
            cb.bind("<FocusOut>", self.on_label_change)
        self.btn_reset = self.mkbtn(bar3, "", self.reset_stats)
        self.btn_reset.pack(side="right")
        self.confirm_var = tk.BooleanVar(value=True)
        self.cb_confirm = tk.Checkbutton(bar3, text="", variable=self.confirm_var, bg=BG, fg=DIM, selectcolor=PANEL,
                                         activebackground=BG, activeforeground=FG, font=self.font(10), bd=0,
                                         highlightthickness=0, command=self.on_confirm_toggle)
        self.cb_confirm.pack(side="right", padx=(0, 10))
        self.pending = None
        self.confirm_bar = None
        self.stats_lbl = tk.Label(bar3, text="", bg=BG, fg=FG, font=self.font(10, True))
        self.stats_lbl.pack(side="right", padx=10)
        self.stats = {"gen": [0, 0], "imp": [0, 0]}
        self.results = None
        self.last_labels = None
        self.refresh_label_lists()
        self.build_fw_settings()

    def build_fw_settings(self):
        """CONFIG_SV_ACCEPT_THRESHOLD / SV_SPEECH_ONLY of the firmware on the board: recorded with every result.
        The board cannot be changed from here (they are compile-time settings); the threshold is also taken
        from the device's own log lines, and both from an optional SVCONFIG line."""
        tk, ttk = self.tk, self.ttk
        b = self.bar2
        self.fw_thr_var = tk.StringVar(value=str(self.labels.get("fw_threshold", "650")))
        self.fw_so_var = tk.StringVar(value=str(self.labels.get("speech_only", "0")))
        self.l_fw = tk.Label(b, text="", bg=BG, fg=DIM, font=self.font(10, True))
        self.l_fw.pack(side="left", padx=(0, 8))
        tk.Label(b, text="CONFIG_SV_ACCEPT_THRESHOLD", bg=BG, fg=DIM, font=self.font(10)).pack(side="left")
        self.e_thr = tk.Entry(b, textvariable=self.fw_thr_var, width=6, bg=PANEL, fg=FG, insertbackground=FG,
                              relief="flat", font=self.font(10))
        self.e_thr.pack(side="left", padx=(4, 12))
        tk.Label(b, text="SV_SPEECH_ONLY", bg=BG, fg=DIM, font=self.font(10)).pack(side="left")
        self.cb_so = ttk.Combobox(b, textvariable=self.fw_so_var, values=("0", "1"), width=3, state="readonly",
                                  font=self.font(10))
        self.cb_so.pack(side="left", padx=(4, 0))
        self.e_thr.bind("<Return>", self.on_config_change)
        self.e_thr.bind("<FocusOut>", self.on_config_change)
        self.cb_so.bind("<<ComboboxSelected>>", self.on_config_change)
        self.fw_cfg = None
        self.on_config_change()

    def current_config(self):
        return self.fw_cfg or (650, 0)

    def on_config_change(self, *_, quiet=False):
        try:
            thr = int(str(self.fw_thr_var.get()).strip())
            if not 0 <= thr <= 1000:
                raise ValueError
        except ValueError:
            if not quiet:
                self.notify(self.t("fw_bad"), RED)
            thr = self.current_config()[0]
            self.fw_thr_var.set(str(thr))
        so = 1 if str(self.fw_so_var.get()).strip() == "1" else 0
        if (thr, so) == self.fw_cfg:
            return
        self.fw_cfg = (thr, so)
        self.labels["fw_threshold"], self.labels["speech_only"] = str(thr), str(so)
        self.save_labels()
        if getattr(self, "logfile", None):
            self.logfile.write("%s\t#CONFIG CONFIG_SV_ACCEPT_THRESHOLD=%d SV_SPEECH_ONLY=%d\n"
                               % (datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3], thr, so))

    def set_config_from_device(self, thr=None, so=None):
        cur_thr, cur_so = self.current_config()
        if thr is not None and thr != cur_thr:
            self.fw_thr_var.set(str(thr))
            self.notify(self.t("fw_auto", k="CONFIG_SV_ACCEPT_THRESHOLD", v=thr), GREEN)
        if so is not None and so != cur_so:
            self.fw_so_var.set(str(so))
            self.notify(self.t("fw_auto", k="SV_SPEECH_ONLY", v=so), GREEN)
        self.on_config_change(quiet=True)

    def labels_path(self):
        return os.path.join(self.logdir(), "labels.json")

    def load_labels(self):
        try:
            d = json.load(open(self.labels_path(), encoding="utf-8"))
            return {"names": list(d.get("names", [])), "places": list(d.get("places", []))}
        except (OSError, ValueError):
            return {"names": [], "places": []}

    def save_labels(self):
        try:
            json.dump(self.labels, open(self.labels_path(), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        except OSError:
            pass

    def refresh_label_lists(self):
        self.cb_enr.configure(values=self.labels["names"])
        self.cb_spk.configure(values=self.labels["names"])
        self.cb_place.configure(values=self.labels["places"])
        envs = self.t("envs").split(",")
        idx = self.cb_env.current() if self.env_var.get() else 1
        self.cb_env.configure(values=envs)
        self.cb_env.current(max(0, idx))

    def current_labels(self):
        i = self.cb_env.current()
        return {"enrolled": self.enrolled_var.get().strip(), "speaker": self.speaker_var.get().strip(),
                "location": self.place_var.get().strip(), "env": self.ENV_CODES[i] if 0 <= i < 3 else ""}

    def on_label_change(self, *_):
        cur = self.current_labels()
        if cur == self.last_labels:
            return
        self.last_labels = cur
        changed = False
        for key, val in (("names", cur["enrolled"]), ("names", cur["speaker"]), ("places", cur["location"])):
            if val and val not in self.labels[key]:
                self.labels[key].append(val)
                changed = True
        if changed:
            self.save_labels()
            self.refresh_label_lists()
        if self.logfile:
            self.logfile.write("%s\t#LABEL enrolled=%s speaker=%s location=%s env=%s\n"
                               % (datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3], cur["enrolled"],
                                  cur["speaker"], cur["location"], cur["env"]))

    def reset_stats(self):
        self.stats = {"gen": [0, 0], "imp": [0, 0]}
        self.update_stats_label()

    def update_stats_label(self):
        g, i = self.stats["gen"], self.stats["imp"]
        self.stats_lbl.configure(text=self.t("stats", ga=g[0], gt=g[1], ia=i[0], it=i[1]))

    RES_FIELDS = ("pc_time", "event", "score", "threshold", "accepted", "enrolled", "speaker", "same_person",
                  "location", "env", "fw_threshold", "speech_only", "speech_db", "background_db", "audio_id",
                  "label_confirmed", "too_noisy", "anchor_score", "bank_n")

    CONFIRM_S = 10.0

    def record(self, ev, now):
        """Label every enrollment / verification event with who is enrolled, who spoke and where."""
        k = ev[0]
        row = None
        if self.pending and k in ("result", "saved", "rejected", "quiet", "complete", "cleared", "mode_register"):
            self.finalize_pending()                     # a new event: the previous verification keeps its default
        if k == "bank":
            self.last_bank = (ev[1], ev[3], now)
        elif k == "bank_stored":
            self.notify(self.t("bank_stored").format(n=ev[2]), GREEN)
        elif k == "confirm_offer":
            row = {"event": "confirm_offer", "score": "%.3f" % ev[2], "anchor_score": "%.3f" % ev[3],
                   "audio_id": ev[1]}
        elif k == "confirm_stored":
            self.notify(self.t("confirm_stored", c=ev[3], b=ev[2]), GREEN)
            row = {"event": "confirm_stored", "audio_id": ev[1], "bank_n": ev[2]}
        elif k == "confirm_expired":
            if ev[2] == "timeout":
                self.notify(self.t("confirm_expired"), DIM)
            row = {"event": "confirm_expired", "audio_id": ev[1]}
        elif k == "confirm_denied":
            self.notify(self.t("confirm_denied_rate") if ev[2] == "rate" else self.t("confirm_denied", r=ev[2]), AMBER)
            row = {"event": "confirm_denied", "audio_id": ev[1]}
        elif k == "confirm_skip":
            self.notify(self.t("confirm_skip_anchor", a=ev[3]) if ev[2] == "anchor" else self.t("confirm_skip_snr", x=ev[4]),
                        DIM)
        elif k == "complete":
            spk = self.speaker_var.get().strip()
            if spk:                                     # whoever was speaking during registration is the enrolled user
                self.enrolled_var.set(spk)
            self.on_label_change()
            row = {"event": "enroll_complete"}
        elif k == "cleared":
            self.enrolled_var.set("")
            self.on_label_change()
            row = {"event": "cleared"}
        elif k == "saved":
            cons = self.state.samples[-1]["cons"] if self.state.samples else None
            row = {"event": "enroll_sample", "score": "" if cons is None else "%.3f" % cons}
        elif k == "rejected":
            row = {"event": "enroll_rejected", "score": "%.3f" % ev[1], "threshold": "%.3f" % ev[2]}
        elif k == "quiet":
            row = {"event": "enroll_too_quiet", "score": "%.1f" % ev[1], "threshold": "%d" % ev[2]}
        elif k == "config":
            self.set_config_from_device(thr=ev[1], so=ev[2])
        elif k == "result":
            self.set_config_from_device(thr=int(round(ev[2] * 1000)))
            noisy = len(ev) > 4 and bool(ev[4])
            row = self.build_row({"event": "verify", "score": "%.3f" % ev[1], "threshold": "%.3f" % ev[2],
                                  "accepted": int(ev[3]), "too_noisy": int(noisy)}, now)
            lb = getattr(self, "last_bank", None)
            if lb and now - lb[2] < 3.0:                # voiceprint bank firmware: score of the anchor alone
                row["anchor_score"], row["bank_n"] = "%.3f" % lb[0], lb[1]
            if self.confirm_var.get():
                self.pending = {"row": row, "deadline": now + self.CONFIRM_S}
                self.show_confirm()
            else:
                if not row["speaker"]:
                    self.notify(self.t("no_speaker"), AMBER)
                self.finish_verify(row, confirmed=0)
            return
        if row is not None:
            self.write_row(self.build_row(row, now))

    def build_row(self, row, now):
        """Add the labels, firmware settings and level of this moment to a results row."""
        lab = self.current_labels()
        row.update({f: lab[f] for f in ("enrolled", "speaker", "location", "env")})
        row["fw_threshold"], row["speech_only"] = self.current_config()
        lv = self.state.level
        if lv and now - lv[2] < 3.0 and row["event"] in ("verify", "enroll_sample", "enroll_rejected",
                                                          "enroll_too_quiet"):
            row["speech_db"], row["background_db"] = "%.1f" % lv[0], "%.1f" % lv[1]
            if len(lv) > 3 and lv[3] is not None:
                row["audio_id"] = lv[3]
        row["pc_time"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        return row

    def write_row(self, row):
        if self.results:
            self.results.write(",".join(str(row.get(f, "")).replace(",", " ") for f in self.RES_FIELDS) + "\n")

    def finish_verify(self, row, confirmed):
        """Owner / impostor statistics and the CSV line of one verification, with its final speaker label."""
        same = ""
        if row.get("enrolled") and row.get("speaker"):
            same = int(row["enrolled"] == row["speaker"])
            key = "gen" if same else "imp"
            self.stats[key][1] += 1
            self.stats[key][0] += int(row["accepted"])
            self.update_stats_label()
        row["same_person"] = same
        row["label_confirmed"] = confirmed
        self.write_row(row)

    # ------------------------------------------------------------------ "who said it?" after each result
    def show_confirm(self):
        tk = self.tk
        if self.confirm_bar is None:
            self.confirm_bar = tk.Frame(self.left, bg=PANEL)
        for w in self.confirm_bar.winfo_children():
            w.destroy()
        d = self.pending["row"].get("speaker", "")
        names = [d] if d else []
        names += [n for n in self.labels["names"] if n and n != d]
        tk.Label(self.confirm_bar, text=self.t("who_spoke"), bg=PANEL, fg=FG, font=self.font(12, True)).pack(
            side="left", padx=(14, 10), pady=8)
        for n in names[:8]:
            b = self.mkbtn(self.confirm_bar, n, lambda n=n: self.finalize_pending(n, 1), accent=(n == d))
            b.pack(side="left", padx=4, pady=8)
        self.mkbtn(self.confirm_bar, self.t("skip"), lambda: self.finalize_pending("", 0)).pack(side="left", padx=4)
        self.confirm_lbl = tk.Label(self.confirm_bar, text="", bg=PANEL, fg=DIM, font=self.font(10))
        self.confirm_lbl.pack(side="right", padx=14)
        self.wave.pack_forget()                           # the bar takes the waveform's place for a moment
        self.confirm_bar.pack(fill="x", padx=14, pady=(8, 12))
        self.update_confirm(time.time())

    def update_confirm(self, now):
        if not self.pending or self.confirm_bar is None:
            return
        left = max(0, int(math.ceil(self.pending["deadline"] - now)))
        d = self.pending["row"].get("speaker", "")
        txt = self.t("who_default", s=left, d=d) if d else self.t("who_none", s=left)
        if self.confirm_lbl.cget("text") != txt:
            self.confirm_lbl.configure(text=txt)
        if now >= self.pending["deadline"]:
            self.finalize_pending()

    def finalize_pending(self, speaker=None, confirmed=0):
        p, self.pending = self.pending, None
        if self.confirm_bar is not None and self.confirm_bar.winfo_ismapped():
            self.confirm_bar.pack_forget()
            self.wave.pack(fill="x", padx=14, pady=(8, 12))
        if not p:
            return
        row = p["row"]
        if speaker is not None:
            row["speaker"] = speaker
            if confirmed and speaker and speaker != self.speaker_var.get().strip():
                self.speaker_var.set(speaker)             # whoever was confirmed is probably still speaking
                self.on_label_change()
        if not row.get("speaker"):
            self.notify(self.t("no_speaker"), AMBER)
        self.finish_verify(row, confirmed)

    def on_confirm_toggle(self):
        if not self.confirm_var.get() and self.pending:
            self.finalize_pending()

    def mkbtn(self, parent, text, cmd, accent=False):
        tk = self.tk
        b = tk.Button(parent, text=text, command=cmd, relief="flat", bd=0, padx=12, pady=5, cursor="hand2",
                      bg=BLUE if accent else PANEL, fg="#04111f" if accent else FG,
                      activebackground="#7dd3fc" if accent else GRAY, activeforeground=FG, font=self.font(10, accent))
        return b

    def build_logpanel(self):
        tk = self.tk
        self.logframe = tk.Frame(self.body, bg=BG)
        self.logtext = tk.Text(self.logframe, width=44, height=10, bg="#070c16", fg="#a7b4c8", insertbackground=FG,
                               relief="flat", font=("Consolas", 9), wrap="word")
        sb = tk.Scrollbar(self.logframe, command=self.logtext.yview)
        self.logtext.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.logtext.pack(side="left", fill="both", expand=True)

    def toggle_log(self):
        if self.show_var.get():
            self.logframe.pack(side="right", fill="y", padx=(0, 14), pady=(8, 12))
        else:
            self.logframe.pack_forget()

    def apply_lang(self):
        self.root.title(self.t("title"))
        self.l_port.configure(text=self.t("port"))
        self.btn_refresh.configure(text=self.t("refresh"))
        self.btn_conn.configure(text=self.t("disconnect") if (self.conn or self.connected_port) else self.t("connect"))
        self.btn_demo.configure(text=self.t("demo_stop") if self.sim else self.t("demo"))
        self.cb_save.configure(text=self.t("savelog"))
        self.btn_open.configure(text=self.t("openlog"))
        self.cb_show.configure(text=self.t("showlog"))
        if hasattr(self, "l_enr"):
            for w in (self.l_enr, self.l_spk, self.l_place, self.l_env):
                w.configure(text=self.t(w.key))
            self.btn_reset.configure(text=self.t("reset_stats"))
            self.cb_confirm.configure(text=self.t("confirm_each"))
            if hasattr(self, "l_fw"):
                self.l_fw.configure(text=self.t("fw_lbl"))
            self.refresh_label_lists()
            self.update_stats_label()
        self.update_status()

    def update_status(self):
        if self.connected_port:
            self.status.configure(text="● %s  %s  (%d)" % (self.t("on"), self.connected_port, self.connected_baud),
                                  fg=GREEN)
        elif self.sim:
            self.status.configure(text="● Demo", fg=AMBER)
        elif self.conn:
            if self.scan_none:
                txt = self.t("no_device")
            elif self.scan_port:
                txt = self.t("scanning", p=self.scan_port)
            else:
                txt = self.t("scan_idle")
            self.status.configure(text="● " + txt, fg=AMBER)
        else:
            self.status.configure(text="● %s" % self.t("off"), fg=RED)

    # ------------------------------------------------------------------ ports / connect
    def auto_labels(self):
        return {TXT["en"]["auto"]}

    def refresh_ports(self):
        """Fill the port list. The first entry is automatic detection (the default)."""
        keep = self.port_var.get()
        self.ports = {}
        if serial is not None:
            for p in serial.tools.list_ports.comports():
                self.ports["%s  -  %s" % (p.device, p.description)] = p.device
        labels = [self.t("auto")] + sorted(self.ports)
        self.port_cb.configure(values=labels)
        if keep and keep in labels:
            self.port_var.set(keep)
        else:
            self.port_var.set(labels[0])

    def selected_port(self):
        """None = automatic detection."""
        label = self.port_var.get()
        if not label or label in self.auto_labels():
            return None
        return self.ports.get(label) or label.split()[0]

    def toggle_connect(self):
        if self.conn or self.connected_port:
            self.stop_connect()
        else:
            self.start_connect()

    def start_connect(self, port=None):
        if serial is None:
            self.notify(self.t("no_pyserial"), RED)
            return
        self.stop_sim()
        self.stop_connect()
        self.stop_evt = threading.Event()
        self.scan_port, self.scan_none, self.busy_seen = None, False, set()
        self.conn = AutoConnector(self.q, self.stop_evt, fixed_port=port or self.selected_port(), bauds=self.bauds)
        self.conn.start()
        self.apply_lang()

    def stop_connect(self):
        self.stop_evt.set()
        self.conn = None
        self.connected_port = None
        self.scan_port, self.scan_none = None, False
        self.close_logfile()
        self.apply_lang()

    disconnect = stop_connect

    def toggle_sim(self):
        if self.sim:
            self.stop_sim()
        else:
            self.stop_connect()
            self.state = DemoState()
            self.sim_stop = threading.Event()
            self.sim = Simulator(self.q, self.sim_stop, speed=1.0)
            self.sim.start()
        self.apply_lang()

    def stop_sim(self):
        if self.sim:
            self.sim_stop.set()
            self.sim = None
        self.apply_lang()

    def start_sim(self, speed=1.0):
        """used by tests: start the simulator at a given speed"""
        self.stop_sim()
        self.sim_stop = threading.Event()
        self.sim = Simulator(self.q, self.sim_stop, speed=speed)
        self.sim.start()
        self.apply_lang()

    # ------------------------------------------------------------------ log file
    def logdir(self):
        d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sv_logs")
        os.makedirs(d, exist_ok=True)
        return d

    def open_logfile(self, port):
        if not self.save_var.get():
            return
        base = "%s_%s" % (datetime.datetime.now().strftime("%Y%m%d_%H%M%S"), port.replace("/", "_"))
        self.log_base = base
        try:
            self.logfile = open(os.path.join(self.logdir(), base + ".log"), "w", encoding="utf-8", buffering=1)
            self.results = open(os.path.join(self.logdir(), base + "_results.csv"), "w", encoding="utf-8-sig",
                                buffering=1)
            self.results.write(",".join(self.RES_FIELDS) + "\n")
        except OSError:
            self.logfile = self.results = None
        self.last_labels = None
        self.on_label_change()                                  # write the current labels at the top of the log
        if hasattr(self, "fw_cfg"):
            self.fw_cfg = None
            self.on_config_change(quiet=True)

    def close_logfile(self):
        if getattr(self, "pending", None):
            self.finalize_pending()
        for f in (self.logfile, getattr(self, "results", None)):
            if f:
                try:
                    f.close()
                except OSError:
                    pass
        self.logfile = None
        self.results = None
        self.log_base = None

    def open_logdir(self):
        d = self.logdir()
        try:
            if sys.platform.startswith("win"):
                os.startfile(d)                              # noqa: S606
            elif sys.platform == "darwin":
                subprocess.Popen(["open", d])
            else:
                subprocess.Popen(["xdg-open", d])
        except Exception:                                   # noqa: BLE001
            pass

    # ------------------------------------------------------------------ incoming data
    def notify(self, text, color=AMBER):
        self.banner = (text, color, time.time())

    def poll(self):
        now = time.time()
        for _ in range(300):
            try:
                kind, payload = self.q.get_nowait()
            except queue.Empty:
                break
            if kind == "line":
                self.on_line(payload, now)
            elif kind == "scan":
                self.scan_port, self.scan_none = payload[0], False
                self.update_status()
            elif kind == "scan_none":
                self.scan_none, self.scan_port = True, None
                self.update_status()
            elif kind == "busy":
                if payload not in self.busy_seen:
                    self.busy_seen.add(payload)
                    self.notify(self.t("busy", p=payload), RED)
            elif kind == "connected":
                self.connected_port, self.connected_baud = payload
                self.scan_none = False
                self.state = DemoState()
                self.close_logfile()
                self.open_logfile(self.connected_port)
                self.notify(self.t("auto_found", p=self.connected_port), GREEN)
                self.apply_lang()
            elif kind == "disconnected":
                port, err = payload
                self.connected_port = None
                self.close_logfile()
                self.notify(self.t("lost", e=err or port), RED)
                self.apply_lang()
        if getattr(self, "pending", None):
            self.update_confirm(now)
        self.root.after(15, self.poll)

    def on_dump(self, ev, now):
        if not hasattr(self, "dumps"):
            self.dumps = DumpCollector()
            self.dump_status = None
        k = ev[0]
        if k == "dump_begin":
            self.dumps.begin(ev[1], ev[2], ev[3], ev[4])
            self.dump_status = ("prog", ev[1], 0.0, now)
        elif k == "dump_data":
            self.dumps.data(ev[1], ev[2], ev[3])
            p = self.dumps.progress(ev[1])
            if p is not None:
                self.dump_status = ("prog", ev[1], p, now)
        elif k == "dump_end":
            got = self.dumps.end(ev[1], ev[2])
            if got is None:
                self.dump_status = ("bad", ev[1], 0.0, now)
            elif not getattr(self, "log_base", None):
                self.dump_status = ("nolog", ev[1], 0.0, now)
            else:
                d = os.path.join(self.logdir(), self.log_base + "_audio")
                try:
                    os.makedirs(d, exist_ok=True)
                    self.dumps.write_wav(os.path.join(d, "%s_%05d.wav" % (self.log_base, ev[1])), got[0], got[1])
                    self.dump_status = ("ok", ev[1], 100.0, now)
                except OSError:
                    self.dump_status = ("bad", ev[1], 0.0, now)

    def on_line(self, raw, now):
        events = parse_line(raw)
        if events and events[0][0] in ("dump_begin", "dump_data", "dump_end"):
            self.on_dump(events[0], now)
            if events[0][0] == "dump_data":
                return                                      # hundreds of lines per dump: not shown, not logged
        for ev in events:
            if ev[0] in ("dump_begin", "dump_end"):
                continue
            if ev[0] == "audio":
                self.env.on_audio(ev[1], ev[2], ev[3], now)
            else:
                self.state.apply(ev, now)
                self.record(ev, now)
        if events and events[0][0] == "audio":
            return                                          # keep the log quiet: 20 lines per second
        text = clean_line(raw)
        if self.logfile:
            self.logfile.write("%s\t%s\n" % (datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3], text))
        self.logtext.insert("end", text + "\n")
        self.line_count += 1
        if self.line_count > 600:
            self.logtext.delete("1.0", "100.0")
            self.line_count -= 99
        self.logtext.see("end")

    # ------------------------------------------------------------------ drawing
    banner = None

    def frame(self):
        now = time.time()
        self.state.tick(now)
        self.env.step(now)
        try:
            self.draw_stage(now)
            self.draw_wave(now)
        except self.tk.TclError:
            return                                          # window is closing
        self.root.after(self.FPS_MS, self.frame)

    def rrect(self, c, x1, y1, x2, y2, r, **kw):
        pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
               x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
        return c.create_polygon(pts, smooth=True, **kw)

    def draw_stage(self, now):
        c, st = self.stage, self.state
        c.delete("all")
        W, H = max(c.winfo_width(), 600), max(c.winfo_height(), 380)
        cx = W / 2
        # ---- mode pill
        if st.mode == "REGISTER":
            col, txt = AMBER, self.t("mode_register")
        elif st.mode == "NORMAL":
            col, txt = BLUE, self.t("mode_normal")
        else:
            col, txt = GRAY, self.t("mode_wait")
        pulse = 0.5 + 0.5 * math.sin(now * 3)
        f = self.font(20, True)
        tw = self.tkfont.Font(font=f).measure(txt)
        half = max(150, tw / 2 + 52)
        self.rrect(c, cx - half, 12, cx + half, 66, 27, fill=lerp_color(BG, col, 0.18), outline=col, width=2)
        c.create_oval(cx - tw / 2 - 30, 33, cx - tw / 2 - 16, 47, fill=lerp_color(col, "#ffffff", 0.35 * pulse), outline="")
        c.create_text(cx, 39, text=txt, fill=col, font=f)
        if st.mode == "NORMAL" and W > 760 and (st.adapt_n > 0 or now - st.adapt_t < 4):
            fresh = now - st.adapt_t < 3.5
            c.create_text(W - 12, 26, anchor="e", font=self.font(10, fresh),
                          text=self.t("adapt_now") if fresh else self.t("adapt_info", n=st.adapt_n),
                          fill=GREEN if fresh else DIM)
        ds = getattr(self, "dump_status", None)          # audio transfer from the board (top left)
        if ds and (ds[0] == "prog" and now - ds[3] < 5 or now - ds[3] < 4):
            col_d = {"prog": BLUE, "ok": GREEN}.get(ds[0], RED)
            key = {"prog": "dump_prog", "ok": "dump_ok", "nolog": "dump_nolog"}.get(ds[0], "dump_bad")
            c.create_text(12, 26, anchor="w", text=self.t(key, i=ds[1], p=ds[2]), fill=col_d, font=self.font(10, True))
        if st.mode == "REGISTER":
            self.draw_register(c, st, W, H, now)
        elif st.mode == "NORMAL":
            self.draw_normal(c, st, W, H, now)
        else:
            c.create_text(cx, H / 2, text=self.t("mode_wait"), fill=DIM, font=self.font(18))
        # ---- notice / banner (bottom)
        if st.notice and now - st.notice[1] < 3.5:
            c.create_text(cx, H - 12, text=self.t(st.notice[0]), fill=AMBER, font=self.font(12, True))
        if self.banner and now - self.banner[2] < 6:
            by = H - 34 if (st.notice and now - st.notice[1] < 3.5) else H - 14   # keep clear of the result chips
            c.create_text(cx, by, text=self.banner[0], fill=self.banner[1], font=self.font(11, True))

    def consistency_info(self, v):
        if v >= 0.90:
            return GREEN, self.t("very_close")
        if v >= 0.75:
            return "#84cc16", self.t("close")
        if v >= self.state.min_cos:
            return AMBER, self.t("ok")
        return RED, self.t("far")

    def draw_register(self, c, st, W, H, now):
        cx = W / 2
        n = max(st.total, 1)
        k = len(st.samples)
        rej = st.reject and now - st.reject[2] < 6
        c.create_text(cx, 92, text=self.t("reg_hint"), fill=DIM, font=self.font(12))
        if rej:        # rejected sample: red banner just below the hint, with a short shake
            shake = 7 * math.sin(now * 40) * max(0.0, 1 - (now - st.reject[2]) / 0.6)
            msg = (self.t("sample_quiet", l=st.reject[0], m=st.reject[1]) if len(st.reject) > 3
                   else self.t("sample_rejected", c=st.reject[0], m=st.reject[1]))
            bw = min(W - 60, self.tkfont.Font(font=self.font(12, True)).measure(msg) + 50)
            self.rrect(c, cx - bw / 2 + shake, 108, cx + bw / 2 + shake, 142, 14, fill=lerp_color(BG, RED, 0.25), outline=RED)
            c.create_text(cx + shake, 125, text=msg, fill="#fecaca", font=self.font(12, True))
        gap = min(140, (W - 120) / n)
        x0 = cx - gap * (n - 1) / 2
        cy = 190
        for i in range(n):
            x = x0 + i * gap
            done = i < k
            current = (i == k) and st.complete_t is None
            r = 28
            if done:
                s = st.samples[i]
                colr = TEAL if s["cons"] is None else self.consistency_info(s["cons"])[0]
                c.create_oval(x - r, cy - r, x + r, cy + r, fill=colr, outline="")
                c.create_line(x - 10, cy + 1, x - 3, cy + 8, x + 11, cy - 8, fill="#04111f", width=5,
                              capstyle="round", joinstyle="round")
                if s.get("unknown"):
                    pass
                elif s["cons"] is None:
                    c.create_text(x, cy + 46, text=self.t("first_sample"), fill=DIM, font=self.font(10))
                else:
                    cc, label = self.consistency_info(s["cons"])
                    c.create_text(x, cy + 46, text="%.2f" % s["cons"], fill=cc, font=self.font(15, True))
                    c.create_text(x, cy + 67, text=label, fill=cc, font=self.font(10))
                if s["stored"] is not None:
                    cc2 = self.consistency_info(s["stored"])[0]
                    c.create_text(x, cy + 86, text="%s %.2f" % (self.t("vs_stored"), s["stored"]), fill=cc2,
                                  font=self.font(10))
            else:
                ring = AMBER if current else GRAY
                if current:
                    pr = r + 6 + 5 * math.sin(now * 5)
                    c.create_oval(x - pr, cy - pr, x + pr, cy + pr, outline=lerp_color(BG, AMBER, 0.6), width=2)
                c.create_oval(x - r, cy - r, x + r, cy + r, outline=ring, width=3)
                c.create_text(x, cy, text=str(i + 1), fill=ring, font=self.font(16, True))
        c.create_text(cx, cy + 112, text=self.t("legend"), fill=DIM, font=self.font(9))
        # progress bar + text
        bw = min(560, W - 160)
        by = cy + 138
        self.rrect(c, cx - bw / 2, by, cx + bw / 2, by + 12, 6, fill="#1e293b", outline="")
        if k:
            self.rrect(c, cx - bw / 2, by, cx - bw / 2 + max(12, bw * k / n), by + 12, 6, fill=AMBER, outline="")
        c.create_text(cx, by + 32, text=self.t("reg_progress", k=k), fill=FG, font=self.font(14, True))
        my = by + 64
        if st.complete_t is not None:
            p = ease_out((now - st.complete_t) / 0.5)
            c.create_text(cx, my, text="\u2714 " + self.t("complete"), fill=lerp_color(BG, GREEN, p), font=self.font(18, True))
            if st.stored is not None:
                c.create_text(cx, my + 28, text=self.t("stored") if st.stored else self.t("store_fail"),
                              fill=GREEN if st.stored else RED, font=self.font(11))
        elif not rej and now - st.heard_t < 1.0:
            c.create_text(cx, my, text=self.t("heard"), fill=AMBER, font=self.font(12))
        if st.complete_t is None:
            self.draw_level(c, st, cx, my + 30, now)

    def draw_normal(self, c, st, W, H, now):
        cx, cy = W / 2, 168
        state = st.nstate
        age = now - st.n_t
        if state in ("accepted", "rejected"):
            good = state == "accepted"
            noisy = not good and getattr(st, "noisy", False)
            col = GREEN if good else (AMBER if noisy else RED)
            p = ease_out(age / 0.45)
            R = 66 * (0.6 + 0.4 * p)
            glow = 0.5 + 0.5 * math.sin(now * 4)
            c.create_oval(cx - R - 14, cy - R - 14, cx + R + 14, cy + R + 14,
                          outline=lerp_color(BG, col, 0.25 + 0.2 * glow), width=3)
            c.create_oval(cx - R, cy - R, cx + R, cy + R, fill=lerp_color(BG, col, 0.22), outline=col, width=5)
            s = R * 0.42
            if good:
                pts = [(-s, 0.05 * s), (-0.35 * s, 0.7 * s), (s, -0.7 * s)]
            if good:
                t1 = max(0.0, min(1.0, p * 2))
                a, b, d = pts
                seg = [(cx + a[0], cy + a[1])]
                seg.append((cx + a[0] + (b[0] - a[0]) * min(1, t1 * 2), cy + a[1] + (b[1] - a[1]) * min(1, t1 * 2)))
                if t1 > 0.5:
                    u = (t1 - 0.5) * 2
                    seg.append((cx + b[0] + (d[0] - b[0]) * u, cy + b[1] + (d[1] - b[1]) * u))
                c.create_line(*[v for pt in seg for v in pt], fill=col, width=12, capstyle="round", joinstyle="round")
            else:
                u = max(0.0, min(1.0, p * 1.6))
                c.create_line(cx - s, cy - s, cx - s + 2 * s * u, cy - s + 2 * s * u, fill=col, width=12, capstyle="round")
                c.create_line(cx + s, cy - s, cx + s - 2 * s * u, cy - s + 2 * s * u, fill=col, width=12, capstyle="round")
            c.create_text(cx, cy + 66 + 34, text=self.t("accepted" if good else ("too_noisy" if noisy else "rejected")),
                          fill=col, font=self.font(24, True))
            self.draw_score(c, st, cx, cy + 66 + 80, W, now, col)
            self.draw_level(c, st, cx, cy + 66 + 80 + 62, now)
        elif state == "detected":
            for j in range(3):
                ph = (now * 1.4 + j / 3.0) % 1.0
                rr = 50 + 60 * ph
                c.create_oval(cx - rr, cy - rr, cx + rr, cy + rr, outline=lerp_color(BG, AMBER, 1 - ph), width=3)
            c.create_oval(cx - 46, cy - 46, cx + 46, cy + 46, fill=lerp_color(BG, AMBER, 0.3), outline=AMBER, width=4)
            c.create_text(cx, cy, text="…", fill=AMBER, font=self.font(30, True))
            c.create_text(cx, cy + 112, text=self.t("detected"), fill=AMBER, font=self.font(16, True))
        else:
            ph = 0.5 + 0.5 * math.sin(now * 2)
            c.create_oval(cx - 46 - 8 * ph, cy - 46 - 8 * ph, cx + 46 + 8 * ph, cy + 46 + 8 * ph,
                          outline=lerp_color(BG, BLUE, 0.35), width=2)
            c.create_oval(cx - 46, cy - 46, cx + 46, cy + 46, fill=lerp_color(BG, BLUE, 0.15), outline=BLUE, width=3)
            # microphone icon
            c.create_oval(cx - 11, cy - 26, cx + 11, cy + 8, fill=BLUE, outline="")
            c.create_arc(cx - 20, cy - 14, cx + 20, cy + 22, start=200, extent=140, style="arc", outline=BLUE, width=4)
            c.create_line(cx, cy + 22, cx, cy + 32, fill=BLUE, width=4)
            c.create_text(cx, cy + 86, text=self.t("normal_wait"), fill=DIM, font=self.font(15))
            if st.score is not None:
                self.draw_score(c, st, cx, cy + 126, W, now, DIM, faded=True)
        if st.offer:                                        # button confirmation is open
            self.draw_offer(c, st, cx, W, H, now)
        # history chips
        if st.history:
            c.create_text(cx, H - 78, text=self.t("history"), fill=DIM, font=self.font(9))
            n = len(st.history)
            x = cx - (n * 58) / 2 + 29
            for score, ok, _t in st.history:
                col = GREEN if ok else RED
                self.rrect(c, x - 26, H - 64, x + 26, H - 40, 10, fill=lerp_color(BG, col, 0.25), outline=col)
                c.create_text(x, H - 52, text="%.2f" % score, fill=col, font=self.font(9, True))
                x += 58

    def draw_offer(self, c, st, cx, W, H, now):
        """Amber banner: 'Was this you? Press Button 1 within N s' with a countdown bar."""
        left = max(0.0, st.offer["deadline"] - now)
        total = max(0.1, st.offer["deadline"] - st.offer["t0"])
        y0, y1 = H - 150, H - 92
        x0, x1 = cx - min(W / 2 - 20, 360), cx + min(W / 2 - 20, 360)
        pulse = 0.5 + 0.5 * math.sin(now * 5)
        self.rrect(c, x0, y0, x1, y1, 14, fill=lerp_color(BG, AMBER, 0.18 + 0.08 * pulse), outline=AMBER, width=2)
        c.create_text(cx, y0 + 17, text=self.t("confirm_offer", s=int(math.ceil(left))), fill=AMBER,
                      font=self.font(15, True))
        c.create_text(cx, y0 + 37, text=self.t("confirm_offer_sub", sc=st.offer["score"], th=st.thr or 0.8),
                      fill=DIM, font=self.font(9))
        bw = (x1 - x0 - 28) * (left / total)
        c.create_rectangle(x0 + 14, y1 - 9, x0 + 14 + bw, y1 - 5, fill=AMBER, outline="")

    def draw_level(self, c, st, cx, y, now):
        """Speech / background level of the last detection (SVLEVEL), amber when below the board's minimum."""
        if not st.level or now - st.level[2] > 12:
            return
        sp, fl = st.level[0], st.level[1]
        low = st.min_level is not None and sp < st.min_level
        txt = self.t("level", s=sp, f=fl, n=sp - fl) + (self.t("level_low") if low else "")
        c.create_text(cx, y, text=txt, fill=AMBER if low else DIM, font=self.font(10, low))

    def draw_score(self, c, st, cx, y, W, now, col, faded=False):
        bw = min(520, W - 200)
        x1, x2 = cx - bw / 2, cx + bw / 2
        self.rrect(c, x1, y, x2, y + 14, 7, fill="#1e293b", outline="")
        sc = max(0.0, min(1.0, st.score if st.score is not None else 0.0))
        fillw = max(14, bw * sc)
        self.rrect(c, x1, y, x1 + fillw, y + 14, 7, fill=lerp_color(BG, col, 0.5 if faded else 1.0), outline="")
        if st.thr is not None:
            tx = x1 + bw * max(0.0, min(1.0, st.thr))
            c.create_line(tx, y - 7, tx, y + 21, fill=AMBER, width=3)
            c.create_text(tx, y + 34, text="%s %.2f" % (self.t("threshold"), st.thr), fill=AMBER, font=self.font(10))
        c.create_text(x1 + fillw, y - 14, text="%.3f" % (st.score or 0), fill=FG, font=self.font(13, True))
        c.create_text(x1, y + 34, text=self.t("score"), fill=DIM, font=self.font(10), anchor="w")

    def draw_wave(self, now):
        c, env = self.wave, self.env
        c.delete("all")
        W, H = max(c.winfo_width(), 400), max(c.winfo_height(), 100)
        left, right = 16, W - 190
        top, bot = 36, H - 12
        mid = (top + bot) / 2
        half = (bot - top) / 2
        c.create_text(left, 16, text=self.t("mic"), fill=DIM, font=self.font(10, True), anchor="w")
        c.create_line(left, mid, right, mid, fill="#1e293b")
        n = len(env.cols)
        step = (right - left) / max(n - 1, 1)
        up, dn = [], []
        for i, (mn, mx) in enumerate(env.cols):
            x = left + i * step
            up.append((x, mid - max(1.0, mx / env.ref * half * 0.95)))
            dn.append((x, mid - min(-1.0, mn / env.ref * half * 0.95)))
        poly = [v for p in up for v in p] + [v for p in reversed(dn) for v in p]
        level = min(1.0, env.rms / max(env.ref, 1) * 2.5)
        col = lerp_color(TEAL, "#ffffff", 0.0 + 0.6 * level) if env.rms > 0 else GRAY
        c.create_polygon(poly, fill=lerp_color(PANEL, col, 0.55), outline=col, width=1)
        # level meter on the right
        mx0, mx1 = right + 40, W - 28
        db = 20 * math.log10(max(env.rms, 1.0) / 32768.0)
        c.create_text((mx0 + mx1) / 2, 16, text=("%.0f dBFS" % db) if env.rms > 1 else self.t("silence"),
                      fill=DIM, font=self.font(10))
        nb = 16
        bh = (bot - top) / nb
        lit = int(round(nb * max(0.0, min(1.0, (db + 70) / 70))))
        for i in range(nb):
            y2 = bot - i * bh
            on = i < lit
            colr = GREEN if i < nb * 0.6 else (AMBER if i < nb * 0.85 else RED)
            c.create_rectangle(mx0, y2 - bh + 2, mx1, y2, fill=colr if on else "#1e293b", outline="")

    # ------------------------------------------------------------------ shutdown
    def on_close(self):
        self.stop_evt.set()
        self.sim_stop.set()
        self.close_logfile()
        self.root.destroy()


# ---------------------------------------------------------------------------------------------
# Self test (no window): python sv_demo.py --selftest
# ---------------------------------------------------------------------------------------------
SAMPLE_LOG = """\
[00:00:00.015,975] \x1b[0m<inf> sv: No enrolled user, entering register mode\x1b[0m
[00:00:00.015,980] \x1b[0m<inf> sv: REGISTER mode: say the wake word 5 times, about 2 s apart (0/5)\x1b[0m
[00:00:08.088,793] \x1b[0m<inf> sv: Wake word detected\x1b[0m
[00:00:08.162,143] \x1b[0m<inf> sv: Enrollment sample saved (1/5)\x1b[0m
[00:00:24.222,263] \x1b[0m<inf> sv: Wake word detected\x1b[0m
[00:00:24.295,616] \x1b[0m<inf> sv: Consistency with previous samples: 0.94\x1b[0m
[00:00:24.295,631] \x1b[0m<inf> sv: Enrollment sample saved (2/5)\x1b[0m
[00:00:30.000,000] [0m<inf> sv: Sample rejected: too different from the previous samples (cosine 0.31 < 0.50), please try again[0m
[00:00:36.931,253] \x1b[0m<inf> sv: Similarity to the stored voiceprint: 0.87\x1b[0m
[00:00:49.285,885] \x1b[0m<inf> sv: Consistency with previous samples: 0.97\x1b[0m
[00:00:49.358,597] \x1b[0m<inf> sv: Enrollment sample saved (3/5)\x1b[0m
[00:00:49.358,693] \x1b[1;31m<err> sv_store: settings_save_one failed (err -2)\x1b[0m
[00:00:49.358,697] \x1b[1;31m<err> sv: Could not write the voiceprint to RRAM; it will be lost at reset\x1b[0m
[00:00:49.358,704] \x1b[0m<inf> sv: Enrollment complete (5/5)\x1b[0m
[00:00:49.358,707] \x1b[0m<inf> sv: NORMAL mode: waiting for the wake word\x1b[0m
[00:00:56.053,368] \x1b[0m<inf> sv: Wake word detected\x1b[0m
[00:00:56.126,697] \x1b[0m<inf> sv: Speaker check: score 0.975, threshold 0.600 -> ACCEPTED (enrolled user)\x1b[0m
[00:01:10.870,991] \x1b[0m<inf> sv: Speaker check: score 0.312, threshold 0.600 -> REJECTED (not the enrolled user)\x1b[0m
[00:01:11.000,000] \x1b[0m<inf> sv: SVAUDIO,-1250,980,412\x1b[0m
"""


def selftest():
    st = DemoState()
    kinds = []
    for ln in SAMPLE_LOG.splitlines():
        for ev in parse_line(ln):
            kinds.append(ev[0])
            st.apply(ev, 100.0)
    assert kinds == ["no_enrolled", "mode_register", "detected", "saved", "detected",
                     "consistency", "saved", "rejected", "stored_sim", "consistency", "saved", "stored", "complete",
                     "mode_normal", "detected", "result", "result", "audio"], kinds
    assert st.mode == "NORMAL" and st.total == 5 and len(st.samples) == 3
    assert st.samples[0]["cons"] is None and abs(st.samples[1]["cons"] - 0.94) < 1e-9
    assert st.samples[2]["stored"] == 0.87 and st.stored is False
    assert st.history[-1][1] is False and abs(st.history[-1][0] - 0.312) < 1e-9
    assert parse_line("[00:01:00.000,000] <inf> sv: SVAUDIO,-5,7,3") == [("audio", -5, 7, 3)]
    assert parse_line("[00:01:00.000,000] <inf> sv: SVSTATE,REGISTER,2,5,0") == [("state", "REGISTER", 2, 5, False, None)]
    assert parse_line("[00:01:00.000,000] <inf> sv: SVSTATE,NORMAL,0,5,1,42") == [("state", "NORMAL", 0, 5, True, 42)]
    assert parse_line("[00:01:00.000,000] <inf> sv: SVCONFIG,thr=650,speech_only=0") == [("config", 650, 0, None)]
    assert parse_line("[00:01:00.000,000] <inf> sv: SVCONFIG,thr=800,speech_only=1,min_level=-40") == \
        [("config", 800, 1, -40)]
    assert parse_line("[00:01:00.000,000] <inf> sv: SVLEVEL,-28.4,-55.1 (speech dBFS, background dBFS)") == \
        [("level", -28.4, -55.1, None)]
    q = parse_line("[00:01:00.000,000] <wrn> sv: Sample rejected: too quiet (speech -45.2 dBFS < -40 dBFS), "
                   "please come closer to the microphone")
    assert q == [("quiet", -45.2, -40.0)], q
    qs = DemoState(); qs.apply(("mode_register", 5), 1.0); qs.apply(q[0], 2.0)
    assert qs.reject[3] == "quiet" and qs.min_level == -40 and len(qs.samples) == 0
    qs.apply(("level", -30.0, -55.0), 3.0); assert qs.level[:2] == (-30.0, -55.0)
    assert parse_line("<inf> sv: SVLEVEL,-28.4,-55.1,id=7 (speech dBFS, background dBFS)") == [("level", -28.4, -55.1, 7)]
    import array
    pcm = array.array("h", [(i * 37) % 2000 - 1000 for i in range(1000)]).tobytes()
    lines = ["<inf> sv: SVDUMP,BEGIN,id=7,samples=1000,rate=16000,window=900"]
    lines += ["<inf> sv: SVD,7,%d,%s" % (k, base64.b64encode(pcm[o:o + 96]).decode())
              for k, o in enumerate(range(0, len(pcm), 96))]
    lines.append("<inf> sv: SVDUMP,END,id=7,crc=%08x" % (zlib.crc32(pcm) & 0xFFFFFFFF))
    dc = DumpCollector()
    out = None
    for ln in lines:
        e = parse_line(ln)[0]
        if e[0] == "dump_begin":
            dc.begin(*e[1:])
        elif e[0] == "dump_data":
            dc.data(*e[1:])
        else:
            out = dc.end(*e[1:])
    assert out is not None and out[0] == pcm and out[1] == 16000
    dc.begin(8, 1000, 16000, 900)
    for ln in lines[1:-2]:
        e = parse_line(ln.replace("SVD,7,", "SVD,8,"))[0]
        dc.data(*e[1:])
    assert dc.end(8, zlib.crc32(pcm) & 0xFFFFFFFF) is None          # one line missing -> not saved
    assert parse_line("[00:01:00.000,000] <inf> sv: SVADAPT,43,0.954,0.50,0.990") == [("adapt", 43, 0.954, 0.5, 0.99)]
    ad = DemoState(); ad.apply(("mode_normal",), 1.0); ad.apply(("adapt", 3, 0.95, 0.15, 0.999), 2.0)
    assert ad.adapt_n == 3
    ad.apply(("state", "NORMAL", 0, 5, True, 7), 3.0); assert ad.adapt_n == 7
    ad.apply(("cleared",), 4.0); assert ad.adapt_n == 0
    # connected in the middle of a session: the state line brings the UI to the right place
    late = DemoState()
    late.apply(("state", "REGISTER", 3, 5, False, None), 1.0)
    assert late.mode == "REGISTER" and len(late.samples) == 3 and late.total == 5
    late.apply(("saved", 4, 5), 2.0)
    assert len(late.samples) == 4
    late.apply(("state", "NORMAL", 0, 5, True, None), 3.0)
    assert late.mode == "NORMAL"
    # without any state line: the first enrollment / result event is enough to infer the mode
    a = DemoState(); a.apply(("saved", 3, 5), 1.0)
    assert a.mode == "REGISTER" and len(a.samples) == 3
    b = DemoState(); b.apply(("result", 0.9, 0.6, True), 1.0)
    assert b.mode == "NORMAL"
    # button-confirmed learning
    assert parse_line("<inf> sv: SVCONFIRM,offer,id=12,score=0.743,anchor=0.721,window=10") == \
        [("confirm_offer", 12, 0.743, 0.721, 10)]
    assert parse_line("<inf> sv: SVCONFIRM,stored,id=12,slot=5,n=6,confirmed=1") == [("confirm_stored", 12, 6, 1)]
    assert parse_line("<inf> sv: SVCONFIRM,denied,id=13,reason=rate") == [("confirm_denied", 13, "rate")]
    assert parse_line("<inf> sv: SVCONFIRM,expired,id=14,reason=new attempt") == [("confirm_expired", 14, "new")]
    assert parse_line("<inf> sv: SVCONFIRM,skip,id=15,reason=anchor,anchor=0.650") == \
        [("confirm_skip", 15, "anchor", 0.65, 0)]
    assert parse_line("<inf> sv: Voice learned (confirmed with Button 1): please say the wake word again") == []
    assert parse_line("<inf> sv: If this was the enrolled user, press Button 1 within 10 s to learn this voice") == []
    assert parse_line("<inf> sv: SVCONFIG,thr=800,speech_only=0,min_level=-100,min_snr=10,bank=3/40,confirm=700,"
                      "confirmed=1/10") == [("config", 800, 0, -100)]
    co = DemoState(); co.apply(("mode_normal",), 1.0); co.apply(("result", 0.74, 0.8, False), 2.0)
    co.apply(("confirm_offer", 12, 0.74, 0.72, 10), 2.0)
    co.tick(9.0); assert co.offer and co.nstate == "rejected"           # card held while the offer is open
    co.apply(("confirm_stored", 12, 6, 1), 10.0); assert co.offer is None
    co.apply(("confirm_offer", 13, 0.75, 0.72, 10), 20.0); co.tick(31.5); assert co.offer is None
    print("selftest OK: %d events parsed" % len(kinds))


# ---------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Speaker verification demo viewer (COM port)")
    ap.add_argument("--port", help="optional: use this COM port only (default: find the board automatically)")
    ap.add_argument("--baud", type=int, default=115200, help="baud rate to try first (default 115200)")
    ap.add_argument("--no-auto", action="store_true", help="do not connect at start")
    ap.add_argument("--simulate", action="store_true", help="run the built-in simulator instead of a device")
    ap.add_argument("--wakeword", default=WAKE_WORD_DEFAULT, help="text shown in the prompts")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    import tkinter as tk
    if sys.platform.startswith("win"):
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:                                   # noqa: BLE001
            pass
    root = tk.Tk()
    app = App(root, args)
    app.bauds = (args.baud,) + tuple(b for b in AutoConnector.BAUDS if b != args.baud)
    if args.simulate:
        root.after(300, app.toggle_sim)
    elif not args.no_auto:
        root.after(300, lambda: app.start_connect(port=args.port))
    root.mainloop()


if __name__ == "__main__":
    main()
