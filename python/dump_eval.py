"""
Replay the audio the board recorded (sv_demo.py: *_results.csv + *_audio/*.wav) offline, through any model.

The .wav files hold the exact samples the board analysed (the last 25,840 samples = the 1.6 s window), so with
the same model and window mode the offline scores must match the board's scores: that is the first check.
After that, other models, --speech-only, or a digital gain (--gain-db) can be compared on the same speech.


    python dump_eval.py --csv sv_logs/<session>_results.csv \
        --run-dir runs/v1mixnmb_m04_L160 --speech-only
    python dump_eval.py --csv ... --run-dir ... --speech-only --gain-db 24

Several sessions: --csv a_results.csv b_results.csv ...   (each session enrolls its own voiceprint)
Cross-session (test): --cross-session also scores every verification against the voiceprints enrolled in the
OTHER sessions (genuine when the speaker is that voiceprint's owner): enrolling once and using it another time.
Other environments (test): --test-noise DIR --test-snr 10 mixes a random noise file from DIR (e.g. MUSAN noise)
into every VERIFICATION utterance at that SNR (relative to the speech level, like SVLEVEL); enrollment stays as
recorded. This shows how much the owner's score drops when the voiceprint is used somewhere noisier.
Noise suppression (test): --denoise applies spectral subtraction before the mel filters (to enrollment and
verification alike), something the board's front-end could also do.
Pre-wake noise subtraction (test): --denoise-prior estimates the background spectrum from the audio BEFORE the
wake word (the first --prior-s seconds of each 2.0 s recording, which lie before the analysed 1.6 s window) and
subtracts it from the window (enrollment and verification alike): what the board could do with a running
background estimate. With --test-noise the noise then covers the whole 2.0 s, so the estimate sees it too.
Stricter enrollment (test): --enroll-min-sim 0.75 drops enrollment samples whose cosine to the mean of the
other samples is below 0.75 (at least 3 samples are kept), to see whether rejecting odd samples helps.
Enrollment follows the board: the accepted enrollment samples since the last "enroll_complete"/"cleared" are
averaged into the voiceprint; every "verify" row is scored against the voiceprint enrolled at that time.
"""
import argparse
import csv
import glob
import os
import zlib

import numpy as np
from scipy.io import wavfile

import frontend as fe
from room_eval import Embedder, eer, speech_only

WINDOW = 25840          # (160 - 1) * 160 + 400 samples behind one 1.6 s window


def find_wav(csv_path, audio_id):
    d = os.path.dirname(os.path.abspath(csv_path))
    base = os.path.basename(csv_path).replace("_results.csv", "")
    for p in (os.path.join(d, base + "_audio", "%s_%05d.wav" % (base, audio_id)),
              os.path.join(d, "%s_%05d.wav" % (base, audio_id))):
        if os.path.exists(p):
            return p
    return None


def speech_power(w):
    """Mean power of the 40 loudest 10 ms frames (the board's SVLEVEL 'speech' level)."""
    n = len(w) // 160
    ms = np.sort((w[: n * 160].reshape(n, 160).astype(np.float64) ** 2).mean(axis=1))
    return float(ms[-40:].mean())


def power_spec(x, cfg=fe.CFG):
    win = int(cfg["sr"] * cfg["win_ms"] / 1000)
    hop = int(cfg["sr"] * cfg["step_ms"] / 1000)
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    spec = np.fft.rfft(frames * np.hanning(win).astype(np.float32), n=cfg["n_fft"], axis=1)
    return (spec.real ** 2 + spec.imag ** 2).astype(np.float64)


def logmel_denoise_prior(x_full, n_window, prior_s=0.5, alpha=1.0, beta=0.1, cfg=fe.CFG):
    """Background spectrum = mean power per FFT bin of the frames in the first prior_s seconds (frames louder than
    their median + 6 dB are dropped, in case speech started early); subtract alpha * it from the window frames,
    keep at least beta * the original power; then the usual mel filters and log."""
    pre = power_spec(x_full[: int(prior_s * cfg["sr"])])
    e = pre.sum(axis=1)
    keep = e <= np.median(e) * 10 ** 0.6
    N = pre[keep].mean(axis=0, keepdims=True) if keep.any() else pre.mean(axis=0, keepdims=True)
    P = power_spec(x_full[-n_window:])
    P = np.maximum(P - alpha * N, beta * P)
    return np.log(P @ fe.mel_filterbank(cfg).T + cfg["eps"]).astype(np.float32)


def logmel_denoise(x, alpha=2.0, beta=0.05, cfg=fe.CFG):
    """Spectral subtraction: noise per FFT bin = 10th percentile over the window's frames;
    P' = max(P - alpha * noise, beta * P); then the usual mel filters and log."""
    win = int(cfg["sr"] * cfg["win_ms"] / 1000)
    hop = int(cfg["sr"] * cfg["step_ms"] / 1000)
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    spec = np.fft.rfft(frames * np.hanning(win).astype(np.float32), n=cfg["n_fft"], axis=1)
    P = (spec.real ** 2 + spec.imag ** 2).astype(np.float64)
    N = np.percentile(P, 10, axis=0, keepdims=True)
    P = np.maximum(P - alpha * N, beta * P)
    return np.log(P @ fe.mel_filterbank(cfg).T + cfg["eps"]).astype(np.float32)


SNR2 = {}                   # (session, audio id) -> speech vs mean background before the word
LOC = {}                    # (session, audio id) -> location[/env] label of the verification
TEMPLATE_LMS = []           # enrollment log-mels of each template (same order as templates)
VNOISE = {}                 # (session, audio id) -> background log-mel frames before the word
LEVELS = {}                 # (session, audio id) -> speech level dBFS of the raw board audio (SVLEVEL speech)
ENROLL_LEVEL = {}           # session -> mean speech level of the (last) enrollment in it


def window_level(x):
    """speech level (dBFS, raw board samples) like SVLEVEL: mean power of the 40 loudest 10 ms blocks."""
    b = np.asarray(x[-160 * 160:], np.float64).reshape(160, 160)
    p = np.sort((b ** 2).mean(axis=1))
    return float(10 * np.log10(p[-40:].mean() / 32768.0 ** 2 + 1e-12))


def window_snr(x):
    """speech - background (dB) of the newest 1.6 s like the board's SVLEVEL: mean power of the 40 loudest 10 ms
    blocks vs the 10th percentile (index 16 of 160 sorted blocks)."""
    b = np.asarray(x[-160 * 160:], np.float64).reshape(160, 160)
    p = np.sort((b ** 2).mean(axis=1))
    return float(10 * np.log10((p[-40:].mean() + 1e-12) / (p[16] + 1e-12)))


class DumpEmbedder:
    def __init__(self, emb, gain_db, noise_dir="", snr_db=None, denoise=False, prior=None, rel_floor=0.0):
        self.emb = emb
        self.rel_floor = rel_floor         # dB below the utterance's loudest log-mel values; 0 = off
        self.gain = 10 ** (gain_db / 20.0)
        self.denoise = denoise
        self.prior = prior                 # None, or dict(prior_s, alpha, beta)
        self.snr = snr_db
        self.noise = []
        if noise_dir:
            self.noise = sorted(glob.glob(os.path.join(os.path.expanduser(noise_dir), "**", "*.wav"), recursive=True))
            if not self.noise:
                raise SystemExit("no .wav found in %s" % noise_dir)
            print("test noise: %d files from %s at SNR %g dB (verification only)" % (len(self.noise), noise_dir, snr_db))
        self._cache = {}

    def _noise_segment(self, key, n):
        rng = np.random.default_rng(zlib.crc32(os.path.basename(key).encode()))   # same noise every run
        f = self.noise[int(rng.integers(len(self.noise)))]
        if f not in self._cache:
            self._cache[f] = fe.load_audio(f, fe.CFG["sr"]).astype(np.float64)
        z = self._cache[f]
        if len(z) < n:
            z = np.tile(z, -(-n // max(1, len(z))))
        a = int(rng.integers(0, len(z) - n + 1))
        return z[a:a + n]

    def embed_wav(self, path, test=False):
        sr, x = wavfile.read(path)
        if sr != fe.CFG["sr"] or x.dtype != np.int16:
            raise ValueError("%s: expected 16 kHz int16" % path)
        full = x.astype(np.float64)                             # the whole 2.0 s (window = last WINDOW samples)
        if test and self.noise:
            z = self._noise_segment(path, len(full))
            pz = float(np.mean(z[-WINDOW:] ** 2)) + 1e-12
            full = full + z * np.sqrt(speech_power(full[-WINDOW:]) / (pz * 10 ** (self.snr / 10.0)))
            full = np.clip(np.round(full), -32768, 32767)       # still 16-bit audio, like the PDM samples
        self.last_snr = window_snr(full)                        # what the board's SVLEVEL would report
        self.last_level = window_level(full)
        full = full / 32768.0 * self.gain                       # gain applied in float: no clipping
        w = full[-WINDOW:].astype(np.float32)
        if self.prior is not None:
            lm = logmel_denoise_prior(full, WINDOW, **self.prior)
        elif self.denoise:
            lm = logmel_denoise(w)
        else:
            lm = fe.logmel(w)
        if self.rel_floor > 0:            # same speech-to-floor range for every distance / loudness
            lm = np.asarray(lm)
            lm = np.maximum(lm, np.percentile(lm, 99.5) - self.rel_floor * np.log(10) / 10).astype(np.float32)
        self.last_lm = lm
        self.last_noise_lm = background_lm(full)
        return self.emb.embed_lm(lm)


def background_lm(full):
    """log-mel frames of the background just before the word (the part of the 2 s dump before the speech starts);
    what the board could keep from before the wake word. Falls back to the quietest 10 ms blocks."""
    n = len(full) // 160
    db = 10 * np.log10((full[: n * 160].reshape(n, 160) ** 2).mean(axis=1) + 1e-20)
    floor = np.percentile(db, 10)
    on = np.where(db > floor + 10)[0]
    stop = (on[0] - 5) * 160 if len(on) else len(full)
    seg = full[:stop] if stop >= 4000 else None
    if seg is None:
        q = np.argsort(db)[: max(25, n * 3 // 10)]
        seg = np.concatenate([full[i * 160:(i + 1) * 160] for i in sorted(q)])
    if len(seg) < 400:
        return None
    # SNR against the AVERAGE background before the word (talk / music are not quiet most of the time, the board's
    # 10th-percentile background misses them)
    w = full[-160 * 160:].reshape(160, 160)
    sp = np.sort((w ** 2).mean(axis=1))[-40:].mean()
    BG_SNR2[0] = float(10 * np.log10((sp + 1e-20) / (np.mean(seg ** 2) + 1e-20)))
    lm = fe.logmel(seg.astype(np.float32))
    e = lm.mean(axis=1) * (10 / np.log(10))                       # frame level, dB
    BG_SPREAD[0] = float(np.percentile(e, 90) - np.percentile(e, 10)) if len(e) > 3 else 99.0
    return lm


BG_SNR2 = [99.0]            # speech vs mean background before the word, dB (see background_lm)
BG_SPREAD = [99.0]          # level spread (dB) of the last background_lm(): small = steady noise (fan, white noise)


def nm_wanted(a, snr, spread):
    """--noise-match only where it helps: steady background (spread <= --nm-max-spread) that is loud enough
    (speech less than --nm-max-snr dB above it)."""
    return snr < a.nm_max_snr and spread <= a.nm_max_spread


def noise_matched(emb, enroll_lms, noise_lm):
    """Voiceprint from the enrollment features with the TEST's background added (power domain, like train_sv.py
    add_noise but at the real absolute level): enrollment and test then contain the same noise."""
    if noise_lm is None or not len(noise_lm):
        return None
    vs = []
    for lm in enroll_lms:
        nz = np.tile(noise_lm, (-(-lm.shape[0] // noise_lm.shape[0]), 1))[: lm.shape[0]]
        mix = np.log(np.exp(lm.astype(np.float64)) + np.exp(nz.astype(np.float64))).astype(np.float32)
        vs.append(emb.embed_lm(mix))
    v = np.mean(vs, axis=0)
    return v / (np.linalg.norm(v) + 1e-9)


def run(a, de):
    trials = []                                  # (session, id, enrolled, speaker, device score, offline score)
    templates = []                               # (session, owner, voiceprint)
    verifies = []                                # (session, id, speaker, embedding)
    T, enrolled, T_lms = None, "", []
    for c in a.csv:
        rows = list(csv.DictReader(open(os.path.expanduser(c), encoding="utf-8-sig")))
        session = os.path.basename(c).replace("_results.csv", "")
        if not getattr(a, "carry_enroll", False):
            T, enrolled, T_lms = None, "", []
        pending, missing = [], 0
        pend_lv, pend_lm = [], []
        for r in rows:
            ev = r["event"]
            if ev == "cleared":
                pending, T, pend_lm = [], None, []
            elif ev == "enroll_sample" and r.get("audio_id"):
                p = find_wav(c, int(r["audio_id"]))
                if p is None:
                    missing += 1
                    continue
                pending.append(de.embed_wav(p))
                pend_lv.append(de.last_level)
                pend_lm.append(de.last_lm)
            elif ev == "enroll_complete":
                if pending and getattr(a, "enroll_min_sim", 0) > 0 and len(pending) > 3:
                    P = np.stack(pending)
                    loo = []
                    for k in range(len(P)):
                        m = np.delete(P, k, axis=0).mean(axis=0)
                        loo.append(float(P[k] @ (m / (np.linalg.norm(m) + 1e-9))))
                    order = np.argsort(loo)[::-1]
                    keep = [k for k in order if loo[k] >= a.enroll_min_sim]
                    if len(keep) < 3:
                        keep = list(order[:3])
                    print("%s enrollment: similarity to the others %s -> kept %d of %d"
                          % (session, " ".join("%.2f" % v for v in loo), len(keep), len(P)))
                    pending = [pending[k] for k in sorted(keep)]
                    pend_lm = [pend_lm[k] for k in sorted(keep)]
                if pend_lv:
                    ENROLL_LEVEL[session] = float(10 * np.log10(np.mean(10 ** (np.array(pend_lv) / 10))))
                pend_lv = []
                if pending:
                    v = np.mean(pending, axis=0)
                    T = v / (np.linalg.norm(v) + 1e-9)
                    enrolled = r.get("enrolled", "") or r.get("speaker", "")
                    templates.append((session, enrolled, T))
                    T_lms = list(pend_lm)
                    TEMPLATE_LMS.append(T_lms)
                pending, pend_lm = [], []
            elif ev == "enroll_add_complete" and pending:
                v = np.mean(pending, axis=0)
                v = v / (np.linalg.norm(v) + 1e-9)
                T = v if T is None else (T + v) / (np.linalg.norm(T + v) + 1e-9)    # like the board: equal weight
                enrolled = r.get("enrolled", "") or enrolled
                templates.append((session, enrolled, T))
                T_lms = list(T_lms) + list(pend_lm)
                TEMPLATE_LMS.append(T_lms)
                pending, pend_lm = [], []
            elif ev == "verify" and r.get("audio_id") and T is not None:
                p = find_wav(c, int(r["audio_id"]))
                if p is None:
                    missing += 1
                    continue
                e = de.embed_wav(p, test=True)
                dev = float(r["score"]) if r.get("score") else float("nan")
                VNOISE[(session, int(r["audio_id"]))] = (de.last_noise_lm, de.last_snr, BG_SPREAD[0])
                SNR2[(session, int(r["audio_id"]))] = BG_SNR2[0]
                LOC[(session, int(r["audio_id"]))] = "/".join(v for v in (r.get("location", ""), r.get("env", ""))
                                                             if v and v != "normal")
                sc = float(e @ T)
                if getattr(a, "noise_match", False) and T_lms and nm_wanted(a, de.last_snr, BG_SPREAD[0]):
                    Tn = noise_matched(de.emb, T_lms, de.last_noise_lm)
                    if Tn is not None:
                        sc = float(e @ Tn)
                trials.append((session, int(r["audio_id"]), r.get("enrolled") or enrolled, r.get("speaker", ""),
                               dev, sc, de.last_snr))
                verifies.append((session, int(r["audio_id"]), r.get("speaker", ""), e, de.last_snr))
                LEVELS[(session, int(r["audio_id"]))] = de.last_level
        if missing:
            print("%s: %d audio files not found" % (session, missing))
    if getattr(a, "cross_session", False):
        n0 = len(trials)
        for (s_t, owner, T), lms in zip(templates, TEMPLATE_LMS):
            for s_v, i, spk, e, snr in verifies:
                if s_v != s_t and spk:
                    short = lambda x: x.split("_")[1] if x.count("_") >= 2 else x[-8:]
                    sc = float(e @ T)
                    vn = VNOISE.get((s_v, i))
                    if getattr(a, "noise_match", False) and vn and nm_wanted(a, vn[1], vn[2]):
                        Tn = noise_matched(de.emb, lms, vn[0])
                        if Tn is not None:
                            sc = float(e @ Tn)
                    trials.append(("%s <- vp %s" % (short(s_v), short(s_t)), i, owner, spk, float("nan"), sc, snr))
        print("cross-session: %d extra trials (verifications scored against other sessions' voiceprints)"
              % (len(trials) - n0))
    if getattr(a, "multi_enroll", False):
        report_multi(templates, verifies, [float(v) for v in a.thresholds.split(",")])
    if getattr(a, "bank_sim", False):
        report_bank(templates, verifies, a)
    if getattr(a, "nap", ""):
        report_nap(templates, verifies, a)
    return trials


def nap_basis(E, groups, speakers, k, min_n=2):
    """Directions of within-speaker variation between sessions (NAP): for every speaker, the mean embedding of each
    session minus the speaker's mean; the top-k principal directions of these differences. Returns (128, k)."""
    D = []
    for sp in set(speakers):
        idx = [i for i, s_ in enumerate(speakers) if s_ == sp]
        gm = {}
        for i in idx:
            gm.setdefault(groups[i], []).append(E[i])
        means = [np.mean(v, axis=0) for v in gm.values() if len(v) >= min_n]
        if len(means) < 2:
            continue
        mu = np.mean(means, axis=0)
        D += [m - mu for m in means]
    if len(D) < 2:
        return np.zeros((E.shape[1], 0))
    D = np.stack(D)
    _, _, vt = np.linalg.svd(D, full_matrices=False)
    return vt[: min(k, len(vt))].T


def _proj(x, U):
    y = x - (x @ U) @ U.T if U.shape[1] else x
    return y / (np.linalg.norm(y, axis=-1, keepdims=True) + 1e-9)


def report_nap(templates, verifies, a):
    """Leave-one-owner-out NAP test: for each enrolled owner, the directions are estimated WITHOUT any of that
    owner's recordings, then the owner's voiceprints (all sessions) are scored against every verification. Compared
    at the same impostor rate, because the projection shifts all scores."""
    ks = [int(v) for v in str(a.nap).split(",")]
    V = [(s_v, spk.lower(), e) for s_v, i, spk, e, snr in verifies if spk]
    E = np.stack([v[2] for v in V])
    owners = sorted({o.lower() for _, o, _ in templates if o})
    print("\nNAP (session directions projected out), leave-one-owner-out; owners: %s" % ", ".join(owners))
    print("   %-4s %7s %22s %22s %22s" % ("k", "EER", "genuine @ impostor 2%", "genuine @ impostor 5%",
                                        "genuine @ imp. 10%"))
    for k in ks:
        G, I = [], []
        n_dirs = []
        for o in owners:
            keep = [i for i, v in enumerate(V) if v[1] != o]
            U = nap_basis(E[keep], [V[i][0] for i in keep], [V[i][1] for i in keep], k)
            n_dirs.append(U.shape[1])
            EP = _proj(E, U)
            for s_t, owner, T in templates:
                if owner.lower() != o:
                    continue
                t = _proj(T, U)
                for j, (s_v, spk, _) in enumerate(V):
                    (G if spk == o else I).append(float(EP[j] @ t))
        G, I = np.array(G), np.array(I)
        e, _ = eer(G, I)
        line = "   %-4d %6.1f%%" % (k, 100 * e)
        for far in (0.02, 0.05, 0.10):
            th = np.quantile(I, 1 - far)
            line += " %21.1f%%" % (100 * np.mean(G > th))
        print(line + ("   (directions used: %s)" % "/".join(map(str, n_dirs)) if k else "   (no projection)"))
    print("   (each owner's voiceprints of all sessions vs all verifications, own session included)")


def _q8(v):
    return np.clip(np.round(v * 127.0), -127, 127) / 127.0          # the board stores int8


def _bank_run(templates, verifies, order, thr, gate, k, w, snr_min, nov, store_thr):
    """One replay of the firmware rules; returns totals and per-owner stats."""
    tot = {"ga": [0, 0], "gb": [0, 0], "ia": [0, 0], "ib": [0, 0], "stored": 0, "stored_imp": 0}
    per = []
    seen = set()
    for s_t, owner, T in templates:
        owner = owner.lower()
        if not owner or owner in seen or s_t not in order:
            continue
        seen.add(owner)
        bank, n_imp = [], 0
        st = {"ga": [0, 0], "gb": [0, 0], "ia": [0, 0], "ib": [0, 0]}
        for s_v, i, spk, e, snr in verifies[order[s_t]:]:
            spk = spk.lower()
            if not spk:
                continue
            sa = float(e @ T)
            sc = sa
            if bank:
                B = np.stack(bank)
                top = B[np.argsort(B @ e)[::-1][:k]].sum(axis=0)
                t = T + w * top / (np.linalg.norm(top) + 1e-12)
                sc = max(sa, float(e @ (t / np.linalg.norm(t))))
            noisy = snr < gate
            ok_a, ok_b = (not noisy) and sa >= thr, (not noisy) and sc >= thr
            key = "g" if spk == owner else "i"
            for kk, ok in ((key + "a", ok_a), (key + "b", ok_b)):
                st[kk][0] += ok
                st[kk][1] += 1
            if ok_b and sa >= max(thr, store_thr) and snr >= snr_min:
                if max((float(b @ e) for b in bank), default=-1.0) < nov:
                    bank.append(_q8(e))
                    if len(bank) > SV_BANK_MAX:
                        bank.pop(0)
                    n_imp += key == "i"
        for kk in ("ga", "gb", "ia", "ib"):
            tot[kk][0] += st[kk][0]
            tot[kk][1] += st[kk][1]
        tot["stored"] += len(bank)
        tot["stored_imp"] += n_imp
        per.append((owner, st, len(bank), n_imp))
    return tot, per


def report_bank(templates, verifies, a):
    """Replays the firmware's voiceprint bank (sv_bank.c, SV_BANK_* in sv_app.c) in time order: for each owner,
    the anchor is their first enrollment; every later verification (anyone speaking) is scored, decided and maybe
    stored exactly like on the board. Compares with the anchor alone on the same attempts, for every combination
    of the --bank-* lists."""
    order = {}
    for n, (s_v, i, spk, e, snr) in enumerate(verifies):
        order.setdefault(s_v, n)
    fl = lambda x: [float(v) for v in str(x).split(",")]
    print("\nvoiceprint bank replay: noise gate %g dB, store if SNR >= %g dB, top-%d   (anchor alone -> with bank)"
          % (a.bank_gate, a.bank_min_snr, a.bank_topk))
    print("   %-5s %-6s %-6s %-6s %22s %24s %18s" % ("thr", "store", "novel", "weight", "genuine pass",
                                                    "impostor accepted", "bank (impostor)"))
    pc = lambda x: "%5.1f%%" % (100.0 * x[0] / x[1]) if x[1] else "  -  "
    for thr in fl(a.bank_thr):
        for st_thr in fl(a.bank_store_thr):
            for nov in fl(a.bank_novelty):
                for w in fl(a.bank_weight):
                    tot, per = _bank_run(templates, verifies, order, thr, a.bank_gate, a.bank_topk, w,
                                         a.bank_min_snr, nov, st_thr)
                    print("   %-5.2f %-6.2f %-6.2f %-6.1f %9s -> %-9s %10s -> %-9s %8d (%d)"
                          % (thr, max(thr, st_thr), nov, w, pc(tot["ga"]), pc(tot["gb"]), pc(tot["ia"]),
                             pc(tot["ib"]), tot["stored"], tot["stored_imp"]))
                    if a.bank_detail:
                        for owner, s_, nb, ni in per:
                            print("         %-8s genuine %s -> %s (n=%d)  impostor %s -> %s (n=%d)  bank %d (%d)"
                                  % (owner, pc(s_["ga"]), pc(s_["gb"]), s_["ga"][1], pc(s_["ia"]), pc(s_["ib"]),
                                     s_["ia"][1], nb, ni))


SV_BANK_MAX = 40


def report_multi(templates, verifies, ths):
    """Enrollment in two places: voiceprint = mean of the owner's voiceprints from two sessions, tested on the
    verifications of all OTHER sessions. Compared with each of the two single-session voiceprints on exactly the
    same test verifications."""
    by = {}
    for s_t, owner, T in templates:
        if owner:
            by.setdefault(owner.lower(), []).append((s_t, T))
    out = {"single": ([], []), "two": ([], [])}
    print("\ntwo-place enrollment (voiceprints of two sessions averaged; tested on the other sessions):")
    for owner, lst in sorted(by.items()):
        n_pairs = 0
        for x in range(len(lst)):
            for y in range(x + 1, len(lst)):
                (s1, T1), (s2, T2) = lst[x], lst[y]
                if s1 == s2:
                    continue
                T12 = T1 + T2
                T12 = T12 / (np.linalg.norm(T12) + 1e-9)
                tests = [(spk.lower(), e) for s_v, i, spk, e, snr in verifies if s_v not in (s1, s2) and spk]
                if not tests:
                    continue
                n_pairs += 1
                for spk, e in tests:
                    k = 0 if spk == owner else 1
                    out["two"][k].append(float(e @ T12))
                    out["single"][k].extend([float(e @ T1), float(e @ T2)])
        print("   %-8s %d sessions enrolled, %d pairs" % (owner, len(lst), n_pairs))
    for name in ("single", "two"):
        g, i_ = np.array(out[name][0]), np.array(out[name][1])
        if len(g) == 0 or len(i_) == 0:
            print("   not enough data (an owner needs voiceprints from 3 or more sessions)")
            return
        e, th = eer(g, i_)
        line = "   %-7s genuine %.3f  impostor %.3f  EER %4.1f%%" % (
            "1 place" if name == "single" else "2 places", g.mean(), i_.mean(), 100 * e)
        for t in ths:
            line += "  | thr %.2f: %3.0f%% / %4.1f%%" % (t, 100 * np.mean(g >= t), 100 * np.mean(i_ >= t))
        print(line)
    print("   (thr X: genuine pass / impostor accepted)")


def report_by_loc(trials, thr):
    """same-session trials grouped by the location / env label: genuine and impostor scores per condition"""
    by = {}
    for t in trials:
        k = LOC.get((t[0], t[1]))
        if k is None or not t[3]:
            continue
        g = t[2].lower() == t[3].lower()
        e_ = by.setdefault(k, ([], [], [], []))
        e_[0 if g else 1].append(t[5])
        e_[2].append(t[6])
        e_[3].append(SNR2.get((t[0], t[1]), np.nan))
    print("\nby location/env label (threshold %.2f):" % thr)
    print("   %-20s %7s %7s %32s %32s" % ("condition", "SNR dB", "SNR2 dB", "genuine mean [min..max] pass (n)",
                                          "impostor mean [max] accepted (n)"))
    for k in sorted(by):
        G, I = np.array(by[k][0]), np.array(by[k][1])
        snr = np.median(by[k][2])
        snr2 = np.nanmedian(by[k][3]) if np.isfinite(by[k][3]).any() else np.nan
        gs = "%.3f [%.3f..%.3f] %3.0f%% (%d)" % (G.mean(), G.min(), G.max(), 100 * np.mean(G >= thr), len(G)) if len(G) else "-"
        is_ = "%.3f [%.3f] %4.1f%% (%d)" % (I.mean(), I.max(), 100 * np.mean(I >= thr), len(I)) if len(I) else "-"
        print("   %-20s %7.1f %7.1f %32s %32s" % (k[:20], snr, snr2, gs, is_))


def report_level(trials):
    """Scores by the speaker's level (same-session trials: voiceprint and test from the same session).
    Also the test level relative to the level of the person's own enrollment is not known here, so the plain
    level is shown; a strong slope for genuine scores means loudness / distance matters."""
    bins = [-99, -60, -55, -50, -45, -40, 0]
    names = ["<-60", "-60..-55", "-55..-50", "-50..-45", "-45..-40", ">-40"]
    G, I = [[] for _ in names], [[] for _ in names]
    for t in trials:
        lv = LEVELS.get((t[0], t[1]))
        en, sp = t[2].lower(), t[3].lower()
        if lv is None or not sp:
            continue
        k = int(np.searchsorted(bins, lv, side="right")) - 1
        k = min(max(k, 0), len(names) - 1)
        (G if en == sp else I)[k].append(t[5])
    print("\nscore by speech level (dBFS, like SVLEVEL), same-session trials:")
    print("   %-10s %22s %22s" % ("level", "genuine mean (n)", "impostor mean (n)"))
    for k, nm in enumerate(names):
        f = lambda v: "%.3f (%3d)" % (np.mean(v), len(v)) if v else "    -     "
        print("   %-10s %22s %22s" % (nm, f(G[k]), f(I[k])))
    # relative to the enrollment: louder / softer than when the voiceprint was made
    rb = [-99, -10, -5, -2, 2, 5, 10, 99]
    rn = ["< -10 dB", "-10..-5", "-5..-2", "-2..+2", "+2..+5", "+5..+10", "> +10 dB"]
    G, I = [[] for _ in rn], [[] for _ in rn]
    for t in trials:
        lv, el = LEVELS.get((t[0], t[1])), ENROLL_LEVEL.get(t[0])
        en, sp = t[2].lower(), t[3].lower()
        if lv is None or el is None or not sp:
            continue
        k = min(max(int(np.searchsorted(rb, lv - el, side="right")) - 1, 0), len(rn) - 1)
        (G if en == sp else I)[k].append(t[5])
    print("score by level relative to the enrollment (test - enrollment), same-session trials:")
    print("   %-10s %22s %22s" % ("relative", "genuine mean (n)", "impostor mean (n)"))
    for k, nm in enumerate(rn):
        f = lambda v: "%.3f (%3d)" % (np.mean(v), len(v)) if v else "    -     "
        print("   %-10s %22s %22s" % (nm, f(G[k]), f(I[k])))


def report_gate(trials, ths, gates):
    """Noise gate (CONFIG_SV_VERIFY_MIN_SNR_DB): a verification whose speech is less than X dB above the background
    is answered "too noisy, please try again" instead of accepted / rejected."""
    lab = [(t[2].lower(), t[3].lower()) for t in trials]
    G = [(t[5], t[6]) for t, (en, sp) in zip(trials, lab) if sp and en == sp]
    I = [(t[5], t[6]) for t, (en, sp) in zip(trials, lab) if sp and en != sp]
    if not G or not I:
        return
    gs, gn = np.array([g[0] for g in G]), np.array([g[1] for g in G])
    is_, in_ = np.array([i[0] for i in I]), np.array([i[1] for i in I])
    bins = [-99, 5, 10, 15, 20, 99]
    print("\nspeech - background (dB), like SVLEVEL:   <5   5-10  10-15  15-20  >20")
    print("   genuine  (n=%3d)                      %4d  %5d  %5d  %5d  %4d" % ((len(gn),) + tuple(np.histogram(gn, bins)[0])))
    print("   impostor (n=%3d)                      %4d  %5d  %5d  %5d  %4d" % ((len(in_),) + tuple(np.histogram(in_, bins)[0])))
    print("noise gate: below X dB -> 'too noisy, try again' (no decision)")
    print("   %-5s %-5s %15s %15s %22s %26s" % ("X dB", "thr", "genuine pass", "genuine noisy", "impostor accepted",
                                              "impostor stopped by gate"))
    for x in gates:
        for th in ths:
            g_ok = (gn >= x) & (gs >= th)
            i_ok = (in_ >= x) & (is_ >= th)
            i_stop = (in_ < x) & (is_ >= th)
            print("   %-5s %-5.2f %8.0f%% (%3d) %8.0f%% (%3d) %14.1f%% (%3d) %18d of %d"
                  % ("off" if x <= -99 else "%g" % x, th, 100 * g_ok.mean(), g_ok.sum(), 100 * (gn < x).mean(),
                     (gn < x).sum(), 100 * i_ok.mean(), i_ok.sum(), i_stop.sum(), (is_ >= th).sum()))


def report(trials, ths):
    if not trials:
        print("no scored trials (enrollment samples and verify rows need audio_id and the .wav files)")
        return
    print("\n%-28s %4s  %-8s %-8s %7s %8s" % ("session", "id", "enrolled", "speaker", "board", "offline"))
    for s, i, en, sp, dv, of, _ in trials:
        print("%-28s %4d  %-8s %-8s %7.3f %8.3f%s" % (s[-28:], i, en, sp, dv, of, "" if sp else "   (speaker not labelled)"))
    owners = sorted({t[2].lower() for t in trials if t[2]})
    speakers = sorted({t[3].lower() for t in trials if t[3]})
    if owners and speakers:
        print("\nvoiceprint owner (rows) x speaker (columns): mean [min..max] (n)")
        print("   %-10s" % "" + "".join("%-24s" % sp for sp in speakers))
        for ow in owners:
            line = "   %-10s" % ow
            for sp in speakers:
                v = np.array([t[5] for t in trials if t[2].lower() == ow and t[3].lower() == sp])
                line += "%-24s" % ("%.2f [%.2f..%.2f] (%d)%s" % (v.mean(), v.min(), v.max(), len(v), "*" if ow == sp else "")
                                    if len(v) else "-")
            print(line)
        print("   (* = owner speaking; the other columns are impostors)")
    d = np.array([t[4] for t in trials])
    o = np.array([t[5] for t in trials])
    ok = ~np.isnan(d)
    if ok.sum() >= 2:
        print("\nboard vs offline: mean |difference| %.4f, max %.4f  (only meaningful when the board used the same "
              "model and settings)"
              % (np.abs(d[ok] - o[ok]).mean(), np.abs(d[ok] - o[ok]).max()))
    lab = [(t[2].lower(), t[3].lower()) for t in trials]
    g = np.array([t[5] for t, (en, sp) in zip(trials, lab) if sp and en == sp])
    i_ = np.array([t[5] for t, (en, sp) in zip(trials, lab) if sp and en != sp])
    if len(g) and len(i_):
        e, th = eer(g, i_)
        print("offline: genuine %.3f [%.3f..%.3f] (n=%d)  impostor %.3f [%.3f..%.3f] (n=%d)  EER %.1f%% (thr %.3f)"
              % (g.mean(), g.min(), g.max(), len(g), i_.mean(), i_.min(), i_.max(), len(i_), e * 100, th))
        print("         gap between the lowest genuine and the highest impostor score: %+.3f" % (g.min() - i_.max()))
        print("         genuine pass at the same impostor rate:  " + "   ".join(
            "imp %g%% -> %.1f%%" % (100 * f, 100 * np.mean(g > np.quantile(i_, 1 - f))) for f in (0.02, 0.05, 0.10)))
        for th in ths:
            print("   thr %.2f: genuine pass %3.0f%% (%d/%d)   impostor accepted %4.1f%% (%d/%d)"
                  % (th, 100 * np.mean(g >= th), int((g >= th).sum()), len(g),
                     100 * np.mean(i_ >= th), int((i_ >= th).sum()), len(i_)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True, help="*_results.csv from sv_demo.py (one or more sessions)")
    ap.add_argument("--run-dir", default=os.path.expanduser("runs/v1mixnmb_m04_L160"))
    ap.add_argument("--speech-only", action="store_true", help="like SV_SPEECH_ONLY 1 on the board")
    ap.add_argument("--gain-db", type=float, default=0.0, help="digital gain before the front-end (test only)")
    ap.add_argument("--thresholds", default="0.55,0.60,0.65,0.70,0.75,0.80")
    ap.add_argument("--test-noise", default="", help="folder of noise .wav mixed into verification utterances")
    ap.add_argument("--test-snr", type=float, default=10.0, help="SNR (dB) for --test-noise")
    ap.add_argument("--denoise", action="store_true", help="spectral subtraction before the mel filters")
    ap.add_argument("--rel-floor", type=float, default=0.0,
                    help="raise every log-mel value to at least (loudest - this many dB) of the utterance; 0 = off")
    ap.add_argument("--denoise-prior", action="store_true",
                    help="subtract the background spectrum measured before the wake word (see top)")
    ap.add_argument("--prior-s", type=float, default=0.5, help="seconds at the start of the recording used")
    ap.add_argument("--dn-alpha", type=float, default=1.0, help="over-subtraction factor")
    ap.add_argument("--dn-floor", type=float, default=0.1, help="spectral floor (fraction of the original power)")
    ap.add_argument("--min-snr", default="",
                    help="noise gate test, e.g. 6,8,10,12: speech-background below X dB -> 'too noisy' (no decision)")
    ap.add_argument("--noise-match", action="store_true",
                    help="score against the enrollment with the test's own background added (noise-matched voiceprint)")
    ap.add_argument("--nm-max-snr", type=float, default=99.0, help="--noise-match only below this speech-above-background")
    ap.add_argument("--nm-max-spread", type=float, default=99.0,
                    help="--noise-match only for steady backgrounds (level spread in dB, white noise ~3, music ~10+)")
    ap.add_argument("--carry-enroll", action="store_true",
                    help="a session without its own enrollment uses the previous session's (the board keeps it in RRAM)")
    ap.add_argument("--by-loc", action="store_true", help="table per location/env label")
    ap.add_argument("--loc-thr", type=float, default=0.80, help="threshold for --by-loc")
    ap.add_argument("--by-level", action="store_true", help="scores by the speaker's level (SVLEVEL speech)")
    ap.add_argument("--nap", default="", help="NAP test: numbers of directions to remove, e.g. 0,1,2,4,8")
    ap.add_argument("--bank-sim", action="store_true", help="replay the firmware's voiceprint bank (see report_bank)")
    ap.add_argument("--bank-thr", default="0.75", help="CONFIG_SV_ACCEPT_THRESHOLD / 1000 (list allowed)")
    ap.add_argument("--bank-store-thr", default="0.75,0.80,0.85",
                    help="SV_BANK_STORE_MIN_SCORE / 1000: anchor score needed to store (list)")
    ap.add_argument("--bank-detail", action="store_true", help="per-owner lines")
    ap.add_argument("--bank-gate", type=float, default=10.0, help="CONFIG_SV_VERIFY_MIN_SNR_DB")
    ap.add_argument("--bank-min-snr", type=float, default=15.0, help="SV_BANK_STORE_MIN_SNR_DB")
    ap.add_argument("--bank-novelty", default="0.85", help="SV_BANK_NOVELTY (list)")
    ap.add_argument("--bank-topk", type=int, default=3, help="SV_BANK_TOPK")
    ap.add_argument("--bank-weight", default="0.5,1.0", help="SV_BANK_WEIGHT (list)")
    ap.add_argument("--multi-enroll", action="store_true",
                    help="also test enrollment in two places (two sessions' voiceprints averaged)")
    ap.add_argument("--cross-session", action="store_true",
                    help="also score each verification against the voiceprints of the other sessions")
    ap.add_argument("--enroll-min-sim", type=float, default=0.0,
                    help="drop enrollment samples less similar than this to the other samples (0 = keep all)")
    a = ap.parse_args()
    a.csv = sorted({p for c in a.csv for p in glob.glob(os.path.expanduser(c))})
    if not a.csv:
        raise SystemExit("no _results.csv found: check the --csv path")
    for c in a.csv:
        base = os.path.basename(c).replace("_results.csv", "")
        n_wav = len(glob.glob(os.path.join(os.path.dirname(c), base + "_audio", "*.wav"))) + \
            len(glob.glob(os.path.join(os.path.dirname(c), base + "_*.wav")))
        print("%s: %d .wav found (in %s_audio/ or next to the csv)" % (os.path.basename(c), n_wav, base))
    emb = Embedder(os.path.expanduser(a.run_dir), speech=a.speech_only)
    print("window:", "speech frames only" if a.speech_only else "whole 1.6 s", "| gain %+.0f dB" % a.gain_db)
    if a.denoise:
        print("noise suppression: spectral subtraction (alpha 2.0, floor 0.05)")
    prior = dict(prior_s=a.prior_s, alpha=a.dn_alpha, beta=a.dn_floor) if a.denoise_prior else None
    if prior:
        print("pre-wake noise subtraction: first %.2f s, alpha %.1f, floor %.2f" % (a.prior_s, a.dn_alpha, a.dn_floor))
    ths = [float(v) for v in a.thresholds.split(",")]
    trials = run(a, DumpEmbedder(emb, a.gain_db, a.test_noise, a.test_snr, a.denoise, prior,
                                      a.rel_floor))
    report(trials, ths)
    if a.by_loc:
        report_by_loc(trials, a.loc_thr)
    if a.by_level:
        report_level(trials)
    if a.min_snr:
        report_gate(trials, ths, [-99.0] + [float(v) for v in a.min_snr.split(",")])


if __name__ == "__main__":
    _ = speech_only       # imported for the Embedder's speech-only mode
    main()
