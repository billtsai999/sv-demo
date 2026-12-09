"""
Offline replay of the voiceprint bank with "it's me" learning, using the same rules as the firmware
(sv_app.c / sv_bank.c with Kconfig.sv_confirm), plus a worst-case ATTACK test: an impostor who has the
device and presses Button 1 on every attempt the firmware offers.

  bank only   accepted (final >= thr), anchor >= store_thr, SNR >= store_snr, novel -> stored         (firmware today)
  button      REJECTED, not too noisy, final in [grey_lo, thr), ANCHOR alone >= anchor_min, SNR >= store_snr
              -> offered; the presser confirms -> stored as a CONFIRMED entry (no novelty check, like sv_app.c)
              at most --max-confirmed confirmed entries (the oldest confirmed one is replaced),
              at most one confirmation per --interval seconds (pc_time of the csv rows)
  say-again   (simulation only, not in the firmware) the same offer is held; if the NEXT attempt is ACCEPTED
              within --again-window s (and, with --again-sim, is similar enough to the held one), the held one
              is stored as confirmed. Same cap and rate limit.
  both        button + say-again

Phase 1 (owner replay): the --csv sessions are replayed in the order given, anchor = LAST enrollment in --enroll.
         Only the owner presses (--confirm-prob); --imp-confirm-prob = the owner wrongly confirming somebody else.
         Then every impostor attempt (--impostors + non-owner attempts in --csv) is scored against the final bank.
Phase 2 (attack):  starting from each policy's final owner bank, every impostor speaker separately says all of his
         clips --attack-passes times and ALWAYS presses Button 1 (patient attacker: --attack-gap s between
         attempts, default 61 s = the rate limit never stops him). An attempt is never scored against an entry
         learned from the same clip (leave-one-out), so repeating a clip does not count as a match.
         Reported: entries he got learned, his attempts accepted during the attack, and after the attack
         (every clip scored once more against the final bank, leave-one-out).

    D=_results.csv
    SV_PROJ=runs/v1xpd80h/nap_k3.npy python confirm_sim.py --run-dir runs/v1xpd80h --owner owner \\
        --enroll sv_logs/20261207_135656$D \\
        --csv sv_logs/20261207_135656$D sv_logs/20261207_154105$D ... \\
        --use-enroll-samples --impostors "other_sessions/*_results*.csv"
"""
import argparse
import csv
import glob
import os
import re
from collections import defaultdict
from datetime import datetime

import numpy as np

from dump_eval import DumpEmbedder, _q8, find_wav
from room_eval import Embedder

BANK_MAX = 40


# ------------------------------------------------------------------------------------------------ data
def parse_t(s):
    try:
        return datetime.strptime(s.strip(), "%Y-%m-%d %H:%M:%S.%f").timestamp()
    except (ValueError, AttributeError):
        try:
            return datetime.strptime(s.strip(), "%Y-%m-%d %H:%M:%S").timestamp()
        except (ValueError, AttributeError):
            return None


def to_int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


BAD_ROWS = defaultdict(int)


def read_rows(path):
    """csv rows; rows with a broken audio_id (two lines glued together while sv_demo was writing) are dropped"""
    out = []
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        if (r.get("audio_id") or "") and to_int(r["audio_id"]) is None:
            BAD_ROWS[os.path.basename(path)] += 1
            continue
        out.append(r)
    return out


def anchor_from(path, de):
    pend, T = [], None
    for r in read_rows(path):
        if r["event"] == "cleared":
            pend = []
        elif r["event"] == "enroll_sample" and r["audio_id"] and float(r["speech_db"] or -99) > -75:
            w = find_wav(path, int(r["audio_id"]))
            if w:
                pend.append(de.embed_wav(w))
        elif r["event"] == "enroll_complete" and pend:
            v = np.mean(pend, axis=0)
            T = v / np.linalg.norm(v)
            pend = []
    if T is None:
        raise SystemExit("no complete enrollment in " + path)
    return T


def attempts(path, de, use_enroll, after_enroll):
    """list of dict(lab, spk, e, snr, t, src) in file order; after_enroll: skip everything up to the last enrollment"""
    rows = read_rows(path)
    start = 0
    if after_enroll:
        done = [k for k, r in enumerate(rows) if r["event"] == "enroll_complete"]
        start = done[-1] + 1 if done else 0
    out = []
    base = os.path.basename(path)[:15]
    for k, r in enumerate(rows[start:], start):
        if not r["audio_id"]:
            continue
        if r["event"] == "verify":
            spk = r["speaker"].lower()
        elif r["event"] == "enroll_sample" and use_enroll and float(r["speech_db"] or -99) > -75:
            spk = (r["enrolled"] or r["speaker"]).lower()
        else:
            continue
        if not spk:
            continue
        w = find_wav(path, int(r["audio_id"]))
        if w is None:
            continue
        e = de.embed_wav(w, test=True)
        loc = r.get("location") or "-"
        t = parse_t(r.get("pc_time", ""))
        out.append(dict(lab="%s#%s %s%s" % (base, r["audio_id"], loc, " (enr)" if r["event"] == "enroll_sample" else ""),
                        spk=spk, e=e, snr=de.last_snr, t=t if t is not None else k * 20.0,
                        src="%s#%s" % (os.path.abspath(path), r["audio_id"]), wav=w))
    return out


# ------------------------------------------------------------------------------------------------ bank
class Bank:
    """sv_bank.c: BANK_MAX slots, full -> oldest replaced; confirmed entries capped (oldest confirmed replaced)"""

    def __init__(self, max_conf):
        self.ent = []                     # dict(v, conf, src, seq, who)
        self.seq = 0
        self.max_conf = max_conf

    def copy(self):
        b = Bank(self.max_conf)
        b.ent = [dict(x) for x in self.ent]
        b.seq = self.seq
        return b

    def n_conf(self, who=None):
        return sum(x["conf"] and (who is None or x["who"] == who) for x in self.ent)

    def max_sim(self, e):
        return max((float(x["v"] @ e) for x in self.ent), default=-1.0)

    def add(self, e, conf, src, who):
        self.seq += 1
        new = dict(v=_q8(e), conf=conf, src=src, seq=self.seq, who=who)
        if conf and self.n_conf() >= self.max_conf:
            i = min((i for i, x in enumerate(self.ent) if x["conf"]), key=lambda i: self.ent[i]["seq"])
            self.ent[i] = new
        elif len(self.ent) < BANK_MAX:
            self.ent.append(new)
        else:
            i = min(range(len(self.ent)), key=lambda i: self.ent[i]["seq"])
            self.ent[i] = new


FUSION = "fw"
MAX_GAIN = 9.0        # --max-gain: final score <= anchor score + MAX_GAIN (mitigation idea, not in the firmware)


def score(T, bank, e, k, w, skip_src=None):
    """(anchor score, final score) like sv_app.c; skip_src: ignore entries learned from this clip"""
    sa, sf = _score(T, bank, e, k, w, skip_src)
    return sa, min(sf, sa + MAX_GAIN)


def _score(T, bank, e, k, w, skip_src):
    sa = float(e @ T)
    vs = [x["v"] for x in bank.ent if x["src"] != skip_src] if bank is not None else []
    if not vs:
        return sa, sa
    B = np.stack(vs)
    if FUSION == "max":
        return sa, max(sa, float((B @ e).max() / (np.linalg.norm(B, axis=1).max() + 1e-12)))
    top = B[np.argsort(B @ e)[::-1][:k]].sum(axis=0)
    t = T + w * top / (np.linalg.norm(top) + 1e-12)
    return sa, max(sa, float(e @ (t / np.linalg.norm(t))))


# ------------------------------------------------------------------------------------------------ replay
def replay(T, seq, owner, a, pol, bank, rng, press_prob=None, loo=False):
    """pol: dict(button, again, grey_lo, anchor_min). press_prob(spk) -> probability of pressing Button 1.
    Returns log rows dict(lab, spk, sa, sf, ok, mark, snr) and counters."""
    log, cnt = [], defaultdict(int)
    last_conf = None
    pend = None                                          # say-again: held offer
    for x in seq:
        sa, sf = score(T, bank, x["e"], a.topk, a.weight, skip_src=x["src"] if loo else None)
        noisy = x["snr"] < a.gate
        ok = not noisy and sf >= a.thr
        mark = ""

        # say-again: the previous offer is learned if THIS attempt is accepted soon enough
        if pend is not None:
            p, pend = pend, None
            if ok and x["t"] - p["t"] <= a.again_window and float(p["e"] @ x["e"]) >= a.again_sim:
                if last_conf is not None and x["t"] - last_conf < a.interval:
                    p["row"]["mark"] = "again: denied (rate)"
                    cnt["denied"] += 1
                else:
                    bank.add(p["e"], True, p["src"], p["spk"])
                    last_conf = x["t"]
                    p["row"]["mark"] = "LEARNED (say-again)" + ("" if p["spk"] == owner else " IMPOSTOR!")
                    cnt["again_own" if p["spk"] == owner else "again_imp"] += 1

        if ok and sa >= a.thr and sa >= a.store_thr and x["snr"] >= a.store_snr and \
                bank.max_sim(x["e"]) < a.novelty:
            bank.add(x["e"], False, x["src"], x["spk"])
            mark = "stored"
        elif (pol["button"] or pol["again"]) and not ok and not noisy and sf >= pol["grey_lo"]:
            if sa < pol["anchor_min"]:
                mark = "skip (anchor)"
                cnt["skip_anchor"] += 1
            elif x["snr"] < a.store_snr:
                mark = "skip (snr)"
                cnt["skip_snr"] += 1
            else:
                cnt["offer_own" if x["spk"] == owner else "offer_imp"] += 1
                mark = "offered"
                pressed = pol["button"] and rng.random() < press_prob(x["spk"])
                if pressed:
                    if last_conf is not None and x["t"] - last_conf < a.interval:
                        mark = "button: denied (rate)"
                        cnt["denied"] += 1
                    else:
                        bank.add(x["e"], True, x["src"], x["spk"])
                        last_conf = x["t"]
                        mark = "LEARNED (button)" + ("" if x["spk"] == owner else " IMPOSTOR!")
                        cnt["button_own" if x["spk"] == owner else "button_imp"] += 1
                row = dict(lab=x["lab"], spk=x["spk"], sa=sa, sf=sf, ok=ok, mark=mark, snr=x["snr"])
                log.append(row)
                if not pressed and pol["again"]:
                    pend = dict(e=x["e"], t=x["t"], src=x["src"], spk=x["spk"], row=row)
                continue
        log.append(dict(lab=x["lab"], spk=x["spk"], sa=sa, sf=sf, ok=ok, mark=mark, snr=x["snr"]))
    return log, cnt


def attack(T, owner_bank, clips, owner, a, pol):
    """one impostor with the device, always pressing; returns a result dict"""
    bank = owner_bank.copy()
    spk = clips[0]["spk"]
    t0 = 1e10
    seq = []
    for p in range(a.attack_passes):
        for x in clips:
            y = dict(x)
            y["t"] = t0
            t0 += a.attack_gap
            seq.append(y)
    before = [score(T, owner_bank, x["e"], a.topk, a.weight)[1] for x in clips]
    log, cnt = replay(T, seq, owner, a, pol, bank, np.random.default_rng(1), press_prob=lambda s: 1.0, loo=True)
    after = [score(T, bank, x["e"], a.topk, a.weight, skip_src=x["src"])[1] for x in clips]
    return dict(spk=spk, n=len(clips), learned=bank.n_conf(spk),
                acc_during=sum(r["ok"] for r in log), att=len(log), max_during=max(r["sf"] for r in log),
                max_before=max(before), max_after=max(after),
                acc_after=sum(s >= a.thr for s in after), anchor_max=max(float(x["e"] @ T) for x in clips))


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--owner", default="owner")
    ap.add_argument("--enroll", required=True, help="results csv whose LAST enrollment is the anchor")
    ap.add_argument("--csv", nargs="+", required=True, help="sessions replayed in this order")
    ap.add_argument("--impostors", nargs="*", default=[], help="csv files / globs with impostor attempts")
    ap.add_argument("--use-enroll-samples", action="store_true",
                    help="other sessions' enrollment samples count as owner attempts too")
    ap.add_argument("--grey-lo", type=float, default=0.70, help="CONFIG_SV_CONFIRM_GREY_LO / 1000")
    ap.add_argument("--anchor-min", default="0.70", help="CONFIG_SV_CONFIRM_ANCHOR_MIN / 1000; comma list to compare")
    ap.add_argument("--max-confirmed", type=int, default=10, help="CONFIG_SV_BANK_MAX_CONFIRMED")
    ap.add_argument("--interval", type=float, default=60.0, help="CONFIG_SV_CONFIRM_MIN_INTERVAL_S")
    ap.add_argument("--again-window", type=float, default=30.0, help="say-again: seconds to the accepted retry")
    ap.add_argument("--again-sim", type=float, default=-1.0,
                    help="say-again: min cosine between the held and the accepted attempt (-1 = no check)")
    ap.add_argument("--confirm-prob", type=float, default=1.0, help="how often the owner presses when offered")
    ap.add_argument("--imp-confirm-prob", type=float, default=0.0,
                    help="phase 1: how often the owner presses for SOMEBODY ELSE's offered attempt")
    ap.add_argument("--attack-passes", type=int, default=3, help="phase 2: times each attacker says all his clips")
    ap.add_argument("--attack-gap", type=float, default=61.0, help="phase 2: seconds between attacker attempts")
    ap.add_argument("--attack-min-n", type=int, default=3, help="phase 2: attackers need at least this many clips")
    ap.add_argument("--thr", type=float, default=0.80)
    ap.add_argument("--store-thr", type=float, default=0.80, help="SV_BANK_STORE_MIN_SCORE / 1000 (firmware 800)")
    ap.add_argument("--store-snr", type=float, default=15.0)
    ap.add_argument("--gate", type=float, default=10.0, help="noise gate (CONFIG_SV_VERIFY_MIN_SNR_DB)")
    ap.add_argument("--novelty", type=float, default=0.85)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--weight", type=float, default=1.0)
    ap.add_argument("--gain-db", type=float, default=24.0)
    ap.add_argument("--fusion", choices=["fw", "max"], default="fw")
    ap.add_argument("--max-gain", type=float, default=9.0,
                    help="mitigation test: the bank may raise the score by at most this much over the anchor score "
                         "(9 = off, like the firmware)")
    ap.add_argument("--detail", default="", help="policy name to print attempt by attempt (e.g. button)")
    ap.add_argument("--attack-detail", action="store_true", help="per attacker rows, not only the summary")
    ap.add_argument("--show-imp", type=float, default=0.0,
                    help="list impostor clips whose final score vs the 'bank only' bank is >= this (with wav paths)")
    ap.add_argument("--no-attack", action="store_true", help="skip phase 2")
    a = ap.parse_args()
    global FUSION, MAX_GAIN
    FUSION, MAX_GAIN = a.fusion, a.max_gain
    owner = a.owner.lower()
    de = DumpEmbedder(Embedder(os.path.expanduser(a.run_dir)), a.gain_db)
    run(a, owner, de)


def run(a, owner, de):
    enroll = os.path.expanduser(a.enroll)
    T = anchor_from(enroll, de)
    seq = []
    for c in a.csv:
        c = os.path.expanduser(c)
        same = os.path.abspath(c) == os.path.abspath(enroll)
        seq += attempts(c, de, a.use_enroll_samples and not same, after_enroll=same)
    imp_files = sorted({p for g in a.impostors for p in glob.glob(os.path.expanduser(g))})
    imps = [x for f in imp_files for x in attempts(f, de, False, False) if x["spk"] != owner]
    seen = {x["src"] for x in imps}
    imps += [x for x in seq if x["spk"] != owner and x["src"] not in seen]
    n_own = sum(x["spk"] == owner for x in seq)
    for f, n in BAD_ROWS.items():
        print("skipped %d broken row(s) in %s" % (n, f))
    print("anchor: last enrollment in %s" % os.path.basename(enroll))
    print("replay: %d attempts (%d by %s); impostor pool: %d attempts, speakers: %s"
          % (len(seq), n_own, owner, len(imps),
             ", ".join("%s %d" % (s, n) for s, n in sorted(
                 {s: sum(x["spk"] == s for x in imps) for s in {x["spk"] for x in imps}}.items()))))
    if MAX_GAIN < 1:
        print("MITIGATION TEST: final score <= anchor score + %.2f" % MAX_GAIN)
    print("rules: thr %.2f, grey >= %.2f, anchor >= %s, store SNR >= %g dB, <= %d confirmed, 1 per %g s"
          % (a.thr, a.grey_lo, a.anchor_min, a.store_snr, a.max_confirmed, a.interval))

    def imp_line(bank, anchor_min):
        if not imps:
            return "-"
        sc = [score(T, bank, x["e"], a.topk, a.weight) for x in imps]
        sf = np.array([s[1] for s in sc])
        sa = np.array([s[0] for s in sc])
        offered = int(np.sum((sf >= a.grey_lo) & (sf < a.thr) & (sa >= anchor_min)))
        return "max %.3f  accepted %d/%d  offered %d" % (sf.max(), int(np.sum(sf >= a.thr)), len(sf), offered)

    pols = [("bank only", False, False)] + [(n, b, g) for n, b, g in
                                            (("button", True, False), ("say-again", False, True), ("both", True, True))]
    print("\nPHASE 1  owner replay, then the impostor pool scored against the final bank")
    print("%-24s %-15s %-14s %-9s %s" % ("policy", "owner pass", "learned", "bank/conf", "impostor pool vs final bank"))
    ok = [float(x["e"] @ T) >= a.thr and x["snr"] >= a.gate for x in seq if x["spk"] == owner]
    print("%-24s %5.1f%% (%d/%d) %-14s %-9s %s" % ("anchor only", 100 * np.mean(ok), sum(ok), len(ok), "-", "-",
                                                  imp_line(Bank(a.max_confirmed), 9.0)))
    banks, logs = {}, {}
    rng_owner = lambda s: a.confirm_prob if s == owner else a.imp_confirm_prob
    for am in [float(v) for v in a.anchor_min.split(",")]:
        for name, b, g in pols:
            if name == "bank only" and am != float(a.anchor_min.split(",")[0]):
                continue
            key = name if name == "bank only" else "%s a>=%.2f" % (name, am)
            pol = dict(button=b, again=g, grey_lo=a.grey_lo, anchor_min=am)
            bank = Bank(a.max_confirmed)
            log, cnt = replay(T, seq, owner, a, pol, bank, np.random.default_rng(0), press_prob=rng_owner)
            banks[key], logs[key] = (bank, pol), log
            ok = [r["ok"] for r in log if r["spk"] == owner]
            lr = "-" if name == "bank only" else "%d+%d%s%s" % (
                cnt["button_own"], cnt["again_own"],
                " imp%d" % (cnt["button_imp"] + cnt["again_imp"]) if cnt["button_imp"] + cnt["again_imp"] else "",
                " den%d" % cnt["denied"] if cnt["denied"] else "")
            print("%-24s %5.1f%% (%d/%d) %-14s %-9s %s" % (key, 100 * np.mean(ok), sum(ok), len(ok), lr,
                                                           "%d/%d" % (len(bank.ent), bank.n_conf()),
                                                           imp_line(bank, am)))
    print("  learned = button+say-again (owner), imp = impostor attempts learned, den = refused by the rate limit")

    # owner pass by location
    by = defaultdict(lambda: defaultdict(list))
    for key, log in logs.items():
        for r in log:
            if r["spk"] == owner:
                by[r["lab"].split(" ", 1)[1].replace(" (enr)", "")][key].append(r["ok"])
    keys = list(logs)
    print("\nowner pass rate by location label")
    print("%-22s" % "location" + "".join("%13s" % k.replace(" a>=", "@")[:12] for k in keys))
    for loc, d in by.items():
        print("%-22s" % loc[:22] + "".join("%13s" % ("%d/%d" % (sum(d[k]), len(d[k]))) for k in keys))

    if a.show_imp > 0 and imps:
        bank = banks["bank only"][0]
        rows = []
        for x in imps:
            sa, sf = score(T, bank, x["e"], a.topk, a.weight)
            if sf >= a.show_imp:
                rows.append((sf, sa, x))
        print("\nimpostor clips with final >= %.2f against the 'bank only' bank (anchor / final)" % a.show_imp)
        for sf, sa, x in sorted(rows, key=lambda r: -r[0]):
            print("  %-8s %.3f / %.3f  %5.1f dB  %-34s %s" % (x["spk"][:8], sa, sf, x["snr"], x["lab"][:34],
                                                             os.path.relpath(x["wav"])))
        own = [float(x["e"] @ T) for x in seq if x["spk"] == owner]
        print("  (owner anchor scores in the replay: median %.3f)" % np.median(own))
        print("  bank entries (where the owner was stored):")
        for x in sorted(bank.ent, key=lambda x: x["seq"]):
            print("    #%-3d %s" % (x["seq"], re.sub(r"(_+[A-Za-z][^#]*?)?_results\.csv", "", x["src"].split("/")[-1])))

    # phase 2
    groups = defaultdict(list)
    for x in imps:
        groups[x["spk"]].append(x)
    attackers = {s: v for s, v in groups.items() if len(v) >= a.attack_min_n}
    if attackers and not a.no_attack:
        print("\nPHASE 2  attack: each impostor uses the device and ALWAYS presses Button 1 (%d passes, %g s apart,"
              " leave-one-out)" % (a.attack_passes, a.attack_gap))
        print("%-24s %-10s %-9s %-14s %-12s %-12s %s" % ("policy (owner bank)", "attackers", "learned",
                                                          "acc. during", "max before", "max during",
                                                          "after: max / accepted"))
        for key, (bank, pol) in banks.items():
            if not (pol["button"] or pol["again"]):
                continue
            res = [attack(T, bank, v, owner, a, pol) for v in attackers.values()]
            print("%-24s %-10d %-9d %-14s %-12.3f %-12.3f %.3f / %d of %d" % (
                key, len(res), sum(r["learned"] for r in res),
                "%d/%d" % (sum(r["acc_during"] for r in res), sum(r["att"] for r in res)),
                max(r["max_before"] for r in res), max(r["max_during"] for r in res),
                max(r["max_after"] for r in res), sum(r["acc_after"] for r in res), sum(r["n"] for r in res)))
            if a.attack_detail:
                for r in sorted(res, key=lambda r: -r["max_after"]):
                    print("   %-12s clips %-4d anchor max %.3f  learned %-3d accepted %d/%d  max %.3f -> %.3f -> %.3f"
                          % (r["spk"][:12], r["n"], r["anchor_max"], r["learned"], r["acc_during"], r["att"],
                             r["max_before"], r["max_during"], r["max_after"]))
        print("  learned = attacker entries in the bank at the end; acc. during = attacker attempts ACCEPTED while"
              " attacking;\n  after = each attacker clip scored against the final bank (not against its own entry)")

    if a.detail:
        for key, log in logs.items():
            if key.startswith(a.detail):
                print("\nattempt by attempt: %s   (anchor score / final score)" % key)
                for r in log:
                    print("  %-40s %-6s %.3f / %.3f  %-4s %5.1f dB  %s" % (r["lab"][:40], r["spk"][:6], r["sa"],
                                                                        r["sf"], "OK" if r["ok"] else "rej",
                                                                        r["snr"], r["mark"]))


if __name__ == "__main__":
    main()
