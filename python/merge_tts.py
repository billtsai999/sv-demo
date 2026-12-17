"""
Merge prep_tts.py outputs of DIFFERENT phrases (e.g. two different wake words) so that the same synthetic voice is ONE
speaker class. merge_sets.py would give every file its own speaker ids: the same Piper voice saying two phrases
would become two "people", and the model would learn to tell the phrases apart instead of the voices.

The voice of each class is read from the "digital:<voice>/<file>.wav" paths that prep_tts.py stores.

    python merge_tts.py --out features_tts_all/train.npz features_tts/train.npz features_tts_nordic/train.npz
then use features_tts_all/train.npz in merge_sets.py instead of the separate files.
"""
import argparse
import os

import numpy as np


def voice_names(d):
    """label -> voice folder name, from the digital paths of that label"""
    names = {}
    for lab, p in zip(d["spk"], d["paths"]):
        p = str(p)
        if p.startswith("digital:"):
            names.setdefault(int(lab), p.split(":", 1)[1].replace("\\", "/").split("/")[0])
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    vid, feats, offs, spk, paths = {}, [], [np.zeros(1, np.int64)], [], []
    base = 0
    for f in a.inputs:
        d = np.load(os.path.expanduser(f))
        lab, pth = d["spk"], d["paths"]                    # read every array ONCE (npz members load on access)
        F, o = d["feats"], d["offsets"].astype(np.int64)
        names = voice_names({"spk": lab, "paths": pth})
        missing = set(np.unique(lab).tolist()) - set(names)
        if missing:
            raise SystemExit("%s: %d classes without digital clips (voice unknown)" % (f, len(missing)))
        remap = {l: vid.setdefault(v, len(vid)) for l, v in sorted(names.items())}
        spk.append(np.array([remap[int(l)] for l in lab], np.int32))
        feats.append(F)
        offs.append(o[1:] - o[0] + base)
        base += int(o[-1] - o[0])
        paths.append(pth)
        print("  %-40s %6d examples  %4d voices" % (f, len(lab), len(names)))
        del d
    spk = np.concatenate(spk)
    out = os.path.expanduser(a.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    np.savez(out, feats=np.concatenate(feats), offsets=np.concatenate(offs), spk=spk, paths=np.concatenate(paths))
    print("%d examples, %d voices (same voice = same class across phrases) -> %s" % (len(spk), len(vid), out))


if __name__ == "__main__":
    main()
