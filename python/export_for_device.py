"""Export what the board needs: quantization and feature parameters, and test vectors.
 - NPU test vectors: int8 input (both layouts) + the int8 output TFLite gives on the PC
 - front-end test vectors: 16 kHz int16 audio -> expected log-mel -> expected int8 input -> expected output (end to end)
Usage: python export_for_device.py --run-dir runs/<run>"""
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import argparse, glob, json
import numpy as np
import tensorflow as tf
import frontend as fe
import real_eval as R
import train_sv as T

SR = fe.CFG["sr"]

def fl(v):
    s = f"{float(v):.9g}"
    if not any(c in s for c in ".en"):      # integers need ".0": "0f" is not a valid C float constant
        s += ".0"
    return s + "f"

def carr(name, ctype, arr2d):
    rows = ",\n".join("  {" + ",".join(str(int(v)) if ctype != "float" else fl(v) for v in r.reshape(-1)) + "}"
                      for r in arr2d)
    return f"static const {ctype} {name}[{len(arr2d)}][{arr2d[0].size}] = {{\n{rows}\n}};\n"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--root", default=os.path.expanduser("real"))
    ap.add_argument("--frames", type=int, default=160)
    ap.add_argument("--per-person", type=int, default=2, help="test-vector clips per person")
    ap.add_argument("--header-count", type=int, default=4, help="NPU test vectors written to the header")
    ap.add_argument("--fe-count", type=int, default=1, help="front-end test vectors written to the header (about 84 KB each)")
    ap.add_argument("--merge-gap", type=float, default=0.35)
    a = ap.parse_args()
    run = os.path.expanduser(a.run_dir); L = a.frames
    out = os.path.join(run, "device_export"); os.makedirs(out, exist_ok=True)
    scale = json.load(open(os.path.join(run, "norm.json")))["scale"]
    tfl = glob.glob(os.path.join(run, "*_int8.tflite"))[0]
    it = tf.lite.Interpreter(model_path=tfl); it.allocate_tensors()
    i_d, o_d = it.get_input_details()[0], it.get_output_details()[0]
    si, zi = i_d["quantization"]; so, zo = o_d["quantization"]
    print(f"model: {tfl}")
    print(f"input  shape {tuple(i_d['shape'])} {np.dtype(i_d['dtype']).name}  scale={si:.8g}  zero_point={zi}")
    print(f"output shape {tuple(o_d['shape'])} {np.dtype(o_d['dtype']).name}  scale={so:.8g}  zero_point={zo}")
    print(f"front end: {json.dumps(fe.CFG)}")
    print(f"normalization: per window ({L} frames) each mel band minus its time mean (CMN), divided by {scale:.6f}")

    def run_q(xq_mt):                       # xq_mt: (40, L) int8, mel first (TFLite layout)
        it.set_tensor(i_d["index"], xq_mt[None, :, :, None]); it.invoke()
        return it.get_tensor(o_d["index"])[0].copy()

    W = (L - 1) * 160 + 400
    items = []                              # (person, raw window waveform)
    for person in sorted(os.listdir(a.root)):
        pdir = os.path.join(a.root, person)
        if not os.path.isdir(pdir): continue
        cnt = 0
        for sess in sorted(os.listdir(pdir)):
            for f in sorted(glob.glob(os.path.join(pdir, sess, "*.wav"))):
                x = fe.load_audio(f, SR)
                segs, _ = R.segment(x, 10.0, a.merge_gap, 0.4, 3.0, 0.15)
                for s, b in segs:
                    if cnt >= a.per_person: break
                    c = (s + b) // 2; st = int(np.clip(c - W // 2, 0, max(0, len(x) - W)))
                    items.append((person, x[st:st + W])); cnt += 1
    names = sorted({p for p, _ in items}); lab = np.array([names.index(p) for p, _ in items], np.int32)
    # always go through int16 first, like the PDM samples on the device
    pcm = [np.clip(np.round(w * 32768), -32768, 32767).astype(np.int16) for _, w in items]
    lm = [fe.logmel(p.astype(np.float32) / 32768.0) for p in pcm]          # (L, 40) time first
    xn = [T.normalize(m, scale) for m in lm]                                # (L, 40)
    xq_tm = [np.clip(np.round(v / si + zi), -128, 127).astype(np.int8) for v in xn]  # (L, 40) time first
    xq_mt = [q.T.copy() for q in xq_tm]                                     # (40, L) mel first
    yq = np.stack([run_q(q) for q in xq_mt]); yf = (yq.astype(np.float32) - zo) * so

    np.save(os.path.join(out, "test_pcm_i16.npy"), np.stack(pcm))
    np.save(os.path.join(out, "test_logmel_f32_timemajor.npy"), np.stack(lm))
    np.save(os.path.join(out, "test_inputs_i8_timemajor.npy"), np.stack(xq_tm))
    np.save(os.path.join(out, "test_inputs_i8_melmajor.npy"), np.stack(xq_mt))
    np.save(os.path.join(out, "test_expected_i8.npy"), yq)
    np.save(os.path.join(out, "test_expected_f32.npy"), yf)
    np.save(os.path.join(out, "test_labels.npy"), lab)
    json.dump(names, open(os.path.join(out, "test_label_names.json"), "w"), ensure_ascii=False)

    K = min(a.header_count, len(yq)); F = min(a.fe_count, len(yq))
    with open(os.path.join(out, "sv_test_vectors.h"), "w") as h:
        h.write("/* Generated: speaker-verification model test vectors.\n"
                " * sv_test_in_tm : int8 input, layout [time 160][mel 40] (each 40 consecutive values are one frame)\n"
                " * sv_test_in_mm : int8 input, layout [mel 40][time 160] (original TFLite NHWC layout)\n"
                " * Both are given: the one for which the Axon output matches sv_test_out is the right layout.\n"
                " * sv_fe_*      : front-end test vectors, pcm -> logmel (no CMN, time first) -> in_tm -> out\n */\n")
        h.write("#pragma once\n#include <stdint.h>\n")
        h.write(f"#define SV_MELS 40\n#define SV_FRAMES {L}\n#define SV_EMB {yq.shape[1]}\n")
        h.write(f"#define SV_IN_SCALE {si:.10g}f\n#define SV_IN_ZP {zi}\n#define SV_OUT_SCALE {so:.10g}f\n#define SV_OUT_ZP {zo}\n")
        h.write(f"#define SV_NORM_SCALE {scale:.8g}f\n#define SV_TEST_COUNT {K}\n#define SV_FE_COUNT {F}\n#define SV_FE_PCM_LEN {W}\n")
        h.write(carr("sv_test_in_tm", "int8_t", xq_tm[:K]))
        h.write(carr("sv_test_in_mm", "int8_t", xq_mt[:K]))
        h.write(carr("sv_test_out", "int8_t", list(yq[:K])))
        win = int(fe.CFG["sr"] * fe.CFG["win_ms"] / 1000)
        h.write(f"#define SV_WIN {win}\n#define SV_HOP {int(fe.CFG['sr'] * fe.CFG['step_ms'] / 1000)}\n"
                f"#define SV_NFFT {fe.CFG['n_fft']}\n#define SV_LOG_EPS {fe.CFG['eps']}f\n")
        h.write("/* Front-end constants: the same window (numpy.hanning, symmetric) and mel filters [40][n_fft/2+1] as in training */\n")
        h.write(carr("sv_hann", "float", [np.hanning(win).astype(np.float32)]))
        h.write(carr("sv_mel_fb", "float", list(fe.mel_filterbank())))
        if F:
            h.write(carr("sv_fe_pcm", "int16_t", pcm[:F]))
            h.write(carr("sv_fe_logmel", "float", lm[:F]))
            h.write(carr("sv_fe_in_tm", "int8_t", xq_tm[:F]))
            h.write(carr("sv_fe_out", "int8_t", list(yq[:F])))
    E = yf / (np.linalg.norm(yf, axis=1, keepdims=True) + 1e-9); S = E @ E.T
    same = [S[i, j] for i in range(len(E)) for j in range(i + 1, len(E)) if lab[i] == lab[j]]
    diff = [S[i, j] for i in range(len(E)) for j in range(i + 1, len(E)) if lab[i] != lab[j]]
    print(f"\nwrote {len(yq)} test vectors to {out}  (header: NPU {K}, front end {F}, "
          f"{os.path.getsize(os.path.join(out, 'sv_test_vectors.h'))/1024:.0f} KB of text)")
    if same and diff:
        print(f"self check (int8 on the PC): same person mean cosine {np.mean(same):.3f}  /  different people {np.mean(diff):.3f}")

if __name__ == "__main__":
    main()
