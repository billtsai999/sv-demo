"""Train the speaker-embedding model (xResNet style, Axon friendly) with AAM-softmax,
evaluate the EER, export an int8 TFLite model and measure the EER after quantization.
Noise augmentation (--noise-dir, from prep_noise.py): noise is added to the log-mel in the energy domain,
and a noisy test set is evaluated too (noise from files not used in training).
Also: --music-dir / --babble-dir (from prep_noise.py too; babble = 3 to 7 voices added together),
--rir-dir (from prep_rir.py): convolution over time in the energy domain simulates the reverberation tail (fixed colouration is removed by CMN).
--eval-only: no training, run the same (noisy) evaluation on an existing run, to compare models."""
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import argparse, json, math, time
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

N_MELS = 40
EMB_DIM = 128
# (stem channels, [(residual block channels, stride), ...])
VARIANTS = {
    "v1": (16, [(16, 1), (32, 2), (64, 2), (128, 1)]),
    "v2": (16, [(32, 2), (64, 2), (128, 1)]),
    "v3": (8,  [(16, 2), (32, 2), (64, 1), (128, 1)]),
    "v1d": (16, [(16, 1), (32, 2), (64, 2), (128, 1), (128, 1)]),   # one more late block than v1
    "v1w": (24, [(24, 1), (48, 2), (96, 2), (192, 1)]),             # about 1.5x the channels (int8 about 730 KB)
    "v1x": (32, [(32, 1), (64, 2), (128, 2), (256, 1)]),            # 2x the channels (int8 about 1.27 MB)
}

# ---------------------------------------------------------------- data
def load_split(feat_dir, split):
    d = np.load(os.path.join(feat_dir, f"{split}.npz"))
    return d["feats"], d["offsets"], d["spk"]

def get_crop(feats, offs, i, L, rng=None):
    """L frames of clip i; rng=None takes the middle, otherwise a random position; short clips are looped."""
    a, b = int(offs[i]), int(offs[i + 1])
    n = b - a
    if n >= L:
        s = (n - L) // 2 if rng is None else int(rng.integers(0, n - L + 1))
        x = feats[a + s:a + s + L]
    else:
        x = np.tile(feats[a:b], (-(-L // n), 1))[:L]
    return x.astype(np.float32)

CMN_MODE = "all"            # "all": mean over the window; "speech": mean over the louder half of the frames (speech), see cmn_mean()

def cmn_mean(x):
    """Per-band mean for CMN. speech mode: only frames whose mean log energy >= the median (the speech half of the window);
    silence/background frames are left out, so a fixed colouration of the speech only (placement, desk, distance) cancels fully. The board must do the same."""
    if CMN_MODE == "speech":
        e = x.mean(axis=1)
        sel = e >= np.median(e)
        return x[sel].mean(axis=0, keepdims=True)
    return x.mean(axis=0, keepdims=True)

def normalize(x, scale):
    """Subtract each clip's own per-mel-band mean (CMN), then divide by a global constant. x: (L, 40)"""
    return (x - cmn_mean(x)) / scale

def spec_aug(x, rng):
    x = x.copy()
    if rng.random() < 0.5:
        w = int(rng.integers(1, 5)); f0 = int(rng.integers(0, N_MELS - w))
        x[:, f0:f0 + w] = 0.0
    if rng.random() < 0.5:
        w = int(rng.integers(1, 21)); t0 = int(rng.integers(0, max(1, len(x) - w)))
        x[t0:t0 + w, :] = 0.0
    return x

# ---------------------------------------------------------------- noise augmentation (feature domain)
def load_noise(noise_dir, split):
    """noise_dir: one folder, or several separated by commas (e.g. MUSAN + the same files recorded by the board's
    DMIC); they are pooled. Listing a folder twice doubles its share."""
    parts = [os.path.expanduser(p.strip()) for p in str(noise_dir).split(",") if p.strip()]
    feats, offs, base = [], [np.zeros(1, np.int64)], 0
    for d in parts:
        p = os.path.join(d, f"{split}.npz")
        if not os.path.exists(p):
            return None
        z = np.load(p)
        F, O = z["feats"], z["offsets"].astype(np.int64)
        feats.append(F)
        offs.append(O[1:] + base)
        base += len(F)
    if not feats:
        return None
    if len(feats) == 1:
        return feats[0], np.concatenate(offs)
    return np.concatenate(feats), np.concatenate(offs)

def noise_crop(noise, L, rng):
    nf, no = noise
    return get_crop(nf, no, int(rng.integers(0, len(no) - 1)), L, rng)

def add_noise(x, n, snr_db):
    """x, n: log-mel (natural log of mel energy). Added in the energy domain: mean speech energy / mean noise energy = snr_db."""
    ps = np.exp(x.astype(np.float64))
    pn = np.exp(n.astype(np.float64))
    g = ps.mean() / (pn.mean() * 10.0 ** (snr_db / 10.0))
    return np.log(ps + g * pn).astype(np.float32)

def rir_kernel(rirs, rng):
    hf, ho = rirs
    i = int(rng.integers(0, len(ho) - 1))
    return hf[int(ho[i]):int(ho[i + 1])]

def add_reverb(x, H):
    """x: log-mel (L, 40); H: (K, 40) per-frame band energy of an RIR. Convolution over time in the energy domain (approximate reverberation tail)."""
    P = np.exp(x.astype(np.float64))
    n = len(P) + len(H) - 1
    nfft = 1 << (n - 1).bit_length()
    Y = np.fft.irfft(np.fft.rfft(P, nfft, axis=0) * np.fft.rfft(H.astype(np.float64), nfft, axis=0), nfft, axis=0)
    return np.log(np.maximum(Y[:len(P)], 1e-12)).astype(np.float32)

def babble_crop(speech, L, rng):
    """Add 3 to 7 different voices (energy domain) to simulate background chatter."""
    k = int(rng.integers(3, 8))
    P = sum(np.exp(noise_crop(speech, L, rng).astype(np.float64)) for _ in range(k))
    return np.log(P).astype(np.float32)

def eq_curve(rng, eq_db):
    """Random smooth frequency response (40 mel bands, natural-log units): overall tilt + one peak or dip, simulating placement, desk, distance
    and speaking direction (up to about 10 dB between places was measured)."""
    b = np.arange(N_MELS, dtype=np.float64)
    tilt = rng.uniform(-eq_db, eq_db) * (b / (N_MELS - 1) - 0.5)
    c, w = rng.uniform(0, N_MELS - 1), rng.uniform(3.0, 8.0)
    bump = rng.uniform(-eq_db, eq_db) * np.exp(-0.5 * ((b - c) / w) ** 2)
    return ((tilt + bump) * (np.log(10.0) / 10.0)).astype(np.float32)

def near_curve(rng, near_db):
    """Low-frequency change of close talking (40 mel bands, natural-log units): smooth shelf below about 150-450 Hz, gain +-near_db.
    Very close to the mouth the bass gets stronger (proximity effect); far away relatively weaker."""
    b = np.arange(N_MELS, dtype=np.float64)
    c, s = rng.uniform(2.0, 7.0), rng.uniform(0.8, 2.0)
    g = rng.uniform(-near_db, near_db)
    return (g / (1.0 + np.exp((b - c) / s)) * (np.log(10.0) / 10.0)).astype(np.float32)

def add_pops(x, rng):
    """1-2 short low-frequency bursts (30-80 ms) simulating plosive pops of close talking; level -10..+3 dB relative to the clip's strongest low-band energy."""
    P = np.exp(x.astype(np.float64))
    L = len(P)
    b = np.arange(N_MELS, dtype=np.float64)
    ref = float(P[:, :12].sum(axis=1).max()) / 12.0
    for _ in range(int(rng.integers(1, 3))):
        d = int(rng.integers(3, 9))
        t = int(rng.integers(0, max(1, L - d)))
        shape = np.exp(-b / rng.uniform(2.0, 5.0))
        env = np.exp(-np.arange(d) / max(1.0, d / 3.0))
        amp = ref * 10 ** (rng.uniform(-10.0, 3.0) / 10.0)
        P[t:t + d] += amp * env[:, None] * shape[None, :]
    return np.log(np.maximum(P, 1e-12)).astype(np.float32)

class Augment:
    """Training augmentation: colouration (probability p_eq) and reverberation (p_rvb), then with probability p_noise one background (noise/music/babble).
    Colouration comes before the background: when only the speech is coloured and the background is not, CMN cannot fully cancel it - exactly the situation on the board."""
    def __init__(self, rirs=None, p_rvb=0.0, sets=None, weights=None, snrs=None, p_noise=0.0, p_eq=0.0, eq_db=8.0,
                 p_near=0.0, near_db=10.0, p_pop=0.5):
        self.p_eq, self.eq_db = p_eq, eq_db
        self.p_near, self.near_db, self.p_pop = p_near, near_db, p_pop
        self.rirs, self.p_rvb = rirs, p_rvb
        self.sets = {k: v for k, v in (sets or {}).items() if v is not None}
        w = {k: (weights or {}).get(k, 0.0) for k in self.sets}
        tot = sum(w.values())
        self.kinds = [k for k in self.sets if w[k] > 0]
        self.probs = np.array([w[k] / tot for k in self.kinds]) if tot > 0 else None
        self.snrs, self.p_noise = snrs or {}, p_noise

    def __call__(self, x, L, rng):
        if self.p_eq > 0 and rng.random() < self.p_eq:
            x = x + eq_curve(rng, self.eq_db)[None, :]
        near = self.p_near > 0 and rng.random() < self.p_near
        if near:                                   # close talking: low shelf, sometimes pops, no reverberation (direct sound dominates)
            x = x + near_curve(rng, self.near_db)[None, :]
            if rng.random() < self.p_pop:
                x = add_pops(x, rng)
        if not near and self.rirs is not None and rng.random() < self.p_rvb:
            x = add_reverb(x, rir_kernel(self.rirs, rng))
        if self.kinds and rng.random() < self.p_noise:
            kind = self.kinds[int(rng.choice(len(self.kinds), p=self.probs))]
            src = self.sets[kind]
            n = babble_crop(src, L, rng) if kind == "babble" else noise_crop(src, L, rng)
            x = add_noise(x, n, rng.uniform(*self.snrs[kind]))
        return x

    def describe(self):
        parts = []
        if self.p_eq > 0:
            parts.append(f"colouration p={self.p_eq} (tilt/peak +-{self.eq_db:g} dB)")
        if self.p_near > 0:
            parts.append(f"close talking p={self.p_near} (bass +-{self.near_db:g} dB, pops {self.p_pop})")
        if self.rirs is not None:
            parts.append(f"reverberation p={self.p_rvb} ({len(self.rirs[1]) - 1} RIRs)")
        if self.kinds:
            parts.append(f"background p={self.p_noise}: " + ", ".join(
                f"{k} {p:.2f} (SNR {self.snrs[k][0]:g}..{self.snrs[k][1]:g} dB)" for k, p in zip(self.kinds, self.probs)))
        return "; ".join(parts) or "none"

def estimate_scale(feats, offs, L, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    N = len(offs) - 1
    xs = [get_crop(feats, offs, int(i), L, rng) for i in rng.integers(0, N, size=min(n, N))]
    xs = [x - cmn_mean(x) for x in xs]
    return float(np.std(np.concatenate(xs)))

def make_dataset(feats, offs, spk, L, scale, batch, aug, seed, augment=None):
    def gen():
        rng = np.random.default_rng(seed)
        N = len(spk)
        while True:
            for i in rng.permutation(N):
                x = get_crop(feats, offs, int(i), L, rng)
                if augment is not None:
                    x = augment(x, L, rng)
                x = normalize(x, scale)
                if aug:
                    x = spec_aug(x, rng)
                yield x.T[..., None].astype(np.float32), np.int32(spk[i])
    sig = (tf.TensorSpec((N_MELS, L, 1), tf.float32), tf.TensorSpec((), tf.int32))
    ds = tf.data.Dataset.from_generator(gen, output_signature=sig).batch(batch)
    return ds.map(lambda x, y: ((x, y), y)).prefetch(4)

class KDSampler:
    """distillation batches: blocks of K clips of the same voice (preferably from different conditions), so the
    batch holds same-voice pairs across near / far / places as well as different voices"""
    def __init__(self, kd_dir, K, seed, skip=""):
        import re
        z = np.load(os.path.join(kd_dir, "kd.npz"))
        self.feats, self.offs, grp, self.cond = z["feats"], z["offsets"], z["grp"], z["cond"]
        cn = [str(c) for c in z["cond_names"]]
        bad = {k for k, c in enumerate(cn) if skip and re.search(skip, c)}
        self.used = [c for k, c in enumerate(cn) if k not in bad]
        self.T = np.load(os.path.join(kd_dir, "teacher.npy")).astype(np.float32)
        assert len(self.T) == len(grp), "teacher.npy does not match kd.npz (run kd_teacher.py again)"
        self.K, self.rng = K, np.random.default_rng(seed + 99)
        by = {}
        for i, g in enumerate(grp):
            if int(self.cond[i]) not in bad:
                by.setdefault(int(g), []).append(i)
        self.groups = [np.array(v) for v in by.values() if len(v) >= K]
        self.n_clips = sum(len(v) for v in self.groups)

    def block(self):
        v = self.groups[int(self.rng.integers(len(self.groups)))]
        c = self.cond[v]
        order = []                                    # round robin over conditions -> mixed conditions
        pools = {k: list(self.rng.permutation(v[c == k])) for k in np.unique(c)}
        keys = list(self.rng.permutation(list(pools)))
        while len(order) < self.K:
            for k in keys:
                if pools[k] and len(order) < self.K:
                    order.append(int(pools[k].pop()))
        return order

def make_dataset_kd(feats, offs, spk, L, scale, batch, aug, seed, augment, kd):
    assert batch % kd.K == 0, "--batch must be a multiple of --kd-k"
    def gen():
        rng = np.random.default_rng(seed)
        N = len(spk)
        pend = []
        while True:
            for i in rng.permutation(N):
                x = get_crop(feats, offs, int(i), L, rng)
                if augment is not None:
                    x = augment(x, L, rng)
                x = normalize(x, scale)
                if aug:
                    x = spec_aug(x, rng)
                if not pend:
                    pend = kd.block()
                j = pend.pop(0)
                xk = get_crop(kd.feats, kd.offs, j, L, rng)      # the teacher saw the CLEAN clip
                if augment is not None:
                    xk = augment(xk, L, rng)
                xk = normalize(xk, scale)
                if aug:
                    xk = spec_aug(xk, rng)
                yield (x.T[..., None].astype(np.float32), np.int32(spk[i]),
                       xk.T[..., None].astype(np.float32), kd.T[j])
    D = kd.T.shape[1]
    sig = (tf.TensorSpec((N_MELS, L, 1), tf.float32), tf.TensorSpec((), tf.int32),
           tf.TensorSpec((N_MELS, L, 1), tf.float32), tf.TensorSpec((D,), tf.float32))
    ds = tf.data.Dataset.from_generator(gen, output_signature=sig).batch(batch)
    return ds.map(lambda x, y, xk, tk: ((x, y, xk, tk), y)).prefetch(4)

def eval_set(feats, offs, spk, L, scale):
    """Only clips with length >= L (no looping, to avoid artefacts); the middle L frames."""
    idx = [i for i in range(len(spk)) if offs[i + 1] - offs[i] >= L]
    X = np.stack([normalize(get_crop(feats, offs, i, L), scale).T[..., None] for i in idx])
    return X.astype(np.float32), spk[idx]

def eval_set_noisy(feats, offs, spk, L, scale, noise, snr_db, seed=123):
    """Same clips and order as eval_set, each mixed with a fixed (reproducible) noise."""
    rng = np.random.default_rng(seed)
    idx = [i for i in range(len(spk)) if offs[i + 1] - offs[i] >= L]
    X = np.stack([normalize(add_noise(get_crop(feats, offs, i, L), noise_crop(noise, L, rng), snr_db), scale).T[..., None]
                  for i in idx])
    return X.astype(np.float32), spk[idx]

def eval_set_bg(feats, offs, spk, L, scale, kind, src, snr_db, seed=777):
    """Same clips and order as eval_set, mixed with music or babble (evaluation files, not used in training)."""
    rng = np.random.default_rng(seed)
    idx = [i for i in range(len(spk)) if offs[i + 1] - offs[i] >= L]
    out = []
    for i in idx:
        n = babble_crop(src, L, rng) if kind == "babble" else noise_crop(src, L, rng)
        out.append(normalize(add_noise(get_crop(feats, offs, i, L), n, snr_db), scale).T[..., None])
    return np.stack(out).astype(np.float32), spk[idx]

def eval_set_rvb(feats, offs, spk, L, scale, rirs, noise=None, snr_db=10.0, seed=321):
    """Same clips and order as eval_set, with reverberation (evaluation rooms), optionally plus noise."""
    rng = np.random.default_rng(seed)
    idx = [i for i in range(len(spk)) if offs[i + 1] - offs[i] >= L]
    out = []
    for i in idx:
        x = add_reverb(get_crop(feats, offs, i, L), rir_kernel(rirs, rng))
        if noise is not None:
            x = add_noise(x, noise_crop(noise, L, rng), snr_db)
        out.append(normalize(x, scale).T[..., None])
    return np.stack(out).astype(np.float32), spk[idx]

# ---------------------------------------------------------------- model
def conv_bn(x, filters, k, stride=1, relu=True):
    x = layers.Conv2D(filters, k, strides=stride, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    return layers.ReLU()(x) if relu else x

def res_block(x, filters, stride):
    y = conv_bn(x, filters, 3, stride)
    y = conv_bn(y, filters, 3, 1, relu=False)
    s = x
    if stride > 1:
        s = layers.AveragePooling2D(pool_size=stride, strides=stride, padding="valid")(s)
    if stride > 1 or x.shape[-1] != filters:
        s = conv_bn(s, filters, 1, 1, relu=False)
    return layers.ReLU()(layers.Add()([y, s]))

POOL = "gap"     # set from --pool: gap | stats | freq

class StatsPool(layers.Layer):
    """mean and mean of squares over frequency and time (2 x channels); MUL + MEAN + CONCATENATION, no sqrt"""
    def call(self, x):
        return tf.concat([tf.reduce_mean(x, axis=[1, 2]), tf.reduce_mean(x * x, axis=[1, 2])], axis=-1)

class TimeMean(layers.Layer):
    """mean over time only, keeps the frequency rows: (freq x channels) features"""
    def call(self, x):
        return tf.reduce_mean(x, axis=2)

def build_backbone(variant, width, batch=None):
    stem_ch, blocks = VARIANTS[variant]
    inp = layers.Input(shape=(N_MELS, width, 1), batch_size=batch)
    x = conv_bn(inp, stem_ch, 3, stride=2)
    for ch, st in blocks:
        x = res_block(x, ch, st)
    if POOL == "stats":
        x = StatsPool(name="stats_pool")(x)
    elif POOL == "freq":
        x = TimeMean(name="time_mean")(x)
        x = layers.Flatten(name="freq_flatten")(x)
    else:
        x = layers.GlobalAveragePooling2D()(x)
    emb = layers.Dense(EMB_DIM, name="embedding")(x)
    return tf.keras.Model(inp, emb, name="backbone")

class ArcFace(layers.Layer):
    """AAM-softmax (ArcFace). The margin is a variable so it can be raised during training."""
    def __init__(self, n_classes, s=30.0, **kw):
        super().__init__(**kw)
        self.n_classes, self.s = n_classes, s

    def build(self, input_shape):
        d = input_shape[0][-1]
        self.W = self.add_weight(name="W", shape=(d, self.n_classes),
                                 initializer="glorot_uniform", trainable=True)
        self.m = self.add_weight(name="m", shape=(), initializer="zeros", trainable=False)

    def call(self, inputs):
        emb, labels = inputs
        x = tf.nn.l2_normalize(emb, axis=1)
        w = tf.nn.l2_normalize(self.W, axis=0)
        cos = tf.clip_by_value(tf.matmul(x, w), -1 + 1e-6, 1 - 1e-6)
        sin = tf.sqrt(1.0 - tf.square(cos))
        cos_m = cos * tf.cos(self.m) - sin * tf.sin(self.m)
        cos_m = tf.where(cos > tf.cos(math.pi - self.m), cos_m,
                         cos - tf.sin(math.pi - self.m) * self.m)
        onehot = tf.one_hot(tf.cast(labels, tf.int32), self.n_classes)
        return self.s * tf.where(onehot > 0, cos_m, cos)

class RKDLoss(layers.Layer):
    """relational distillation: the student's cosine matrix over the KD batch should equal the teacher's.
    Passes the logits through unchanged (so the layer stays in the graph); the loss is added with add_loss."""
    def __init__(self, weight, mode="mse", **kw):
        super().__init__(**kw)
        self.weight, self.mode = weight, mode

    def call(self, inputs):
        logits, s, t = inputs
        s = tf.nn.l2_normalize(s, axis=1)
        t = tf.nn.l2_normalize(t, axis=1)
        Ss = tf.matmul(s, s, transpose_b=True)
        St = tf.matmul(t, t, transpose_b=True)
        mask = 1.0 - tf.eye(tf.shape(Ss)[0])
        n = tf.reduce_sum(mask)
        if self.mode == "corr":            # only the ORDER / relative size of the similarities, not their scale
            ds = (Ss - tf.reduce_sum(Ss * mask) / n) * mask
            dt = (St - tf.reduce_sum(St * mask) / n) * mask
            r = tf.reduce_sum(ds * dt) / (tf.sqrt(tf.reduce_sum(ds * ds) * tf.reduce_sum(dt * dt)) + 1e-8)
            l = 1.0 - r
        else:
            l = tf.reduce_sum(tf.square(Ss - St) * mask) / n
        self.add_loss(self.weight * l)
        self.add_metric(l, name="kd")
        return logits

class MarginWarmup(tf.keras.callbacks.Callback):
    def __init__(self, layer, m_max, warm):
        super().__init__(); self.layer, self.m_max, self.warm = layer, m_max, warm
    def on_epoch_begin(self, epoch, logs=None):
        # --warmup 0: full margin from the first epoch (fine-tuning an already trained model)
        f = 1.0 if self.warm <= 0 else min(1.0, epoch / self.warm)
        self.layer.m.assign(self.m_max * f)

# ---------------------------------------------------------------- evaluation
def l2n(E):
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)

def eer_from_scores(scores, same):
    order = np.argsort(-scores)
    same = same[order]
    tp, fp = np.cumsum(same), np.cumsum(~same)
    P, Nn = same.sum(), (~same).sum()
    frr, far = 1 - tp / P, fp / Nn
    i = int(np.argmin(np.abs(frr - far)))
    return float((frr[i] + far[i]) / 2), float(scores[order][i])

def eer_pairwise(E, spk):
    E = l2n(E); S = E @ E.T
    iu = np.triu_indices(len(E), k=1)
    return eer_from_scores(S[iu], (spk[:, None] == spk[None, :])[iu])

def eer_enroll(E, spk, k=3):
    """Simulated enrollment: the mean of each speaker's first k clips is the template; the other clips are scored against all templates."""
    E = l2n(E)
    T, tests, truth = [], [], []
    for s in np.unique(spk):
        idx = np.where(spk == s)[0]
        if len(idx) < k + 1:
            continue
        T.append(E[idx[:k]].mean(0)); t = len(T) - 1
        tests += list(idx[k:]); truth += [t] * (len(idx) - k)
    T = l2n(np.stack(T)); S = E[tests] @ T.T
    same = np.zeros_like(S, dtype=bool); same[np.arange(len(truth)), truth] = True
    return eer_from_scores(S.ravel(), same.ravel())

def eer_enroll_cross(E_enroll, E_test, spk, k=3):
    """Enroll with the first k clips of E_enroll (e.g. quiet), test with the other clips of E_test (e.g. noisy). Same clips, same order."""
    Ea, Eb = l2n(E_enroll), l2n(E_test)
    T, tests, truth = [], [], []
    for s in np.unique(spk):
        idx = np.where(spk == s)[0]
        if len(idx) < k + 1:
            continue
        T.append(Ea[idx[:k]].mean(0)); t = len(T) - 1
        tests += list(idx[k:]); truth += [t] * (len(idx) - k)
    T = l2n(np.stack(T)); S = Eb[tests] @ T.T
    same = np.zeros_like(S, dtype=bool); same[np.arange(len(truth)), truth] = True
    return eer_from_scores(S.ravel(), same.ravel())

class EvalCallback(tf.keras.callbacks.Callback):
    """Evaluate dev every epoch; with a hard dev condition (reverberation and/or noise) the best model is picked by the mean of the clean and hard EER."""
    def __init__(self, backbone, X, y, path, X_noisy=None):
        super().__init__(); self.bb, self.X, self.y, self.path = backbone, X, y, path
        self.Xn = X_noisy
        self.best = 1.0
    def on_epoch_end(self, epoch, logs=None):
        E = self.bb.predict(self.X, batch_size=256, verbose=0)
        e1, _ = eer_pairwise(E, self.y); e2, _ = eer_enroll(E, self.y)
        crit, extra = e1, ""
        if self.Xn is not None:
            En = self.bb.predict(self.Xn, batch_size=256, verbose=0)
            en, _ = eer_pairwise(En, self.y); ex, _ = eer_enroll_cross(E, En, self.y)
            crit = (e1 + en) / 2
            extra = f"  hard pairwise={en*100:.2f}%  clean->hard enroll3={ex*100:.2f}%"
        mark = ""
        if crit < self.best:
            self.best = crit; self.bb.save_weights(self.path); mark = "  <- best"
        print(f"  dev EER pairwise={e1*100:.2f}%  enroll3={e2*100:.2f}%{extra}{mark}", flush=True)

# ---------------------------------------------------------------- TFLite
def export_int8(backbone, variant, L, rep_X, out_path):
    fixed = build_backbone(variant, L, batch=1)
    fixed.set_weights(backbone.get_weights())
    def rep():
        for i in range(len(rep_X)):
            yield [rep_X[i:i + 1]]
    conv = tf.lite.TFLiteConverter.from_keras_model(fixed)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    blob = conv.convert()
    open(out_path, "wb").write(blob)
    return len(blob) / 1024

def run_tflite(path, X):
    it = tf.lite.Interpreter(model_path=path); it.allocate_tensors()
    i_d, o_d = it.get_input_details()[0], it.get_output_details()[0]
    si, zi = i_d["quantization"]; so, zo = o_d["quantization"]
    out = []
    for i in range(len(X)):
        q = np.clip(np.round(X[i:i + 1] / si + zi), -128, 127).astype(np.int8)
        it.set_tensor(i_d["index"], q); it.invoke()
        out.append((it.get_tensor(o_d["index"]).astype(np.float32) - zo) * so)
    return np.concatenate(out)

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", default=os.path.expanduser("features"))
    ap.add_argument("--variant", default="v3", choices=list(VARIANTS))
    ap.add_argument("--frames", type=int, default=200, help="input frames (10 ms each), a multiple of 8")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--steps", type=int, default=0, help="steps per epoch (0 = automatic)")
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--run-dir", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise-dir", default="", help="output folder of prep_noise.py; empty = no noise augmentation")
    ap.add_argument("--p-noise", type=float, default=0.6, help="probability of adding noise to a training clip")
    ap.add_argument("--snr", type=float, nargs=2, default=(5.0, 30.0), help="SNR range in training (dB)")
    ap.add_argument("--eval-snr", default="20,10,5", help="SNRs of the noisy evaluation (dB), comma separated")
    ap.add_argument("--init-weights", default="", help="start from an existing best.weights.h5 (fine-tuning)")
    ap.add_argument("--music-dir", default="", help="music backgrounds (prep_noise.py output for MUSAN music)")
    ap.add_argument("--babble-dir", default="", help="babble backgrounds (prep_noise.py output for MUSAN speech)")
    ap.add_argument("--rir-dir", default="", help="output of prep_rir.py; empty = no reverberation")
    ap.add_argument("--p-rvb", type=float, default=0.5, help="probability of reverberation per training clip")
    ap.add_argument("--cmn", choices=("all", "speech"), default="all",
                    help="CMN mean: all = whole window (what the board does), speech = only the speech half of the frames (the board must match)")
    ap.add_argument("--p-eq", type=float, default=0.0, help="probability of a random colouration per training clip")
    ap.add_argument("--eq-db", type=float, default=8.0, help="maximum colouration (dB)")
    ap.add_argument("--p-near", type=float, default=0.0, help="probability of simulated close talking (low shelf + pops) per training clip")
    ap.add_argument("--near-db", type=float, default=10.0, help="maximum close-talking bass change (dB)")
    ap.add_argument("--p-pop", type=float, default=0.5, help="probability of pops when close talking")
    ap.add_argument("--snr-music", type=float, nargs=2, default=(5.0, 15.0))
    ap.add_argument("--snr-babble", type=float, nargs=2, default=(13.0, 20.0))
    ap.add_argument("--bg-weights", default="0.5,0.25,0.25", help="relative weights of noise, music, babble")
    ap.add_argument("--extra-noise-dir", default="", help="extra backgrounds (e.g. recorded with the board in real places, prep_noise.py output,"
                                                          " only train.npz needed); comma separated to combine several")
    ap.add_argument("--extra-weight", type=float, default=0.25, help="share of the extra backgrounds when a background is added")
    ap.add_argument("--snr-extra", type=float, nargs=2, default=(10.0, 25.0))
    ap.add_argument("--scale", type=float, default=0.0,
                    help="fixed global scale after CMN (when fine-tuning use the value from the original norm.json, so the board's sv_tables.h stays the same); 0 = estimate")
    ap.add_argument("--pool", choices=("gap", "stats", "freq"), default="gap",
                    help="last pooling: gap = average (as before); stats = mean + mean of squares; freq = time mean, keep frequency")
    ap.add_argument("--kd-dir", default="", help="distillation set (prep_kd.py + kd_teacher.py); empty = no distillation")
    ap.add_argument("--kd-weight", type=float, default=20.0, help="weight of the distillation loss")
    ap.add_argument("--kd-k", type=int, default=4, help="clips of the same voice per distillation block")
    ap.add_argument("--kd-loss", choices=("mse", "corr"), default="mse",
                    help="mse = same cosine values as the teacher; corr = same ordering (scale free)")
    ap.add_argument("--kd-skip", default="", help="regex: leave out these conditions of the KD set (e.g. ami)")
    ap.add_argument("--eval-only", action="store_true", help="no training: load the model in --run-dir and only evaluate")
    a = ap.parse_args()
    global POOL
    POOL = a.pool
    assert a.frames % 8 == 0, "frames must be a multiple of 8 (otherwise the residual shortcut sizes do not match on Axon)"
    np.random.seed(a.seed); tf.random.set_seed(a.seed)
    L = a.frames
    run = a.run_dir or os.path.expanduser(f"runs/{a.variant}_L{L}")
    os.makedirs(run, exist_ok=True)

    ftr, otr, str_ = load_split(a.feat_dir, "train")
    fdv, odv, sdv = load_split(a.feat_dir, "dev")
    fts, ots, sts = load_split(a.feat_dir, "test")
    n_spk = int(str_.max()) + 1
    global CMN_MODE
    CMN_MODE = a.cmn
    if a.eval_only:
        nj = json.load(open(os.path.join(run, "norm.json")))
        scale = nj["scale"]
        CMN_MODE = "speech" if nj.get("cmn") == "speech" else "all"
    else:
        scale = a.scale if a.scale > 0 else estimate_scale(ftr, otr, L)
    print(f"training: {len(str_)} clips / {n_spk} speakers;  std after CMN ({CMN_MODE}) scale={scale:.4f}")
    Xdv, ydv = eval_set(fdv, odv, sdv, L, scale)
    print(f"dev set (length >= {L} frames): {len(ydv)} clips / {len(np.unique(ydv))} speakers")
    nd = a.noise_dir or ""
    noise_tr = load_noise(nd, "train") if nd else None
    noise_te = load_noise(nd, "test") if nd else None
    if nd and (noise_tr is None or noise_te is None):
        raise SystemExit("%s/train.npz or test.npz not found (run prep_noise.py first)" % nd)
    eval_snrs = [float(v) for v in a.eval_snr.split(",") if v.strip()] if noise_te is not None else []

    def opt(path, split):
        p = path or ""
        if not p:
            return None
        d = load_noise(p, split)
        if d is None:
            raise SystemExit("%s/%s.npz not found" % (p, split))
        return d
    music_tr, babble_tr = opt(a.music_dir, "train"), opt(a.babble_dir, "train")
    bg_te = {"music": opt(a.music_dir, "test"), "babble": opt(a.babble_dir, "test")}
    has_bg = any(v is not None for v in bg_te.values())
    rir_tr, rir_te = opt(a.rir_dir, "train"), opt(a.rir_dir, "test")
    bw = [float(v) for v in a.bg_weights.split(",")]
    extra_tr = None
    if a.extra_noise_dir:
        extra_tr = load_noise(a.extra_noise_dir, "train")
        if extra_tr is None:
            raise SystemExit("%s/train.npz not found (run prep_noise.py first)" % a.extra_noise_dir)
        k = 1.0 - a.extra_weight
        bw = [v * k / max(sum(bw), 1e-9) for v in bw] + [a.extra_weight]
    else:
        bw = bw + [0.0]
    augment = Augment(rirs=rir_tr, p_rvb=a.p_rvb,
                      sets={"noise": noise_tr, "music": music_tr, "babble": babble_tr, "extra": extra_tr},
                      weights={"noise": bw[0], "music": bw[1], "babble": bw[2], "extra": bw[3]},
                      snrs={"noise": tuple(a.snr), "music": tuple(a.snr_music), "babble": tuple(a.snr_babble),
                            "extra": tuple(a.snr_extra)},
                      p_noise=a.p_noise, p_eq=a.p_eq, eq_db=a.eq_db,
                      p_near=a.p_near, near_db=a.near_db, p_pop=a.p_pop)
    if not a.eval_only:
        print("augmentation:", augment.describe())
    # the hard dev condition (for picking the best model): reverberation (+10 dB noise) with RIRs, otherwise 10 dB noise
    if rir_te is not None:
        Xdv_n = eval_set_rvb(fdv, odv, sdv, L, scale, rir_te, noise_te, 10.0)[0]
    elif noise_te is not None:
        Xdv_n = eval_set_noisy(fdv, odv, sdv, L, scale, noise_te, 10.0)[0]
    else:
        Xdv_n = None

    backbone = build_backbone(a.variant, None)       # no fixed width, for evaluating several lengths
    best_path = os.path.join(run, "best.weights.h5")
    if a.eval_only:
        backbone.load_weights(best_path)
        evaluate(a, backbone, run, L, scale, (fdv, odv, sdv), (fts, ots, sts), noise_te, eval_snrs, rir_te, bg_te)
        return
    if a.init_weights and POOL != "gap":            # embedding layer has another input size: load the rest by name
        backbone.load_weights(os.path.expanduser(a.init_weights), by_name=True, skip_mismatch=True)
        print("starting from", a.init_weights, "(pool=%s: only layers with matching name and shape are loaded, the embedding layer starts fresh)" % POOL)
    elif a.init_weights:
        backbone.load_weights(os.path.expanduser(a.init_weights))
        print("starting from", a.init_weights)
    f_in = layers.Input((N_MELS, L, 1)); y_in = layers.Input((), dtype="int32")
    arc = ArcFace(n_spk, name="arcface")
    kd = None
    if a.kd_dir:
        kd = KDSampler(os.path.expanduser(a.kd_dir), a.kd_k, a.seed, a.kd_skip)
        k_in = layers.Input((N_MELS, L, 1)); t_in = layers.Input((kd.T.shape[1],))
        logits = RKDLoss(a.kd_weight, a.kd_loss, name="rkd")([arc([backbone(f_in), y_in]), backbone(k_in), t_in])
        model = tf.keras.Model([f_in, y_in, k_in, t_in], logits)
        print(f"distillation: {kd.n_clips} clips / {len(kd.groups)} voices, {a.kd_k} clips per group, weight {a.kd_weight}, {a.kd_loss};"
              f" conditions: {', '.join(kd.used)}")
    else:
        model = tf.keras.Model([f_in, y_in], arc([backbone(f_in), y_in]))
    steps = a.steps or max(1, len(str_) // a.batch)
    lr = tf.keras.optimizers.schedules.CosineDecay(a.lr, a.epochs * steps, alpha=0.01)
    model.compile(tf.keras.optimizers.Adam(lr),
                  tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])
    if kd is not None:
        ds = make_dataset_kd(ftr, otr, str_, L, scale, a.batch, not a.no_aug, a.seed, augment, kd)
    else:
        ds = make_dataset(ftr, otr, str_, L, scale, a.batch, not a.no_aug, a.seed, augment=augment)
    t0 = time.time()
    model.fit(ds, epochs=a.epochs, steps_per_epoch=steps, verbose=2,
              callbacks=[MarginWarmup(arc, a.margin, a.warmup),
                         EvalCallback(backbone, Xdv, ydv, best_path, Xdv_n)])
    print(f"training took {(time.time()-t0)/60:.1f} min")
    backbone.load_weights(best_path)

    res = {"variant": a.variant, "pool": POOL, "frames": L, "scale": scale, "float": {},
           "augment": augment.describe(),
           "kd": dict(dir=a.kd_dir, weight=a.kd_weight, k=a.kd_k, loss=a.kd_loss, skip=a.kd_skip) if a.kd_dir else None,
           "noise_aug": dict(dir=nd, p=a.p_noise, snr=list(a.snr)) if noise_tr is not None else None}
    print("\n=== float model, different lengths (middle crop, long-enough clips only) ===")
    for split, (f, o, s) in {"dev": (fdv, odv, sdv), "test": (fts, ots, sts)}.items():
        for Lx in sorted({120, 160, 200, 320, L}):
            X, y = eval_set(f, o, s, Lx, scale)
            E = backbone.predict(X, batch_size=256, verbose=0)
            e1, _ = eer_pairwise(E, y); e2, _ = eer_enroll(E, y)
            res["float"][f"{split}_L{Lx}"] = dict(n=len(y), eer_pair=e1, eer_enroll3=e2)
            print(f"{split} L={Lx:3d} ({Lx/100:.1f}s) n={len(y):5d}  EER pair={e1*100:5.2f}%  enroll3={e2*100:5.2f}%")

    print("\n=== int8 quantized (fixed length L) ===")
    rng = np.random.default_rng(1)
    Xrep = np.stack([normalize(get_crop(ftr, otr, int(i), L, rng), scale).T[..., None]
                     for i in rng.integers(0, len(str_), 200)]).astype(np.float32)
    tfl = os.path.join(run, f"sv_{a.variant}_L{L}_int8.tflite")
    kb = export_int8(backbone, a.variant, L, Xrep, tfl)
    print(f"exported {tfl}  ({kb:.1f} KB)")
    res["tflite_kb"] = kb; res["int8"] = {}
    for split, (f, o, s) in {"dev": (fdv, odv, sdv), "test": (fts, ots, sts)}.items():
        X, y = eval_set(f, o, s, L, scale)
        E = run_tflite(tfl, X)
        e1, _ = eer_pairwise(E, y); e2, _ = eer_enroll(E, y)
        res["int8"][f"{split}_L{L}"] = dict(n=len(y), eer_pair=e1, eer_enroll3=e2)
        print(f"{split} L={L} int8  EER pair={e1*100:5.2f}%  enroll3={e2*100:5.2f}%")
    json.dump(res, open(os.path.join(run, "results.json"), "w"), indent=2)
    json.dump({"cmn": "speech" if CMN_MODE == "speech" else True, "scale": scale, "frames": L, "n_mels": N_MELS},
              open(os.path.join(run, "norm.json"), "w"))
    if noise_te is not None or rir_te is not None or has_bg:
        evaluate(a, backbone, run, L, scale, (fdv, odv, sdv), (fts, ots, sts), noise_te, eval_snrs, rir_te, bg_te)
    print("results saved to", run)


def evaluate(a, backbone, run, L, scale, dev, test, noise_te, eval_snrs, rir_te=None, bg_te=None):
    """Noisy evaluation (float and int8). Writes <run>/noise_eval.json, does not overwrite the training results.
    pair: noise on both sides;  enroll3: noisy enrollment and test;  clean->noisy: enrolled in quiet, used in noise."""
    out = {"frames": L, "snr": eval_snrs, "float": {}, "int8": {}}
    tfl = os.path.join(run, f"sv_{a.variant}_L{L}_int8.tflite")
    have_tfl = os.path.exists(tfl)
    print("\n=== noise / reverberation / music / babble evaluation (files and rooms not used in training) ===")
    for split, (f, o, s) in {"dev": dev, "test": test}.items():
        Xc, y = eval_set(f, o, s, L, scale)
        Ec = backbone.predict(Xc, batch_size=256, verbose=0)
        Eq = run_tflite(tfl, Xc) if (have_tfl and split == "test") else None
        e1, _ = eer_pairwise(Ec, y); e2, _ = eer_enroll(Ec, y)
        out["float"][f"{split}_clean"] = dict(eer_pair=e1, eer_enroll3=e2)
        print(f"{split} clean        float  EER pair={e1*100:5.2f}%  enroll3={e2*100:5.2f}%")
        if Eq is not None:
            q1, _ = eer_pairwise(Eq, y); q2, _ = eer_enroll(Eq, y)
            out["int8"]["test_clean"] = dict(eer_pair=q1, eer_enroll3=q2)
            print(f"{split} clean        int8   EER pair={q1*100:5.2f}%  enroll3={q2*100:5.2f}%")
        conds = []
        if rir_te is not None:
            conds.append(("reverb", eval_set_rvb(f, o, s, L, scale, rir_te)[0]))
            if noise_te is not None:
                conds.append(("reverb+10dB", eval_set_rvb(f, o, s, L, scale, rir_te, noise_te, 10.0)[0]))
        for kind, snr in (("music", 10.0), ("babble", 15.0)):
            src = (bg_te or {}).get(kind)
            if src is not None:
                conds.append((f"{kind} {snr:g}dB", eval_set_bg(f, o, s, L, scale, kind, src, snr)[0]))
        for name, Xr in conds:
            Er = backbone.predict(Xr, batch_size=256, verbose=0)
            r1, _ = eer_pairwise(Er, y); r2, _ = eer_enroll(Er, y); rx, _ = eer_enroll_cross(Ec, Er, y)
            out["float"][f"{split}_{name}"] = dict(eer_pair=r1, eer_enroll3=r2, eer_clean_to_cond=rx)
            print(f"{split} {name:12s} float  EER pair={r1*100:5.2f}%  enroll3={r2*100:5.2f}%  clean->cond={rx*100:5.2f}%")
            if Eq is not None:
                Eqr = run_tflite(tfl, Xr)
                m1, _ = eer_pairwise(Eqr, y); m2, _ = eer_enroll(Eqr, y); mx, _ = eer_enroll_cross(Eq, Eqr, y)
                out["int8"][f"test_{name}"] = dict(eer_pair=m1, eer_enroll3=m2, eer_clean_to_cond=mx)
                print(f"{split} {name:12s} int8   EER pair={m1*100:5.2f}%  enroll3={m2*100:5.2f}%  clean->cond={mx*100:5.2f}%")
        for snr in (eval_snrs if noise_te is not None else []):
            Xn, _ = eval_set_noisy(f, o, s, L, scale, noise_te, snr)
            En = backbone.predict(Xn, batch_size=256, verbose=0)
            n1, _ = eer_pairwise(En, y); n2, _ = eer_enroll(En, y); nx, _ = eer_enroll_cross(Ec, En, y)
            out["float"][f"{split}_snr{snr:g}"] = dict(eer_pair=n1, eer_enroll3=n2, eer_clean_to_noisy=nx)
            print(f"{split} SNR {snr:4.0f} dB  float  EER pair={n1*100:5.2f}%  enroll3={n2*100:5.2f}%  "
                  f"clean->noisy={nx*100:5.2f}%")
            if Eq is not None:
                Eqn = run_tflite(tfl, Xn)
                m1, _ = eer_pairwise(Eqn, y); m2, _ = eer_enroll(Eqn, y); mx, _ = eer_enroll_cross(Eq, Eqn, y)
                out["int8"][f"test_snr{snr:g}"] = dict(eer_pair=m1, eer_enroll3=m2, eer_clean_to_noisy=mx)
                print(f"{split} SNR {snr:4.0f} dB  int8   EER pair={m1*100:5.2f}%  enroll3={m2*100:5.2f}%  "
                      f"clean->noisy={mx*100:5.2f}%")
    json.dump(out, open(os.path.join(run, "noise_eval.json"), "w"), indent=2)
    print("noise evaluation saved to", os.path.join(run, "noise_eval.json"))

if __name__ == "__main__":
    main()
