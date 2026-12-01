"""Paper 3: depth against colour for people absent from training (open-set re-identification).

BIWI RGBD-ID with paper 2's prepared data, read through paper 2's own loader (nothing of
paper 2 is changed). Train on the 22 people who have one session, test on the 28 who have
two. Depth and colour go through one pipeline; only the modality differs. A person is one
prototype (mean of L2-normalised embeddings), a probe is matched to the nearest of the 28,
and the measure is rank-1 with a 95% bootstrap interval over people.

On Nibi, from ~/projects/def-czarnuch/chenzz/toolbox:
    mkdir -p $SCRATCH/paper3/logs
    python paper3.py runs > $SCRATCH/paper3/runs.txt
    sbatch --array=1-$(wc -l < $SCRATCH/paper3/runs.txt) \
           --output=$SCRATCH/paper3/logs/%x_%A_%a.out run_paper3.slurm
    # when the jobs have finished:
    python paper3.py pilot --out $SCRATCH/paper3/runs          # training length E
    python paper3.py table --out $SCRATCH/paper3/runs --E <E>  # results and colour minus depth
    python paper3.py folds --out $SCRATCH/paper3/runs --E <E>  # two-session training
    python paper3.py reject --out $SCRATCH/paper3/runs --E <E> # rejection of people never enrolled
    python paper3.py pairs --out $SCRATCH/paper3/runs --E <E>  # verification on random pairs
table, folds and reject also take --prep $SCRATCH/hiride2/prep with:
    --unit window | recording   decide over 25 probe frames (an incomplete last window is
                                dropped) or over the whole recording, by averaging the scores
    --full-body                 probes only where the mask touches neither image edge
    --measure                   add paper 2's twelve body measurements in millimetres (z-scored
                                with the 22 training people, Euclidean distance, median
                                prototype): each matcher's scores are standardised over the
                                28 candidates per probe and added, so no weight is chosen

Runs (python paper3.py runs <group>):
    all     30  pilot 6 (folds 0 to 2 inside the 22, normalised person, seed 0); main 20
                (depth and colour x full frame and normalised person x seeds 0 to 4);
                untrained 4 (the same cells, ImageNet weights, no training)
    inputs  60  paper 2's other input manipulations (person only, person removed with a hole
                or the background plate, person re-centred, silhouette, normalised
                silhouette, interior only), 5 seeds each as in paper 2
    cohort  20  no training: the 22 training people embedded with each main network's weights at
                epoch 5, the known strangers that reject --rule tnorm compares against
    rgbmask 15  colour person only, normalised person and interior only, cut out with the mask
                computed from the colour image (paper 2's rgbseg shards), 5 seeds
    folds43 40  arm two22: the 21 from both sessions plus the 22 single-session people (as many
                frames each as the median of the 21), so 43 people; score with folds --gallery7
    folds   80  two-session training: the 28 in 4 folds of 7; a network trained on the other
                21 from the first session only (arm one) or from both sessions (arm two),
                equal frames per person, depth and colour, normalised person, 5 seeds; the
                7 are matched among 28 candidates (themselves and 21 of the 22)
Every trained run trains 20 epochs and keeps weights and embeddings after 5, 10, 15 and 20.
A run whose last file exists is skipped; nothing is overwritten.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

VAL_SALT = "paper3-val-2026-11-28"
TEST_SALT = "paper3-test-2026-11-28"
CKPTS = (5, 10, 15, 20)
P_PEOPLE, K_FRAMES = 8, 4          # a batch holds 8 people with 4 frames each
MARGIN, LR, SHIFT, DIM = 0.3, 1e-4, 8, 256
GAP = 150                          # pilot probes start 150 frame numbers after the gallery
WINDOW = 25                        # probe frames per decision with --unit window
N_BOOT = 20000
SEQ_A, SEQ_STILL, SEQ_WALK = "Training", "Testing/Still", "Testing/Walking"
NET = "imagenet"                   # the initialisation of the trained networks
MODALITIES = ("depth", "rgb")
INPUTS = ("full", "scale_removed")  # paper 2's names: full frame, normalised person
# paper 2's other input manipulations (its section on input manipulations): person only, person
# removed (hole), person removed (background plate), person re-centred, silhouette, normalised
# silhouette, interior only (mask eroded by 2 pixels, paper 2's loader default). The two
# silhouettes come from the mask alone, so they are the same for both modalities and run once.
MANIP = {"depth": ("person", "bg_hole", "bg_plate", "person_centred", "silhouette", "sil_scaled",
                   "interior_only"),
         "rgb": ("person", "bg_hole", "bg_plate", "person_centred", "interior_only")}
ALL_INPUTS = INPUTS + MANIP["depth"]
PROTOCOLS = {                      # name: (gallery sequence, probe sequence)
    "same": (SEQ_STILL, SEQ_WALK),          # same session, primary
    "cross": (SEQ_A, SEQ_WALK),             # across sessions, primary
    "cross_still": (SEQ_A, SEQ_STILL),
    "same_reversed": (SEQ_WALK, SEQ_STILL),
}


# ----------------------------------------------------------------------------- people and frames

def hash_order(ids, salt):
    """People ordered by the 8-byte BLAKE2b digest of 'salt|id', ties by id."""
    key = lambda s: (hashlib.blake2b(f"{salt}|{s}".encode(), digest_size=8).digest(), s)
    return sorted(ids, key=key)


def spread(n, m):
    """m positions spread evenly over n: floor((2i + 1) n / (2m))."""
    return [((2 * i + 1) * n) // (2 * m) for i in range(m)]


def load_prep(prep):
    from hiride_data import load_manifest, eligible_mask
    man = load_manifest(os.path.join(prep, "manifest.npz"))
    cues = np.load(os.path.join(prep, "cues.npz"), allow_pickle=False)
    keep = eligible_mask(cues["cues"], [str(f) for f in cues["feats"]])
    return man, keep


def people(man):
    """(22 single-session people, 28 two-session people)."""
    a = set(man["subject"][man["seq"] == SEQ_A].tolist())
    b = set(man["subject"][man["session"] == "B"].tolist())
    return sorted(a - b), sorted(a & b)


def rows_of(man, keep, subj, seq):
    """Eligible manifest rows of one person in one sequence, in frame order."""
    r = np.where(keep & (man["subject"] == subj) & (man["seq"] == seq))[0]
    return r[np.argsort(man["frame"][r], kind="stable")]


def val_folds(train22):
    order = hash_order(train22, VAL_SALT)
    return [order[k::5] for k in range(5)]          # sizes 5, 5, 4, 4, 4


def test_folds(test28):
    order = hash_order(test28, TEST_SALT)
    return [order[k::4] for k in range(4)]          # 7 each


def distractors(train22):
    """The 21 of the 22 single-session people who join the gallery of the fold experiment."""
    return hash_order(train22, TEST_SALT + "-distractors")[:21]


def pilot_split(man, keep, subj):
    """Held-out person of the pilot: gallery = first half of the eligible Training
    frames; probes = frames of the last fifth more than GAP frame numbers later."""
    r = rows_of(man, keep, subj, SEQ_A)
    g = r[:len(r) // 2]
    tail = r[(len(r) * 4) // 5:]
    p = tail[man["frame"][tail] > man["frame"][g[-1]] + GAP] if len(g) else tail[:0]
    return g, p


def training_people(man, keep, a):
    """{person: [rows of one session] or [rows of session 1, rows of session 2]}."""
    train22, test28 = people(man)
    if a.kind in ("main", "pilot"):
        held = set(val_folds(train22)[a.fold]) if a.kind == "pilot" else set()
        return {s: [rows_of(man, keep, s, SEQ_A)] for s in train22 if s not in held}
    held = set(test_folds(test28)[a.fold])
    out, bs = {}, []
    for s in [s for s in test28 if s not in held]:
        A = rows_of(man, keep, s, SEQ_A)
        B = np.concatenate([rows_of(man, keep, s, SEQ_STILL), rows_of(man, keep, s, SEQ_WALK)])
        b = (min(len(A), len(B)) // 2) * 2          # equal frames per person in both arms
        bs.append(b)
        out[s] = ([A[spread(len(A), b)]] if a.arm == "one"
                  else [A[spread(len(A), b // 2)], B[spread(len(B), b // 2)]])
    if a.arm == "two22":     # arm two plus the 22 single-session people, as many frames each
        m = int(np.median(bs))
        for s in train22:
            A = rows_of(man, keep, s, SEQ_A)
            out[s] = [A[spread(len(A), min(m, len(A)))]]
    return out


def eval_rows(man, keep, a):
    """(rows to embed, role per row): pilot gallery 'g' and probes 'p'; every eligible frame
    of the 28 test people; or, for a fold, the first session of its 28 candidates and the
    second session of its 7 test people."""
    train22, test28 = people(man)
    if a.kind == "pilot":
        rows, role = [], []
        for s in val_folds(train22)[a.fold]:
            g, p = pilot_split(man, keep, s)
            rows += [g, p]
            role += ["g"] * len(g) + ["p"] * len(p)
        return np.concatenate(rows), np.array(role)
    if a.kind == "main":
        r = np.where(keep & np.isin(man["subject"], test28))[0]
    else:
        held = test_folds(test28)[a.fold]
        cands = held + distractors(train22)
        r = np.where(keep & ((np.isin(man["subject"], cands) & (man["seq"] == SEQ_A))
                             | (np.isin(man["subject"], held) & (man["session"] == "B"))))[0]
    return r, np.array(["-"] * len(r))


# ----------------------------------------------------------------------------- model and training

def build(ch, size, n_classes, pretrained):
    """Paper 2's ConvNeXt-Tiny (1-channel stem for depth, row-wise pooling), then
    Dropout 0.3, a bias-free layer to 256, BNNeck (scale, no shift), bias-free classifier.
    Returns (training model with outputs [features, normalised features, logits],
    model of the pooled backbone features)."""
    import tensorflow as tf
    from hiride_train import build_convnext
    L = tf.keras.layers
    base = build_convnext((size, size, ch), 2, pretrained=pretrained, head="stripe")
    pooled = [l for l in base.layers if isinstance(l, L.Dropout)][0].input
    x = L.Dropout(0.3)(pooled)
    f = L.Dense(DIM, use_bias=False, name="emb")(x)
    bn = L.BatchNormalization(center=False, name="bnneck")(f)
    logits = L.Dense(max(n_classes, 1), use_bias=False, dtype="float32", name="cls")(bn)
    return tf.keras.Model(base.input, [f, bn, logits]), tf.keras.Model(base.input, pooled)


def batch_hard(f, y):
    """Batch-hard triplet loss on L2-normalised features, cosine distance, margin 0.3."""
    import tensorflow as tf
    f = tf.math.l2_normalize(tf.cast(f, tf.float32), axis=1)
    d = 1.0 - tf.matmul(f, f, transpose_b=True)
    same = tf.equal(y[:, None], y[None, :])
    pos = tf.reduce_max(tf.where(same, d, -1e9), axis=1)
    neg = tf.reduce_min(tf.where(same, 1e9, d), axis=1)
    return tf.reduce_mean(tf.nn.relu(pos - neg + MARGIN))


def augment(rng, x):
    """Mirror with probability 0.5 and shift by up to 8 pixels (fill -1)."""
    n, H, W, _ = x.shape
    pad = np.pad(x, ((0, 0), (SHIFT, SHIFT), (SHIFT, SHIFT), (0, 0)), constant_values=-1.0)
    out = np.empty_like(x)
    for i in range(n):
        dy, dx = rng.integers(0, 2 * SHIFT + 1, size=2)
        im = pad[i, dy:dy + H, dx:dx + W]
        out[i] = im[:, ::-1] if rng.random() < 0.5 else im
    return out


def load_images(shards, plates, man, rows, a, dtype=np.float32, chunk=1024):
    """Paper 2's input for these rows, in [-1, 1], loaded in chunks."""
    from hiride_train import load_split_arrays
    first = load_split_arrays(shards, rows[:1], a.modality, a.condition, 16, plates, man)
    X = np.empty((len(rows),) + first.shape[1:], dtype=dtype)
    for i in range(0, len(rows), chunk):
        X[i:i + chunk] = load_split_arrays(shards, rows[i:i + chunk], a.modality,
                                           a.condition, 16, plates, man)
    return X


def embed(fn, X, bs=64):
    """L2-normalised features of the images X, in batches."""
    F = np.concatenate([np.asarray(fn(X[j:j + bs].astype(np.float32)), dtype=np.float32)
                        for j in range(0, len(X), bs)]).reshape(len(X), -1)
    return F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)


def run_tag(a):
    kind = {"main": "main", "pilot": f"pilot{a.fold}", "fold": f"fold{a.fold}_{a.arm}"}[a.kind]
    how = a.init if a.epochs else f"{a.init}-untrained"
    cond = a.condition + ("-rgbmask" if a.mask_source == "rgbseg" else "")
    return f"{kind}_{a.modality}_{cond}_{how}_s{a.seed}"


def save_emb(path, F, rows, role, man):
    tmp = path + ".part.npz"
    np.savez(tmp, rows=rows, role=role, subject=man["subject"][rows], seq=man["seq"][rows],
             frame=man["frame"][rows], feats=F.astype(np.float16))
    os.replace(tmp, path)          # the final name never existed: train() checks first


def embed_cohort(a, tag):
    """Embed the 22 training people's eligible first-session frames with a trained run's saved
    network at epoch a.cohort_e: a cohort of people known not to be enrolled, for rejection."""
    import tensorflow as tf
    from hiride_train import open_shards, open_plates
    path = os.path.join(a.out, f"cohort_{tag}_e{a.cohort_e}.npz")
    if os.path.exists(path):
        print(f"[skip] {path} exists")
        return
    weights = os.path.join(a.out, f"w_{tag}_e{a.cohort_e}.weights.h5")
    if not os.path.exists(weights):
        sys.exit(f"error: {weights} missing: the cohort is embedded with a trained run's saved network")
    if a.mixed:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    man, keep = load_prep(a.prep)
    shards = open_shards(a.prep, a.modality, a.mask_source)
    plates = open_plates(a.prep, a.modality, man) if a.condition == "bg_plate" else None
    train22, _ = people(man)
    rows = np.concatenate([rows_of(man, keep, s, SEQ_A) for s in train22])
    X = load_images(shards, plates, man, rows, a, dtype=np.float16)
    size, ch = X.shape[1], X.shape[3]
    model, _ = build(ch, size, len(train22), pretrained=False)
    model.load_weights(weights)
    save_emb(path, embed(lambda x: model(x, training=False)[1], X), rows, np.array(["-"] * len(rows)), man)
    print(f"[done] cohort of {len(train22)} people, {len(rows)} frames: {path}")


def train(a):
    tag = run_tag(a)
    os.makedirs(a.out, exist_ok=True)
    if a.cohort:
        return embed_cohort(a, tag)
    ckpts = [e for e in a.ckpts if e <= a.epochs] or [0]
    last = os.path.join(a.out, f"emb_{tag}_e{ckpts[-1]}.npz")
    if os.path.exists(last):
        print(f"[skip] {last} exists")
        return
    if any(os.path.exists(os.path.join(a.out, f"{k}_{tag}_e{e}.{x}"))
           for e in ckpts for k, x in (("emb", "npz"), ("w", "weights.h5"))):
        sys.exit(f"error: some files of {tag} exist but not the last embedding; move them away first")
    import tensorflow as tf
    from hiride_train import open_shards, open_plates
    tf.keras.utils.set_random_seed(a.seed)
    if a.mixed:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    man, keep = load_prep(a.prep)
    shards = open_shards(a.prep, a.modality, a.mask_source)
    plates = open_plates(a.prep, a.modality, man) if a.condition == "bg_plate" else None
    erows, role = eval_rows(man, keep, a)
    log = dict(tag=tag, args=vars(a), started=time.strftime("%Y-%m-%d %H:%M:%S"),
               n_eval=int(len(erows)), epochs=[])
    logpath = os.path.join(a.out, f"run_{tag}_{time.strftime('%Y%m%d_%H%M%S')}.json")
    t0 = time.time()
    Xe = load_images(shards, plates, man, erows, a, dtype=np.float16)  # loaded once
    print(f"[eval] {tag}: {len(erows)} frames to embed, loaded in {time.time() - t0:.0f} s", flush=True)

    tp = training_people(man, keep, a) if a.epochs else {}
    labels = {s: i for i, s in enumerate(sorted(tp))}
    size = next(iter(shards[0].values())).shape[1]
    ch = 3 if a.modality == "rgb" else 1
    model, backbone = build(ch, size, len(labels), pretrained=(a.init == "imagenet"))

    if not a.epochs:                             # no training: pooled backbone features
        save_emb(last, embed(lambda x: backbone(x, training=False), Xe), erows, role, man)
        log["seconds"] = time.time() - t0
        json.dump(log, open(logpath, "w"), indent=1)
        print(f"[done] {tag}: {len(erows)} frames embedded without training")
        return

    who = sorted(tp)
    trows = np.concatenate([r for s in who for r in tp[s]])
    X = load_images(shards, plates, man, trows, a, dtype=np.float16)
    pos, at = {}, 0                              # per person, the positions of each session in X
    for s in who:
        pos[s] = []
        for r in tp[s]:
            pos[s].append(np.arange(at, at + len(r)))
            at += len(r)
    steps = len(trows) // (P_PEOPLE * K_FRAMES)
    rng = np.random.default_rng(a.seed)
    print(f"[train] {tag}: {len(who)} people, {len(trows)} frames, {steps} steps per epoch")

    def pick(r, k):        # k frames spread over the recording in time: one per segment
        return [rng.choice(seg) if len(seg) else rng.choice(r) for seg in np.array_split(r, k)]

    def batch():           # 8 people, 4 frames each (2 from each session in arm two)
        idx, lab = [], []
        for s in rng.choice(who, P_PEOPLE, replace=len(who) < P_PEOPLE):
            take = [f for r in pos[s] for f in pick(r, K_FRAMES // len(pos[s]))]
            idx += take
            lab += [labels[s]] * len(take)
        return augment(rng, X[idx].astype(np.float32)), np.array(lab, dtype=np.int32)

    opt = tf.keras.optimizers.Adam(LR)
    if a.mixed:
        opt = tf.keras.mixed_precision.LossScaleOptimizer(opt)
    ce = tf.keras.losses.CategoricalCrossentropy(from_logits=True, label_smoothing=0.1)
    n_cls = len(labels)

    @tf.function
    def step(x, y):
        with tf.GradientTape() as tape:
            f, _, logits = model(x, training=True)
            loss = batch_hard(f, y) + ce(tf.one_hot(y, n_cls), logits)
            scaled = opt.get_scaled_loss(loss) if a.mixed else loss
        g = tape.gradient(scaled, model.trainable_variables)
        if a.mixed:
            g = opt.get_unscaled_gradients(g)
        opt.apply_gradients(zip(g, model.trainable_variables))
        return loss

    for epoch in range(1, a.epochs + 1):
        m = float(np.mean([float(step(*batch())) for _ in range(steps)]))
        log["epochs"].append(m)
        print(f"[epoch {epoch}] loss {m:.4f}  {time.time() - t0:.0f} s", flush=True)
        if not np.isfinite(m):
            log["diverged"] = epoch
            json.dump(log, open(logpath, "w"), indent=1)
            sys.exit(f"error: loss not finite at epoch {epoch}")
        if epoch in ckpts:
            model.save_weights(os.path.join(a.out, f"w_{tag}_e{epoch}.weights.h5"))
            F = embed(lambda x: model(x, training=False)[1], Xe)
            save_emb(os.path.join(a.out, f"emb_{tag}_e{epoch}.npz"), F, erows, role, man)
            print(f"[saved] epoch {epoch}: weights and {len(erows)} embeddings", flush=True)
    log["seconds"] = time.time() - t0
    log["steps_per_epoch"] = steps
    json.dump(log, open(logpath, "w"), indent=1)
    print(f"[done] {tag} in {log['seconds'] / 60:.1f} min")


# ----------------------------------------------------------------------------- evaluation

def scores(G, gsub, Pf):
    """(candidates, similarity of each probe frame to one prototype per gallery person)."""
    cands = np.array(sorted(set(gsub.tolist())))
    proto = np.stack([G[gsub == c].astype(np.float32).mean(0) for c in cands])
    proto /= np.maximum(np.linalg.norm(proto, axis=1, keepdims=True), 1e-12)
    return cands, Pf.astype(np.float32) @ proto.T


def ranks_of(S, cands, psub):
    """Rank of the true person; a candidate within 1e-9 of it is ranked ahead of it."""
    missing = sorted(set(psub.tolist()) - set(cands.tolist()))
    if missing:
        sys.exit(f"error: probe people without gallery frames: {missing}")
    t = np.searchsorted(cands, psub)
    st = S[np.arange(len(S)), t]
    return (S >= st[:, None] - 1e-9).sum(1)          # the true person itself counts once


def ranks(G, gsub, Pf, psub):
    cands, S = scores(G, gsub, Pf)
    return ranks_of(S, cands, psub)


def standardise(S):
    """Scores standardised over the candidates of each probe."""
    return (S - S.mean(1, keepdims=True)) / np.maximum(S.std(1, keepdims=True), 1e-12)


class Extra:
    """What the table step reads from the prep: full-body frames and the body measurements."""

    def __init__(self, prep, measure):
        from hiride_data import eligible_mask
        man, _ = load_prep(prep)
        cues = np.load(os.path.join(prep, "cues.npz"), allow_pickle=False)
        self.full_body = eligible_mask(cues["cues"], [str(f) for f in cues["feats"]], full_body=True)
        self.M = None
        if measure:                  # paper 2's twelve measurements, z-scored with the 22
            from hiride_fuse import load_metric
            full, have, cols, _ = load_metric(prep, man, "metric")
            M = full[:, cols].astype(np.float64)
            train22, _ = people(man)
            ref = have & np.isin(man["subject"], train22) & (man["seq"] == SEQ_A)
            mu, sd = M[ref].mean(0), M[ref].std(0)
            self.M = (M - mu) / np.where(sd > 0, sd, 1.0)


def measure_scores(M, grows, gsub, prows, cands):
    """Minus the Euclidean distance between each probe frame's measurements and the median of
    each candidate's gallery frames. A probe without measurements gets zeros (no information);
    a candidate without measured gallery frames gets the probe's lowest score."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        proto = np.stack([np.nanmedian(M[grows[gsub == c]], axis=0) for c in cands])
    P = M[prows]
    S = -np.sqrt(((P[:, None, :] - proto[None, :, :]) ** 2).sum(2))
    no_proto = ~np.isfinite(proto).all(1)
    if no_proto.any() and (~no_proto).any():
        S[:, no_proto] = S[:, ~no_proto].min(1, keepdims=True)
    S[~np.isfinite(S).all(1)] = 0.0
    return S


def match(e, gseq, pseq, a, ex):
    """Ranks and subjects of the probe units of one protocol, with the options of a."""
    S, cands, psub, prow = unit_scores(e, gseq, pseq, a, ex)
    return ranks_of(S, cands, psub), psub, prow


def unit_scores(e, gseq, pseq, a, ex, enrolled=None):
    """(scores of each probe unit against each gallery person, gallery people, subject and
    first row of each unit); enrolled limits the gallery to those people."""
    g, p = e["seq"] == gseq, e["seq"] == pseq
    if enrolled is not None:
        g &= np.isin(e["subject"], enrolled)
    if ex is not None and a.full_body:
        p &= ex.full_body[e["rows"]]
    cands, S = scores(e["feats"][g], e["subject"][g], e["feats"][p])
    if ex is not None and ex.M is not None:
        S2 = measure_scores(ex.M, e["rows"][g], e["subject"][g], e["rows"][p], cands)
        S = standardise(S2) if a.measure_only else standardise(S) + standardise(S2)
    rule = getattr(a, "rule", "best")
    C = scores(e["cohort_feats"], e["cohort_subject"], e["feats"][p])[1] if rule == "tnorm" else None
    psub, prow, pfr = e["subject"][p], e["rows"][p], e["frame"][p]
    if a.unit != "frame":            # average the scores over windows or whole recordings
        if rule == "consistency":    # or the share of frames whose best match is each candidate
            S = (S == S.max(1, keepdims=True)).astype(np.float64)
        units, usub, urow, cu = [], [], [], []
        for s in np.unique(psub):
            idx = np.where(psub == s)[0]
            idx = idx[np.argsort(pfr[idx], kind="stable")]
            blocks = ([idx] if a.unit == "recording"
                      else [idx[i:i + WINDOW] for i in range(0, len(idx) - WINDOW + 1, WINDOW)])
            for blk in blocks:
                units.append(S[blk].mean(0)); usub.append(s); urow.append(prow[blk[0]])
                if C is not None:
                    cu.append(C[blk].mean(0))
        S, psub, prow = np.array(units).reshape(-1, len(cands)), np.array(usub), np.array(urow)
        if C is not None:
            C = np.array(cu).reshape(len(S), -1)
    elif rule == "consistency":
        sys.exit("error: --rule consistency needs --unit window or recording")
    if C is not None:                # each score against the probe's scores with known strangers
        S = (S - C.mean(1, keepdims=True)) / np.maximum(C.std(1, keepdims=True), 1e-12)
    return S, cands, psub, prow


def interval(parts, seed=0):
    """95% interval of the seed-averaged rate, people resampled once for all seeds."""
    from hiride_stats import joint_cluster_boot
    return joint_cluster_boot(parts, np.random.default_rng(seed), N_BOOT)


def load_emb(path):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def best_constant(subj):
    _, c = np.unique(subj, return_counts=True)
    return c.max() / c.sum()


def setting(a):
    return f"{a.unit}{'_fullbody' if a.full_body else ''}{'_measure' if a.measure else ''}"


def write_result(folder, name, obj):
    path = os.path.join(folder, f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.json")
    if os.path.exists(path):
        sys.exit(f"error: {path} exists")
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    print(f"[written] {path}")


def cmd_pilot(a):
    """V(e): rank-1 of held-out training people, averaged over people then over folds 0 to 2.
    E per modality is the smallest e within 0.01 of the best V; one E, the larger, for both."""
    out = {}
    for mod in MODALITIES:
        V = {}
        for e in CKPTS:
            per_fold = []
            for k in range(3):
                d = load_emb(os.path.join(a.out, f"emb_pilot{k}_{mod}_scale_removed_{NET}_s0_e{e}.npz"))
                g, p = d["role"] == "g", d["role"] == "p"
                ok = ranks(d["feats"][g], d["subject"][g], d["feats"][p], d["subject"][p]) == 1
                subj = d["subject"][p]
                per_fold.append(np.mean([ok[subj == s].mean() for s in np.unique(subj)]))
            V[e] = float(np.mean(per_fold))
        best, worst = max(V.values()), min(V.values())
        E = CKPTS[0] if best - worst < 0.01 else min(e for e in CKPTS if V[e] >= best - 0.01 - 1e-9)
        out[mod] = dict(V=V, E=E)
        print(f"{mod:5s} V(e): " + "  ".join(f"{e}: {V[e]:.3f}" for e in CKPTS) + f"  -> {E}")
    E = max(out[m]["E"] for m in MODALITIES)
    print(f"E = {E}")
    write_result(a.out, "pilot", dict(modalities=out, E=E))


def cells_main(a):
    """{(modality, input, network): {seed: embedding file}}, trained networks at checkpoint E."""
    cells = {}
    for path in sorted(glob.glob(os.path.join(a.out, "emb_main_*.npz"))):
        body, ep = os.path.basename(path)[len("emb_main_"):-len(".npz")].rsplit("_e", 1)
        mod, rest = body.split("_", 1)
        cond_how, seed = rest.rsplit("_s", 1)
        cond, how = cond_how.rsplit("_", 1)
        if not how.endswith("-untrained") and int(ep) != a.E:
            continue
        cells.setdefault((mod, cond, how), {})[int(seed)] = path
    return cells


def extra_for(a):
    if not (a.full_body or a.measure or a.measure_only):
        return None
    if not a.prep:
        sys.exit("error: --full-body and --measure need --prep")
    return Extra(a.prep, a.measure or a.measure_only)


def paired(c, d):
    """Difference c minus d on identical probe units, seeds matched; (diff, lo, hi, per seed)."""
    seeds = sorted(set(c) & set(d))
    parts = [(c[s][0] - d[s][0], c[s][1]) for s in seeds]
    lo, hi = interval(parts)
    return float(np.mean([p[0].mean() for p in parts])), lo, hi, [float(p[0].mean()) for p in parts], seeds


def cmd_table(a):
    ex, cells, rows, per = extra_for(a), cells_main(a), [], {}
    for (mod, cond, how), files in sorted(cells.items()):
        for name, (gseq, pseq) in PROTOCOLS.items():
            parts, r5, rr, subj = [], [], [], None
            for seed in sorted(files):
                r, subj, _ = match(load_emb(files[seed]), gseq, pseq, a, ex)
                parts.append(((r == 1).astype(float), subj))
                r5.append(np.mean(r <= 5)); rr.append(np.mean(1.0 / r))
            lo, hi = interval(parts)
            rows.append(dict(modality=mod, input=cond, network=how, protocol=name, seeds=sorted(files),
                             n_units=int(len(subj)), rank1=float(np.mean([p[0].mean() for p in parts])),
                             lo=lo, hi=hi, rank5=float(np.mean(r5)), mrr=float(np.mean(rr)),
                             chance=1 / 28, best_constant=best_constant(subj)))
            per[(mod, cond, how, name)] = dict(zip(sorted(files), parts))
    print(f"setting: {setting(a)}{' (measurements only)' if a.measure_only else ''}")
    print(f"{'modality':8s} {'input':14s} {'network':18s} {'protocol':14s} units  rank-1 [95% interval]  rank-5   MRR")
    for r in rows:
        print(f"{r['modality']:8s} {r['input']:14s} {r['network']:18s} {r['protocol']:14s} {r['n_units']:5d} "
              f"{100 * r['rank1']:5.1f} [{100 * r['lo']:5.1f}, {100 * r['hi']:5.1f}]  "
              f"{100 * r['rank5']:5.1f} {100 * r['mrr']:5.1f}  (chance 3.57%, best constant "
              f"{100 * r['best_constant']:.2f}%)")
    contrasts = []                               # colour minus depth, paired on identical probes
    for (mod, cond, how, name), c in sorted(per.items()):
        base = cond[:-len("-rgbmask")] if cond.endswith("-rgbmask") else cond   # colour with its own mask
        if mod != "rgb" or ("depth", base, how, name) not in per:
            continue
        diff, lo, hi, each, seeds = paired(c, per[("depth", base, how, name)])
        contrasts.append(dict(input=cond, network=how, protocol=name, seeds=seeds, diff=diff, lo=lo, hi=hi,
                              per_seed=each))
        print(f"colour minus depth, {cond}, {how}, {name}: {100 * diff:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
              f"  per seed " + " ".join(f"{100 * v:+.1f}" for v in each))
    write_result(a.out, f"table_E{a.E}_{setting(a)}{'_only' if a.measure_only else ''}",
                 dict(E=a.E, setting=setting(a), measure_only=a.measure_only, rows=rows,
                      colour_minus_depth=contrasts))


FOLD_ARMS = ("one", "two", "two22")


def cmd_folds(a):
    """Two-session training: every person decided by the network of the fold that held it out,
    across sessions (first-session gallery, Walking probes). The gallery holds 28 candidates
    (the fold's 7 and 21 single-session people), or with --gallery7 the fold's 7 alone, which
    is the fair comparison for arm two22, whose network was trained on those 21."""
    ex, res, out = extra_for(a), {}, {}
    for mod in MODALITIES:
        for arm in FOLD_ARMS:
            per_seed = {}
            for seed in range(5):
                files = [os.path.join(a.out, f"emb_fold{k}_{arm}_{mod}_scale_removed_{NET}_s{seed}_e{a.E}.npz")
                         for k in range(4)]
                if not all(os.path.exists(f) for f in files):
                    continue
                ok, subj, prow, fold_rate = [], [], [], []
                for f in files:
                    e = load_emb(f)
                    seven = sorted(set(e["subject"][e["seq"] == SEQ_WALK].tolist())) if a.gallery7 else None
                    S, cands, s, pr = unit_scores(e, SEQ_A, SEQ_WALK, a, ex, seven)
                    r = ranks_of(S, cands, s)
                    ok.append((r == 1).astype(float)); subj.append(s); prow.append(pr)
                    fold_rate.append(float((r == 1).mean()))
                order = np.argsort(np.concatenate(prow), kind="stable")
                per_seed[seed] = (np.concatenate(ok)[order], np.concatenate(subj)[order], fold_rate)
            if not per_seed:
                continue
            lo, hi = interval([(v[0], v[1]) for v in per_seed.values()])
            rate = float(np.mean([v[0].mean() for v in per_seed.values()]))
            res[(mod, arm)] = per_seed
            out[f"{mod}_{arm}"] = dict(seeds=sorted(per_seed), rank1=rate, lo=lo, hi=hi)
            print(f"{mod:5s} arm {arm}: rank-1 {100 * rate:.1f} [{100 * lo:.1f}, {100 * hi:.1f}] seeds {sorted(per_seed)}")
        for x, y in (("two", "one"), ("two22", "two"), ("two22", "one")):
            if (mod, x) in res and (mod, y) in res:
                diff, lo, hi, each, seeds = paired(res[(mod, x)], res[(mod, y)])
                out[f"{mod}_{x}_minus_{y}"] = dict(diff=diff, lo=lo, hi=hi, per_seed=each, seeds=seeds)
                print(f"{mod:5s} arm {x} minus arm {y}: {100 * diff:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
                      f"  per seed " + " ".join(f"{100 * v:+.1f}" for v in each))
    for arm in FOLD_ARMS:
        if ("rgb", arm) in res and ("depth", arm) in res:
            diff, lo, hi, each, seeds = paired(res[("rgb", arm)], res[("depth", arm)])
            out[f"colour_minus_depth_{arm}"] = dict(diff=diff, lo=lo, hi=hi, per_seed=each, seeds=seeds)
            print(f"arm {arm}: colour minus depth {100 * diff:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    print("gallery: " + ("the fold's 7 test people (chance 1 in 7)" if a.gallery7 else "28 candidates"))
    write_result(a.out, f"folds_E{a.E}_{setting(a)}{'_gallery7' if a.gallery7 else ''}", out)


def auroc(pos, neg):
    """Probability that an enrolled probe's best score exceeds an unknown probe's (ties half)."""
    neg = np.sort(np.asarray(neg, dtype=np.float64))
    pos = np.asarray(pos, dtype=np.float64)
    below = np.searchsorted(neg, pos, side="left")
    equal = np.searchsorted(neg, pos, side="right") - below
    return float((below + 0.5 * equal).sum() / (len(pos) * len(neg)))


FARS = (0.01, 0.10)


def cmd_reject(a):
    """Rejection of people who were never enrolled. The 28 test people are split into the 4
    groups of 7 of the fold experiment; in each split the other 21 are enrolled and the 7 are
    unknown probes, so every person is unknown once. A probe is accepted when its best score
    exceeds a threshold. Reported per trained network: rank-1 among the 21 without rejection,
    the AUROC of enrolled against unknown probes, and the detection and identification rate
    (enrolled probes accepted and named correctly) at the threshold that accepts 1% and 10% of
    unknown probes, set per seed."""
    if a.measure or a.measure_only:
        sys.exit("error: reject does not take --measure: the combined scores are standardised per "
                 "probe, so the best one says how far the top candidate stands out, not how close "
                 "it is, and a threshold on it cannot reject people who were never enrolled")
    ex, rows = extra_for(a), []
    if a.folds:   # the fold networks: each of a fold's 7 test people is left out of the gallery in turn
        cells = {}
        for mod in MODALITIES:
            for arm in ("one", "two"):
                for seed in range(5):
                    files = [os.path.join(a.out, f"emb_fold{k}_{arm}_{mod}_scale_removed_{NET}_s{seed}_e{a.E}.npz")
                             for k in range(4)]
                    if all(os.path.exists(f) for f in files):
                        cells.setdefault((mod, f"scale_removed, arm {arm}"), {})[seed] = files
        jobs = [(key, "cross", files) for key, files in sorted(cells.items())]
    else:
        jobs = [((mod, cond), name, files) for (mod, cond, how), files in sorted(cells_main(a).items())
                if how == NET and cond in INPUTS for name in ("same", "cross")]
    cohort = lambda f: os.path.join(os.path.dirname(f), "cohort_" + os.path.basename(f)[len("emb_"):])
    if a.rule == "tnorm":            # needs the stranger cohort of each run (runs cohort)
        if a.folds:
            sys.exit("error: --rule tnorm is for the main runs (their cohort is the 22 training people)")
        jobs = [(k, n, {s: f for s, f in files.items() if os.path.exists(cohort(f))}) for k, n, files in jobs]
        jobs = [j for j in jobs if j[2]]
        if not jobs:
            sys.exit("error: no cohort embeddings found; run the cohort runs first (paper3.py runs cohort)")
    for (mod, cond), name, files in jobs:
        gseq, pseq = PROTOCOLS[name]
        closed, aucs, dirs, diag = [], [], {f: [] for f in FARS}, []
        for seed in sorted(files):
            splits = []                          # (S, candidates, probe subjects, unknown people)
            for f in (files[seed] if a.folds else [files[seed]]):
                e = load_emb(f)
                if a.rule == "tnorm":
                    c = load_emb(cohort(f))
                    e["cohort_feats"], e["cohort_subject"] = c["feats"], c["subject"]
                if a.folds:
                    cands = sorted(set(e["subject"][e["seq"] == SEQ_A].tolist()))
                    for h in sorted(set(e["subject"][e["seq"] == pseq].tolist())):
                        splits.append(unit_scores(e, gseq, pseq, a, ex, [c for c in cands if c != h])[:3] + ([h],))
                else:
                    test28 = sorted(set(e["subject"].tolist()))
                    for held in test_folds(test28):
                        enrolled = [s for s in test28 if s not in held]
                        splits.append(unit_scores(e, gseq, pseq, a, ex, enrolled)[:3] + (held,))
            tk, ok, sk, tu, true = [], [], [], [], []
            for S, cands, psub, held in splits:
                top, pred, unk = S.max(1), cands[S.argmax(1)], np.isin(psub, held)
                tu.append(top[unk]); tk.append(top[~unk]); ok.append(pred[~unk] == psub[~unk]); sk.append(psub[~unk])
                true.append(S[np.where(~unk)[0], np.searchsorted(cands, psub[~unk])])
            tk, ok, sk, tu, true = map(np.concatenate, (tk, ok, sk, tu, true))
            closed.append((ok.astype(float), sk))
            aucs.append(auroc(tk, tu))
            for f in FARS:
                tau = np.quantile(tu, 1.0 - f)
                dirs[f].append(((ok & (tk > tau)).astype(float), sk))
            # why rejection works or not: the best score of enrolled probes named correctly or
            # wrongly, against that of unknown probes, and the true person's score itself
            diag.append(dict(best_correct=float(tk[ok].mean()) if ok.any() else None,
                             best_wrong=float(tk[~ok].mean()) if (~ok).any() else None,
                             best_unknown=float(tu.mean()), true_score=float(true.mean()),
                             auroc_correct_vs_unknown=auroc(tk[ok], tu) if ok.any() else None,
                             auroc_wrong_vs_unknown=auroc(tk[~ok], tu) if (~ok).any() else None,
                             auroc_true_vs_unknown=auroc(true, tu)))
        row = dict(modality=mod, input=cond, protocol=name, seeds=sorted(files),
                   closed_rank1=float(np.mean([p[0].mean() for p in closed])),
                   closed_interval=interval(closed), auroc=float(np.mean(aucs)), auroc_per_seed=aucs,
                   diagnosis={k: (float(np.mean([d[k] for d in diag if d[k] is not None]))
                                  if any(d[k] is not None for d in diag) else None) for k in diag[0]})
        for f in FARS:
            row[f"dir_far{int(f * 100)}"] = float(np.mean([p[0].mean() for p in dirs[f]]))
            row[f"dir_far{int(f * 100)}_interval"] = interval(dirs[f])
        rows.append(row)
    print(f"setting: {setting(a)}; rule {a.rule}; " + ("fold networks, each test person unknown in turn, 27 enrolled"
                                        if a.folds else "21 enrolled, 7 unknown per split, 4 splits"))
    print(f"{'modality':8s} {'input':24s} {'protocol':9s} rank-1 enrolled  AUROC   identified at 1% / 10% false acceptance")
    for r in rows:
        print(f"{r['modality']:8s} {r['input']:24s} {r['protocol']:9s} {100 * r['closed_rank1']:5.1f}%"
              f"           {r['auroc']:.3f}   {100 * r['dir_far1']:5.1f}% [{100 * r['dir_far1_interval'][0]:.1f}, "
              f"{100 * r['dir_far1_interval'][1]:.1f}]  /  {100 * r['dir_far10']:5.1f}% "
              f"[{100 * r['dir_far10_interval'][0]:.1f}, {100 * r['dir_far10_interval'][1]:.1f}]")
        if a.diagnose:
            d = r["diagnosis"]
            fmt = lambda v, p=3: "n/a" if v is None else f"{v:.{p}f}"
            print(f"    best score: named correctly {fmt(d['best_correct'])}, named wrongly {fmt(d['best_wrong'])}, "
                  f"unknown {fmt(d['best_unknown'])}; true person's score {fmt(d['true_score'])}; AUROC against "
                  f"unknown: correct {fmt(d['auroc_correct_vs_unknown'], 2)}, wrong "
                  f"{fmt(d['auroc_wrong_vs_unknown'], 2)}, true person's score {fmt(d['auroc_true_vs_unknown'], 2)}")
    write_result(a.out, f"reject_E{a.E}_{setting(a)}_{a.rule}{'_folds' if a.folds else ''}",
                 dict(E=a.E, setting=setting(a), rule=a.rule, folds=a.folds, rows=rows))


N_PAIRS = 10000          # same-person pairs, and as many different-person pairs, per protocol
N_PAIR_BOOT = 1000


def weighted_auroc(pos, wpos, neg, wneg):
    """AUROC with a weight per score (people drawn several times in a bootstrap count several times)."""
    o = np.argsort(neg, kind="stable")
    neg, wneg = neg[o], wneg[o]
    cum = np.concatenate([[0.0], np.cumsum(wneg)])
    below = cum[np.searchsorted(neg, pos, side="left")]
    equal = cum[np.searchsorted(neg, pos, side="right")] - below
    return float((wpos * (below + 0.5 * equal)).sum() / (wpos.sum() * wneg.sum()))


def eer(pos, neg):
    """Equal error rate: where the share of different-person pairs accepted equals the share of
    same-person pairs rejected (thresholds at 2,001 quantiles of all scores)."""
    t = np.quantile(np.concatenate([pos, neg]), np.linspace(0, 1, 2001))
    far = (neg[None, :] >= t[:, None]).mean(1)
    frr = (pos[None, :] < t[:, None]).mean(1)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2)


def draw_pairs(e, gseq, pseq, rng):
    """Random pairs of an enrolment image and a probe image: N_PAIRS of the same person and
    N_PAIRS of two different people, chosen uniformly over people and then over frames."""
    P = np.array(sorted(set(e["subject"][e["seq"] == pseq].tolist())))
    gi = [np.where((e["seq"] == gseq) & (e["subject"] == s))[0] for s in P]
    pi = [np.where((e["seq"] == pseq) & (e["subject"] == s))[0] for s in P]
    c = rng.integers(0, len(P), N_PAIRS)                       # the person of each same-person pair
    a = rng.integers(0, len(P), N_PAIRS)                       # two different people per other pair
    b = (a + rng.integers(1, len(P), N_PAIRS)) % len(P)
    same = np.array([[rng.choice(gi[i]), rng.choice(pi[i])] for i in c])
    diff = np.array([[rng.choice(gi[i]), rng.choice(pi[j])] for i, j in zip(a, b)])
    return P, same, c, diff, a, b


def cmd_pairs(a):
    """Verification on random pairs: is an enrolment image and a probe image the same person?
    The same pairs (fixed seed, chosen by manifest row) are scored for every network. Reported:
    AUROC of same-person against different-person similarities, with a 95% interval from
    resampling people (seeds averaged in every replicate), the equal error rate, and colour
    minus depth in AUROC on identical pairs."""
    cells = {k: v for k, v in cells_main(a).items() if k[2] == NET}
    rows, boots = [], {}
    for (mod, cond, how), files in sorted(cells.items()):
        for name in ("same", "cross"):
            gseq, pseq = PROTOCOLS[name]
            aucs, eers, per_seed = [], [], []
            for seed in sorted(files):
                e = load_emb(files[seed])
                F = e["feats"].astype(np.float32)
                F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
                P, same, ps, diff, da, db = draw_pairs(e, gseq, pseq, np.random.default_rng(0))
                gs = (F[same[:, 0]] * F[same[:, 1]]).sum(1)
                ds = (F[diff[:, 0]] * F[diff[:, 1]]).sum(1)
                aucs.append(auroc(gs, ds)); eers.append(eer(gs, ds))
                per_seed.append((gs, ps, ds, da, db))
            rng = np.random.default_rng(1)
            reps = []
            for _ in range(N_PAIR_BOOT):     # resample people; a pair counts as often as its people
                c = np.bincount(rng.integers(0, len(P), len(P)), minlength=len(P)).astype(float)
                reps.append(np.mean([weighted_auroc(gs, c[gp], ds, c[d1] * c[d2])
                                     for gs, gp, ds, d1, d2 in per_seed]))
            reps = np.array(reps)
            boots[(mod, cond, name)] = reps
            rows.append(dict(modality=mod, input=cond, protocol=name, seeds=sorted(files),
                             auroc=float(np.mean(aucs)), lo=float(np.percentile(reps, 2.5)),
                             hi=float(np.percentile(reps, 97.5)), eer=float(np.mean(eers)),
                             accuracy_at_eer=float(1 - np.mean(eers)), auroc_per_seed=aucs))
    print(f"random pairs: {N_PAIRS} same-person and {N_PAIRS} different-person pairs per protocol, "
          f"enrolment image against probe image")
    print(f"{'modality':8s} {'input':16s} {'protocol':8s} AUROC [95% interval]   EER    accuracy at EER")
    for r in rows:
        print(f"{r['modality']:8s} {r['input']:16s} {r['protocol']:8s} {r['auroc']:.3f} [{r['lo']:.3f}, "
              f"{r['hi']:.3f}]   {100 * r['eer']:4.1f}%  {100 * r['accuracy_at_eer']:5.1f}%")
    diffs = []
    for (mod, cond, name), reps in sorted(boots.items()):
        if mod != "rgb" or ("depth", cond, name) not in boots:
            continue
        d = reps - boots[("depth", cond, name)]
        r_c = [r for r in rows if (r["modality"], r["input"], r["protocol"]) == ("rgb", cond, name)][0]
        r_d = [r for r in rows if (r["modality"], r["input"], r["protocol"]) == ("depth", cond, name)][0]
        diffs.append(dict(input=cond, protocol=name, diff=r_c["auroc"] - r_d["auroc"],
                          lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5))))
        print(f"colour minus depth, AUROC, {cond}, {name}: {diffs[-1]['diff']:+.3f} "
              f"[{diffs[-1]['lo']:+.3f}, {diffs[-1]['hi']:+.3f}]")
    write_result(a.out, f"pairs_E{a.E}", dict(E=a.E, n_pairs=N_PAIRS, rows=rows, colour_minus_depth=diffs))


# ----------------------------------------------------------------------------- run list

def run_lines(group="all"):
    if group == "inputs":
        return [f"--kind main --modality {m} --condition {c} --seed {s}"
                for m in MODALITIES for c in MANIP[m] for s in range(5)]
    if group == "cohort":        # the stranger cohort for rejection, embedded with each main network
        return [f"--kind main --modality {m} --condition {c} --seed {s} --cohort"
                for m in MODALITIES for c in INPUTS for s in range(5)]
    if group == "rgbmask":       # colour cut out with a mask from the colour image (paper 2's rgbseg)
        return [f"--kind main --modality rgb --condition {c} --seed {s} --mask-source rgbseg"
                for c in ("person", "scale_removed", "interior_only") for s in range(5)]
    if group == "folds":
        return [f"--kind fold --fold {k} --arm {arm} --modality {m} --condition scale_removed --seed {s}"
                for m in MODALITIES for arm in ("one", "two") for k in range(4) for s in range(5)]
    if group == "folds43":       # the 21 from both sessions plus the 22 single-session people
        return [f"--kind fold --fold {k} --arm two22 --modality {m} --condition scale_removed --seed {s}"
                for m in MODALITIES for k in range(4) for s in range(5)]
    L = [f"--kind pilot --fold {k} --modality {m} --condition scale_removed --seed 0"
         for m in MODALITIES for k in range(3)]
    L += [f"--kind main --modality {m} --condition {c} --seed {s}"
          for m in MODALITIES for c in INPUTS for s in range(5)]
    L += [f"--kind main --modality {m} --condition {c} --seed 0 --epochs 0"
          for m in MODALITIES for c in INPUTS]
    return L


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("runs", help="print a run list")
    r.add_argument("group", nargs="?", default="all",
                   choices=("all", "inputs", "folds", "folds43", "rgbmask", "cohort"))
    t = sub.add_parser("train", help="one run")
    t.add_argument("--prep", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--kind", choices=("pilot", "main", "fold"), required=True)
    t.add_argument("--fold", type=int, default=0, choices=(0, 1, 2, 3, 4))
    t.add_argument("--arm", choices=("one", "two", "two22"), default="one")
    t.add_argument("--modality", choices=MODALITIES, required=True)
    t.add_argument("--condition", choices=ALL_INPUTS, required=True)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--ckpts", type=lambda s: tuple(int(x) for x in s.split(",")), default=CKPTS)
    t.add_argument("--init", choices=("imagenet", "random"), default="imagenet")
    t.add_argument("--cohort", action="store_true",
                   help="instead of training: embed the 22 training people with this run's saved network")
    t.add_argument("--cohort-e", type=int, default=5, help="the checkpoint the cohort is embedded with")
    t.add_argument("--mask-source", choices=("user", "rgbseg"), default="user",
                   help="rgbseg: cut colour out with the mask computed from the colour image")
    t.add_argument("--no-mixed", dest="mixed", action="store_false", help="float32 (for CPU tests)")
    p = sub.add_parser("pilot")
    p.add_argument("--out", required=True)
    p = sub.add_parser("pairs", help="verification on random pairs of an enrolment and a probe image")
    p.add_argument("--out", required=True)
    p.add_argument("--E", type=int, required=True, choices=CKPTS)
    for name in ("table", "folds", "reject"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--E", type=int, required=True, choices=CKPTS)
        p.add_argument("--prep", default=None, help="needed by --full-body and --measure")
        p.add_argument("--unit", choices=("frame", "window", "recording"), default="frame")
        p.add_argument("--full-body", action="store_true")
        p.add_argument("--measure", action="store_true", help="add the body measurements to every network")
        p.add_argument("--measure-only", action="store_true", help="score the body measurements alone")
        if name == "folds":
            p.add_argument("--gallery7", action="store_true", help="only the fold's 7 test people in the gallery")
        if name == "reject":
            p.add_argument("--folds", action="store_true", help="the two-session fold networks")
            p.add_argument("--diagnose", action="store_true", help="print why rejection works or not")
            p.add_argument("--rule", choices=("best", "tnorm", "consistency"), default="best",
                           help="best: the best similarity; tnorm: each similarity against the probe's "
                                "similarities to the 22 training people (known strangers); consistency: "
                                "the share of a window's or walk's frames that point to the same person")
    a = ap.parse_args(argv)
    if a.cmd == "runs":
        print("\n".join(run_lines(a.group)))
    elif a.cmd == "train":
        if a.modality == "rgb" and a.condition in ("silhouette", "sil_scaled"):
            sys.exit("error: the silhouettes come from the mask alone and run with --modality depth")
        if a.kind == "fold" and a.fold > 3:
            sys.exit("error: the fold experiment has folds 0 to 3")
        if a.mask_source == "rgbseg" and (a.modality != "rgb" or a.condition in ("full", "bg_plate")):
            sys.exit("error: --mask-source rgbseg is for colour inputs that use the person mask")
        train(a)
    else:
        {"pilot": cmd_pilot, "table": cmd_table, "folds": cmd_folds, "reject": cmd_reject,
         "pairs": cmd_pairs}[a.cmd](a)


if __name__ == "__main__":
    main()
