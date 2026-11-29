"""Paper 3: depth against colour for people absent from training (open-set re-identification).

BIWI RGBD-ID with paper 2's prepared data, read through paper 2's own loader (nothing of
paper 2 is changed). Train on the 22 people who have one session, test on the 28 who have
two. Depth and colour go through one pipeline; only the modality differs. A person is one
prototype (mean of L2-normalised embeddings), a probe frame is matched to the nearest of the
28, and the measure is rank-1 with a 95% bootstrap interval over people.

On Nibi, from ~/projects/def-czarnuch/chenzz/toolbox:
    mkdir -p $SCRATCH/paper3/logs
    python paper3.py runs > $SCRATCH/paper3/runs.txt
    sbatch --array=1-$(wc -l < $SCRATCH/paper3/runs.txt) \
           --output=$SCRATCH/paper3/logs/%x_%A_%a.out run_paper3.slurm
    # when the jobs have finished:
    python paper3.py pilot --out $SCRATCH/paper3/runs          # training length E
    python paper3.py table --out $SCRATCH/paper3/runs --E <E>  # results and colour minus depth

Runs (python paper3.py runs), 30 in all:
    pilot      6   folds 0 to 2 inside the 22, depth and colour, normalised person, seed 0
    main      20   depth and colour x full frame and normalised person x seeds 0 to 4
    untrained  4   the same 2 x 2 cells with ImageNet weights and no training
python paper3.py runs inputs: paper 2's other input manipulations (person only, person removed
    with a hole or the background plate, person re-centred, silhouette, normalised silhouette,
    interior only), 5 seeds each as in paper 2: 35 depth and 25 colour runs (60).
Every trained run trains 20 epochs and keeps weights and embeddings after 5, 10, 15 and 20,
so the pilot does not have to finish before the main runs start. A run whose last file
exists is skipped; nothing is overwritten.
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
CKPTS = (5, 10, 15, 20)
P_PEOPLE, K_FRAMES = 8, 4          # a batch holds 8 people with 4 frames each
MARGIN, LR, SHIFT, DIM = 0.3, 1e-4, 8, 256
GAP = 150                          # pilot probes start 150 frame numbers after the gallery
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


def pilot_split(man, keep, subj):
    """Held-out person of the pilot: gallery = first half of the eligible Training
    frames; probes = frames of the last fifth more than GAP frame numbers later."""
    r = rows_of(man, keep, subj, SEQ_A)
    g = r[:len(r) // 2]
    tail = r[(len(r) * 4) // 5:]
    p = tail[man["frame"][tail] > man["frame"][g[-1]] + GAP] if len(g) else tail[:0]
    return g, p


def training_people(man, keep, a):
    """{person: eligible Training rows} for the run described by a."""
    train22, _ = people(man)
    held = set(val_folds(train22)[a.fold]) if a.kind == "pilot" else set()
    return {s: rows_of(man, keep, s, SEQ_A) for s in train22 if s not in held}


def eval_rows(man, keep, a):
    """(rows to embed, role per row): pilot gallery 'g' and probes 'p', or every
    eligible frame of the 28 test people."""
    train22, test28 = people(man)
    if a.kind == "pilot":
        rows, role = [], []
        for s in val_folds(train22)[a.fold]:
            g, p = pilot_split(man, keep, s)
            rows += [g, p]
            role += ["g"] * len(g) + ["p"] * len(p)
        return np.concatenate(rows), np.array(role)
    r = np.where(keep & np.isin(man["subject"], test28))[0]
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
    kind = "main" if a.kind == "main" else f"pilot{a.fold}"
    how = a.init if a.epochs else f"{a.init}-untrained"
    return f"{kind}_{a.modality}_{a.condition}_{how}_s{a.seed}"


def save_emb(path, F, rows, role, man):
    tmp = path + ".part.npz"
    np.savez(tmp, rows=rows, role=role, subject=man["subject"][rows], seq=man["seq"][rows],
             frame=man["frame"][rows], feats=F.astype(np.float16))
    os.replace(tmp, path)          # the final name never existed: train() checks first


def train(a):
    tag = run_tag(a)
    os.makedirs(a.out, exist_ok=True)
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
    shards = open_shards(a.prep, a.modality)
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
    trows = np.concatenate([tp[s] for s in who])
    X = load_images(shards, plates, man, trows, a, dtype=np.float16)
    starts = np.cumsum([0] + [len(tp[s]) for s in who])
    pos = {s: np.arange(starts[i], starts[i + 1]) for i, s in enumerate(who)}
    steps = len(trows) // (P_PEOPLE * K_FRAMES)
    rng = np.random.default_rng(a.seed)
    print(f"[train] {tag}: {len(who)} people, {len(trows)} frames, {steps} steps per epoch")

    def batch():           # 8 people, 4 frames each spread over the recording in time
        idx, lab = [], []
        for s in rng.choice(who, P_PEOPLE, replace=len(who) < P_PEOPLE):
            r = pos[s]
            take = [rng.choice(seg) if len(seg) else rng.choice(r) for seg in np.array_split(r, K_FRAMES)]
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

def ranks(G, gsub, Pf, psub):
    """Rank of the true person for each probe against one prototype per gallery person.
    A candidate within 1e-9 of the true person's similarity is ranked ahead of it."""
    cands = sorted(set(gsub.tolist()))
    missing = sorted(set(psub.tolist()) - set(cands))
    if missing:
        sys.exit(f"error: probe people without gallery frames: {missing}")
    proto = np.stack([G[gsub == c].astype(np.float32).mean(0) for c in cands])
    proto /= np.maximum(np.linalg.norm(proto, axis=1, keepdims=True), 1e-12)
    S = Pf.astype(np.float32) @ proto.T
    t = np.searchsorted(np.array(cands), psub)
    st = S[np.arange(len(S)), t]
    return (S >= st[:, None] - 1e-9).sum(1)          # the true person itself counts once


def interval(parts, seed=0):
    """95% interval of the seed-averaged rate, people resampled once for all seeds."""
    from hiride_stats import joint_cluster_boot
    return joint_cluster_boot(parts, np.random.default_rng(seed), N_BOOT)


def load_emb(path):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def protocol(e, name):
    gseq, pseq = PROTOCOLS[name]
    g, p = e["seq"] == gseq, e["seq"] == pseq
    r = ranks(e["feats"][g], e["subject"][g], e["feats"][p], e["subject"][p])
    return r, e["subject"][p], e["rows"][p]


def best_constant(subj):
    _, c = np.unique(subj, return_counts=True)
    return c.max() / c.sum()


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


def cmd_table(a):
    cells, rows, per = cells_main(a), [], {}
    for (mod, cond, how), files in sorted(cells.items()):
        for name in PROTOCOLS:
            parts, r5, rr, subj = [], [], [], None
            for seed in sorted(files):
                r, subj, _ = protocol(load_emb(files[seed]), name)
                parts.append(((r == 1).astype(float), subj))
                r5.append(np.mean(r <= 5)); rr.append(np.mean(1.0 / r))
            lo, hi = interval(parts)
            rows.append(dict(modality=mod, input=cond, network=how, protocol=name, seeds=sorted(files),
                             rank1=float(np.mean([p[0].mean() for p in parts])), lo=lo, hi=hi,
                             rank5=float(np.mean(r5)), mrr=float(np.mean(rr)), chance=1 / 28,
                             best_constant=best_constant(subj)))
            per[(mod, cond, how, name)] = dict(zip(sorted(files), parts))
    print(f"{'modality':8s} {'input':14s} {'network':18s} {'protocol':14s} rank-1 [95% interval]  rank-5   MRR")
    for r in rows:
        print(f"{r['modality']:8s} {r['input']:14s} {r['network']:18s} {r['protocol']:14s} "
              f"{100 * r['rank1']:5.1f} [{100 * r['lo']:5.1f}, {100 * r['hi']:5.1f}]  "
              f"{100 * r['rank5']:5.1f} {100 * r['mrr']:5.1f}  (chance 3.57%, best constant "
              f"{100 * r['best_constant']:.2f}%)")
    contrasts = []                               # colour minus depth, paired on identical probes
    for (mod, cond, how, name), c in sorted(per.items()):
        if mod != "rgb" or ("depth", cond, how, name) not in per:
            continue
        d = per[("depth", cond, how, name)]
        seeds = sorted(set(c) & set(d))
        parts = [(c[s][0] - d[s][0], c[s][1]) for s in seeds]
        lo, hi = interval(parts)
        diff = float(np.mean([p[0].mean() for p in parts]))
        contrasts.append(dict(input=cond, network=how, protocol=name, seeds=seeds, diff=diff, lo=lo, hi=hi,
                              per_seed=[float(p[0].mean()) for p in parts]))
        print(f"colour minus depth, {cond}, {how}, {name}: {100 * diff:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
              f"  per seed " + " ".join(f"{100 * p[0].mean():+.1f}" for p in parts))
    write_result(a.out, f"table_E{a.E}", dict(E=a.E, rows=rows, colour_minus_depth=contrasts))


# ----------------------------------------------------------------------------- run list

def run_lines(group="all"):
    """'all': the 30 runs of the depth-against-colour study; 'inputs': paper 2's other input
    manipulations, 5 seeds each as in paper 2 (60 runs, read at the pilot's E)."""
    if group == "inputs":
        return [f"--kind main --modality {m} --condition {c} --seed {s}"
                for m in MODALITIES for c in MANIP[m] for s in range(5)]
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
    r = sub.add_parser("runs", help="print the run list")
    r.add_argument("group", nargs="?", default="all", choices=("all", "inputs"))
    t = sub.add_parser("train", help="one run")
    t.add_argument("--prep", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--kind", choices=("pilot", "main"), required=True)
    t.add_argument("--fold", type=int, default=0, choices=(0, 1, 2, 3, 4))
    t.add_argument("--modality", choices=MODALITIES, required=True)
    t.add_argument("--condition", choices=ALL_INPUTS, required=True)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--ckpts", type=lambda s: tuple(int(x) for x in s.split(",")), default=CKPTS)
    t.add_argument("--init", choices=("imagenet", "random"), default="imagenet")
    t.add_argument("--no-mixed", dest="mixed", action="store_false", help="float32 (for CPU tests)")
    p = sub.add_parser("pilot")
    p.add_argument("--out", required=True)
    p = sub.add_parser("table")
    p.add_argument("--out", required=True)
    p.add_argument("--E", type=int, required=True, choices=CKPTS)
    a = ap.parse_args(argv)
    if a.cmd == "runs":
        print("\n".join(run_lines(a.group)))
    elif a.cmd == "train":
        if a.modality == "rgb" and a.condition in ("silhouette", "sil_scaled"):
            sys.exit("error: the silhouettes come from the mask alone and run with --modality depth")
        train(a)
    else:
        {"pilot": cmd_pilot, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()
