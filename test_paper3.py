"""Test of paper3.py on a small synthetic prep, with a tiny stand-in network (under a minute).

    python test_paper3.py
"""
import argparse
import glob
import json
import os
import sys
import tempfile
import time

import numpy as np

import paper3

S = 32                     # image size of the synthetic prep
CROWN = ["hw_100", "hw_800", "ht_100", "hc_100", "ha_100", "r_200_700"]   # stand-in crown-anchored bands
FAILS = []


def check(what, ok):
    print(("[PASS] " if ok else "[FAIL] ") + what)
    if not ok:
        FAILS.append(what)


def make_prep(d):
    """50 people: 000-021 Training only, 022-049 Training, Still and Walking."""
    rng = np.random.default_rng(0)
    seq, subj, sess, frame = [], [], [], []
    for p in range(50):
        s = f"{p:03d}"
        for f in range(40):
            seq.append("Training"); subj.append(s); sess.append("A"); frame.append(10 * f)
        if p >= 22:
            for name in ("Testing/Still", "Testing/Walking"):
                for f in range(12):
                    seq.append(name); subj.append(s); sess.append("B"); frame.append(10 * f)
    n = len(seq)
    man = dict(seq=np.array(seq), subject=np.array(subj), session=np.array(sess),
               frame=np.array(frame, dtype=np.int64), root=np.array(d))
    man["group"] = np.array([f"{a}|{b}" for a, b in zip(seq, subj)])
    np.savez(os.path.join(d, "manifest.npz"), **man)
    cues = np.tile([5000.0, 0.0, 0.0], (n, 1))
    clipped = (man["seq"] == "Testing/Walking") & (man["frame"] < 40)    # 4 frames per person
    cues[clipped, 2] = 1.0
    cues[(man["seq"] == "Testing/Walking") & (man["frame"] == 0), 1] = 1.0  # 1 of the 4 also cut at the top
    np.savez(os.path.join(d, "cues.npz"), cues=cues, feats=np.array(["n_person_px", "top_touch", "bot_touch"]))
    from hiride_metric import BASE_METRIC
    pid = np.array([int(x) for x in man["subject"]], dtype=np.float32)
    F = np.stack([1000 + 7 * pid * (k + 1) + rng.normal(0, 5, n) for k in range(len(BASE_METRIC) + 1)], 1)
    r1 = np.random.default_rng(1)                                       # the main draws stay as they were
    FC = np.stack([300 + 5 * pid * (k + 1) + r1.normal(0, 5, n) for k in range(len(CROWN))], 1)
    FC[np.arange(n) % 9 == 2, 0] = 0.0                                  # hw_100 not measured
    have = np.arange(n) % 10 != 3                                       # some frames have none
    EC = cues[:, 1:3]                                                   # paper 2's own edge flags
    np.savez(os.path.join(d, "metric_features.npz"), feats=np.hstack([F, FC, EC])[have].astype(np.float32),
             names=np.array(list(BASE_METRIC) + ["stand_dist_mm"] + CROWN + ["top_clip", "bot_clip"]),
             manifest_row=np.where(have)[0])
    mask = np.zeros((S, S), np.uint8); mask[6:26, 12:20] = 1
    for tag, name in (("training", "Training"), ("testing_still", "Testing/Still"),
                      ("testing_walking", "Testing/Walking")):
        rows = np.where(man["seq"] == name)[0]
        pid = np.array([int(x) for x in man["subject"][rows]])
        depth = (2000 + 30 * pid[:, None, None] + rng.integers(0, 200, (len(rows), S, S))).astype(np.uint16)
        rgb = ((pid[:, None, None, None] * 5 + rng.integers(0, 40, (len(rows), S, S, 3))) % 256).astype(np.uint8)
        np.savez(os.path.join(d, f"{tag}_index.npz"), manifest_row=rows)
        np.save(os.path.join(d, f"{tag}_depth.npy"), depth)
        np.save(os.path.join(d, f"{tag}_rgb.npy"), rgb)
        np.save(os.path.join(d, f"{tag}_mask.npy"), np.repeat(mask[None], len(rows), 0))
        mrgb = np.zeros((S, S), np.uint8); mrgb[8:24, 13:19] = 1                # a slightly different mask
        np.save(os.path.join(d, f"{tag}_maskrgb.npy"), np.repeat(mrgb[None], len(rows), 0))
    groups = sorted(set(man["group"].tolist()))
    np.save(os.path.join(d, "plate_groups.npy"), np.array(groups))
    np.save(os.path.join(d, "plates_depth.npy"), np.full((len(groups), S, S), 3500, np.uint16))
    np.save(os.path.join(d, "plates_rgb.npy"), np.full((len(groups), S, S, 3), 90, np.uint8))
    np.save(os.path.join(d, "plates_seen_depth.npy"), np.ones((len(groups), S, S), bool))
    np.save(os.path.join(d, "plates_seen_rgb.npy"), np.ones((len(groups), S, S), bool))
    json.dump({"shards_ok": True}, open(os.path.join(d, "prep_meta.json"), "w"))


def tiny_backbone(input_shape, n_classes, pretrained=True, head="gap", filters=8):
    """Stand-in for paper 2's ConvNeXt-Tiny with the same tail (pooled -> Dropout -> Dense)."""
    import tensorflow as tf
    L = tf.keras.layers
    inp = L.Input(shape=input_shape)
    x = L.GlobalAveragePooling2D()(L.Conv2D(filters, 3, strides=2, activation="relu")(inp))
    out = L.Dense(n_classes, activation="softmax")(L.Dropout(0.3)(x))
    return tf.keras.Model(inp, out)


def tiny_alexnet(input_shape, n_classes, head="gap"):
    """Stand-in for paper 2's CNN trained from scratch: 4 filters, so its runs are told apart."""
    return tiny_backbone(input_shape, n_classes, head=head, filters=4)


def train(prep, out, line, net="triplet"):
    paper3.main(["train", "--prep", prep, "--out", out, "--no-mixed", "--init", "random",
                 "--epochs", "2", "--ckpts", "1,2", "--net", net] + line.split())


def main():
    import tensorflow as tf
    import hiride_train
    hiride_train.build_convnext = tiny_backbone
    real_alexnet, hiride_train.build_alexnet = hiride_train.build_alexnet, tiny_alexnet
    paper3.CKPTS = (1, 2)
    paper3.NET = "random"
    paper3.WINDOW = 4
    paper3.N_OPEN_BOOT = 200
    check("validation folds of 22 have sizes 5, 5, 4, 4, 4",
          [len(f) for f in paper3.val_folds([f"{p:03d}" for p in range(22)])] == [5, 5, 4, 4, 4])
    G = np.array([[1, 0], [0, 1], [1, 0]], np.float32)
    r = paper3.ranks(G, np.array(["a", "b", "c"]), np.array([[1, 0]], np.float32), np.array(["a"]))
    check("a tie with another person ranks the true person second", list(r) == [2])
    check("AUROC: 1 when every enrolled score is higher, 0.5 for ties, 0 when all are lower",
          paper3.auroc([2, 3], [1]) == 1.0 and paper3.auroc([1], [1]) == 0.5 and paper3.auroc([0], [1, 2]) == 0.0)
    G2, P2 = np.array([[1, 0], [0, 1]], np.float32), np.array([[0.8, 0.6]], np.float32)
    head = (np.array([-1.0, -10.0], np.float32), 0.5)
    _, S2 = paper3.scores(G2, np.array(["a", "b"]), P2, head)
    check("Siamese scoring: the head on |probe - prototype| (-6.2 + 0.5 and -4.8 + 0.5), which can rank "
          "otherwise than the cosine",
          np.allclose(S2, [[-5.7, -4.3]]) and list(paper3.ranks(G2, np.array(["a", "b"]), P2, np.array(["a"]))) == [1]
          and list(paper3.ranks(G2, np.array(["a", "b"]), P2, np.array(["a"]), head)) == [2])
    rng = np.random.default_rng(5)
    f = rng.normal(size=(12, paper3.DIM)).astype(np.float32)
    y = np.repeat(np.arange(3), 4).astype(np.int32)
    hd = tf.keras.layers.Dense(1, bias_initializer=tf.keras.initializers.Constant(0.3))
    hd.build((None, paper3.DIM))
    got = float(paper3.pair_loss(tf.constant(f), tf.constant(y), hd))
    w, b = hd.kernel.numpy()[:, 0], float(hd.bias.numpy()[0])
    fn = f / np.linalg.norm(f, axis=1, keepdims=True)
    pos, neg = [], []
    for i in range(12):
        for j in range(i + 1, 12):
            z = float(np.abs(fn[i] - fn[j]) @ w + b)
            t = float(y[i] == y[j])
            (pos if t else neg).append(max(z, 0.0) - z * t + np.log1p(np.exp(-abs(z))))
    check("pair loss: binary cross-entropy of the head on |f1 - f2| over the 18 same-person and 48 "
          "different-person pairs i < j, the two means weighted equally",
          len(pos) == 18 and len(neg) == 48 and abs(got - 0.5 * (np.mean(pos) + np.mean(neg))) < 1e-4)
    got = float(paper3.pair_loss(tf.constant(f), tf.constant(y), None))
    pos, neg = [], []
    for i in range(12):
        for j in range(i + 1, 12):
            z = 10.0 * (float(fn[i] @ fn[j]) - 0.35)
            t = float(y[i] == y[j])
            (pos if t else neg).append(max(z, 0.0) - z * t + np.log1p(np.exp(-abs(z))))
    check("pairbce loss: without a head, binary cross-entropy of 10 (cos - 0.35) over the same 18 and 48 pairs, "
          "the two means weighted equally",
          paper3.PAIR_S == 10.0 and paper3.PAIR_COS == 0.35 and abs(got - 0.5 * (np.mean(pos) + np.mean(neg))) < 1e-4)
    base3 = rng.normal(size=(3, paper3.DIM))
    base3[1] = base3[0] + 0.3 * rng.normal(size=paper3.DIM)
    fc = (base3[y] + 1.2 * rng.normal(size=(12, paper3.DIM))).astype(np.float32)
    got = float(paper3.contrastive(tf.constant(fc), tf.constant(y)))
    nc = fc / np.linalg.norm(fc, axis=1, keepdims=True)
    dc = 1.0 - nc @ nc.T
    same = y[:, None] == y[None, :]
    pull = np.maximum(np.where(same, dc, -1e9).max(1) - 0.5, 0)
    push = np.maximum(0.8 - np.where(same, 1e9, dc).min(1), 0)
    check("contrastive loss: per image, its farthest same-person image beyond cosine distance 0.5 and its nearest "
          "different-person image within 0.8, averaged; margins 0.15 on either side of 1 - 0.35; both terms act here",
          abs(paper3.POS_MARGIN - 0.5) < 1e-12 and abs(paper3.NEG_MARGIN - 0.8) < 1e-12
          and pull.sum() > 0 and push.sum() > 0 and abs(got - float(np.mean(pull + push))) < 1e-4)
    ff, fb_, yy = tf.constant(fc), tf.constant(f), tf.constant(y)
    own = {n: float(paper3.own_loss(n, ff, fb_, yy, None))
           for n in ("triplet", "contrastive", "pairbce", "pairbce-f", "identity")}
    check("own loss of each network: triplet's on the features before the batch normalisation, contrastive's and "
          "pairbce's on the batch-normalised ones, pairbce-f pairbce's on the features before it, identity none",
          abs(own["triplet"] - float(paper3.batch_hard(ff, yy))) < 1e-6
          and abs(own["contrastive"] - float(paper3.contrastive(fb_, yy))) < 1e-6
          and abs(own["pairbce"] - float(paper3.pair_loss(fb_, yy, None))) < 1e-6
          and abs(own["pairbce-f"] - float(paper3.pair_loss(ff, yy, None))) < 1e-6
          and abs(own["pairbce-f"] - own["pairbce"]) > 1e-3 and own["identity"] == 0.0)
    sm, sh, _ = paper3.build(1, 32, 3, pretrained=False, net="siamese")
    k0 = sh.kernel.numpy()[:, 0].copy()
    mixed = np.linspace(-1, 1, paper3.DIM, dtype=np.float32)
    sh.kernel.assign(mixed[:, None])
    paper3.keep_distance(sh)
    check("Siamese head: its weights start at or below 0, and the projection after each update sets every "
          "positive weight to 0 and keeps the others",
          (k0 <= 0).all() and (k0 < 0).any() and np.array_equal(sh.kernel.numpy()[:, 0], np.minimum(mixed, 0)))
    tm, _, _ = paper3.build(1, 32, 3, pretrained=False, net="triplet")
    xb = rng.normal(size=(12, 32, 32, 1)).astype(np.float32) + 5.0
    so, to = sm(xb, training=True), tm(xb, training=True)
    fb = so[1].numpy()
    bn = sm.get_layer("bn")
    check("Siamese branch: batch normalisation without shift or scale, so in training every matching feature "
          "has zero mean over the batch; it has no trainable weight (the triplet's BNNeck has one more, its "
          "scale); both networks give [features, matching features, logits of the 3 training people]",
          np.abs(fb.mean(0)).max() < 1e-4 and not bn.center and not bn.scale
          and len(sm.trainable_variables) == len(tm.trainable_variables) - 1
          and [tuple(o.shape) for o in so] == [tuple(o.shape) for o in to] == [(12, paper3.DIM), (12, paper3.DIM), (12, 3)])
    built = [paper3.build(1, 32, 3, pretrained=False, net=n) for n in ("pairbce", "contrastive") + paper3.ABLATION_NETS]
    check("pairbce, contrastive, identity and pairbce-f: the triplet network's layers (BNNeck, same trainable "
          "weights) and no head",
          all(h is None and m.get_layer("bnneck").scale and len(m.trainable_variables) == len(tm.trainable_variables)
              for m, h, _ in built))
    splits = [(np.array([5.0, 5.0]), np.array([0, 0]), np.array([3.0]), np.array([True]), np.array([1])),
              (np.array([1.0, 2.0]), np.array([1, 1]), np.array([3.0, 0.5]), np.array([True, True]), np.array([0, 0]))]
    prep_ = paper3.held_out(splits)
    t1, f1 = paper3.open_rates(prep_, 0.5, np.ones(2))
    t2, f2 = paper3.open_rates(prep_, 0.5, np.array([2.0, 1.0]))
    t3, f3 = paper3.open_rates(prep_, 0.5, np.array([0.0, 1.0]))
    check("open-set threshold: each split's from the other split's never-enrolled probes, never its own "
          "(TPIR 1/3, FPIR 1/2); people weighted as drawn (TPIR 1/5, FPIR 4/6); a split whose held-out "
          "people all have weight 0 is left out, and an FPIR with no probe left is unknown",
          abs(t1 - 1 / 3) < 1e-12 and abs(f1 - 0.5) < 1e-12 and abs(t2 - 0.2) < 1e-12
          and abs(f2 - 4 / 6) < 1e-12 and t3 == 1.0 and np.isnan(f3))
    lines = paper3.run_lines("all", "triplet")
    check("run list: 6 pilot, 20 main, 4 untrained", len(lines) == 30
          and sum("pilot" in l for l in lines) == 6 and sum("--epochs 0" in l for l in lines) == 4)
    check("fold runs: 2 modalities x 2 arms x 4 folds x 5 seeds = 80", len(paper3.run_lines("folds", "triplet")) == 80)
    extra = paper3.run_lines("inputs", "triplet")
    check("input manipulations: 35 depth and 25 colour runs, no colour silhouette",
          len(extra) == 60 and sum("depth" in l for l in extra) == 35
          and not any("rgb" in l and "silhouette" in l or "rgb" in l and "sil_scaled" in l for l in extra))
    lists = {n: [l for g in ("all", "inputs", "rgbmask", "folds", "folds43") for l in paper3.run_lines(g, n)]
             for n in paper3.PAIR_NETS}
    check("run list of each pair-loss network (siamese, pairbce, contrastive): 26 + 60 + 15 + 80 + 40 = 221 runs, "
          "none untrained, every one with its --net",
          set(lists) == {"siamese", "pairbce", "contrastive"}
          and all(len(L) == 221 and not any("--epochs 0" in l for l in L) and all(l.endswith(f"--net {n}") for l in L)
                  for n, L in lists.items()))
    check("run lists of the ablations: depth main runs, full frame and normalised person x 5 seeds (10), and the "
          "cohort of each depth main network at epochs 5 and 10 (20)",
          all(len(paper3.run_lines("depth", n)) == 10
              and all("--kind main --modality depth" in l for l in paper3.run_lines("depth", n))
              for n in paper3.ABLATION_NETS)
          and all(len(L) == 20 and all("--modality depth" in l and "--cohort --cohort-e" in l for l in L)
                  and sum(" --cohort-e 10 " in l for l in L) == 10 and sum(" --cohort-e 5 " in l for l in L) == 10
                  for L in (paper3.run_lines("cohortdepth", n) for n in ("triplet",) + paper3.PAIR_NETS)))

    with tempfile.TemporaryDirectory() as d:
        prep, out = os.path.join(d, "prep"), os.path.join(d, "out")
        os.makedirs(prep)
        make_prep(prep)
        for m in ("depth", "rgb"):
            for k in range(3):
                train(prep, out, f"--kind pilot --fold {k} --modality {m} --condition scale_removed --seed 0")
            for c in ("full", "scale_removed"):
                for s in (0, 1):
                    train(prep, out, f"--kind main --modality {m} --condition {c} --seed {s}")
            train(prep, out, f"--kind main --modality {m} --condition full --seed 0 --epochs 0")
        for m, c in (("depth", "bg_plate"), ("depth", "sil_scaled"), ("depth", "interior_only"),
                     ("rgb", "interior_only")):
            train(prep, out, f"--kind main --modality {m} --condition {c} --seed 0")
        try:
            train(prep, out, "--kind main --modality rgb --condition silhouette --seed 0")
            check("a colour silhouette is refused", False)
        except SystemExit as x:
            check("a colour silhouette is refused", "mask alone" in str(x))
        for arm in ("one", "two"):
            for k in range(4):
                train(prep, out, f"--kind fold --fold {k} --arm {arm} --modality depth --condition scale_removed --seed 0")
        n_emb = len(glob.glob(os.path.join(out, "emb_*.npz")))
        for s in (0, 1):
            train(prep, out, f"--kind main --modality rgb --condition scale_removed --seed {s} --mask-source rgbseg")
        try:
            train(prep, out, "--kind main --modality depth --condition scale_removed --seed 0 --mask-source rgbseg")
            check("the colour mask is refused for depth", False)
        except SystemExit as x:
            check("the colour mask is refused for depth", "colour inputs" in str(x))
        n_emb = len(glob.glob(os.path.join(out, "emb_*.npz")))
        check(f"every run wrote its embeddings ({n_emb} files, expected 38 + 8 fold runs x 2 + 2 colour-mask "
              f"runs x 2 = 58)", n_emb == 58)
        for m in ("depth", "rgb"):
            for k in range(3):
                train(prep, out, f"--kind pilot --fold {k} --modality {m} --condition scale_removed --seed 0", "siamese")
            for s in (0, 1):
                train(prep, out, f"--kind main --modality {m} --condition scale_removed --seed {s}", "siamese")
        for arm in ("one", "two"):
            for k in range(4):
                train(prep, out, f"--kind fold --fold {k} --arm {arm} --modality depth --condition scale_removed "
                                 f"--seed 0", "siamese")
        for n in ("pairbce", "contrastive"):
            for m in ("depth", "rgb"):
                for k in range(3):
                    train(prep, out, f"--kind pilot --fold {k} --modality {m} --condition scale_removed --seed 0", n)
            for s in (0, 1):
                train(prep, out, f"--kind main --modality depth --condition scale_removed --seed {s}", n)
        for n in paper3.OTHER_NETS:
            try:
                train(prep, out, "--kind main --modality depth --condition full --seed 0 --epochs 0", n)
                check(f"an untrained {n} run is refused", False)
            except SystemExit as x:
                check(f"an untrained {n} run is refused", "no loss of its own" in str(x))
        s0 = paper3.load_emb(os.path.join(out, "emb_main_depth_scale_removed_random-siamese_s0_e2.npz"))
        t0 = paper3.load_emb(os.path.join(out, "emb_main_depth_scale_removed_random_s0_e2.npz"))
        check("a Siamese run writes its own files, embeds the same frames and stores its head at every checkpoint",
              np.array_equal(s0["rows"], t0["rows"]) and s0["head_w"].shape == (paper3.DIM,) and "head_w" not in t0
              and "head_b" in paper3.load_emb(os.path.join(out, "emb_main_depth_scale_removed_random-siamese_s0_e1.npz"))
              and os.path.exists(os.path.join(out, "w_main_depth_scale_removed_random-siamese_s0_e2.weights.h5")))
        hw = [paper3.load_emb(p)["head_w"] for p in sorted(glob.glob(os.path.join(out, "emb_*-siamese_*.npz")))]
        check("the Siamese head keeps its weights at or below 0: in every Siamese run at every checkpoint each "
              "stored head weight is at most 0, and some are below 0",
              len(hw) > 0 and all((w <= 0).all() and (w < 0).any() for w in hw))
        own = (("random", "triplet"), ("random-siamese", "pair"), ("random-pairbce", "pair"),
               ("random-contrastive", "pair"))
        logs = {n: json.load(open(sorted(glob.glob(os.path.join(out, f"run_main_depth_scale_removed_{n}_s0_*.json")))[-1]))
                for n, _ in own}
        check("each network logs its own loss and the identification loss per epoch, and the loss it is trained "
              "on is their sum",
              all(len(logs[n][k]) == len(logs[n]["identity"]) == len(logs[n]["epochs"]) == 2 for n, k in own)
              and "pair" not in logs["random"] and all("triplet" not in logs[n] for n, _ in own[1:])
              and all(abs(t - u - v) < 1e-5 and v > 0.1 for n, k in own
                      for t, u, v in zip(logs[n]["epochs"], logs[n][k], logs[n]["identity"])))
        nh = [paper3.load_emb(p) for n in ("pairbce", "contrastive")
              for p in sorted(glob.glob(os.path.join(out, f"emb_*_random-{n}_s*_e*.npz")))]
        check("pairbce and contrastive runs write their own files (6 pilot and 2 main runs x 2 checkpoints each) "
              "and store no head",
              len(nh) == 2 * 8 * 2 and not any("head_w" in e for e in nh))
        from hiride_train import open_shards
        sw, _, _ = paper3.build(1, S, 22, pretrained=False, net="siamese")
        sw.load_weights(os.path.join(out, "w_main_depth_scale_removed_random-siamese_s0_e2.weights.h5"))
        Xs = paper3.load_images(open_shards(prep, "depth"), None, paper3.load_prep(prep)[0], s0["rows"][:16],
                                argparse.Namespace(modality="depth", condition="scale_removed"), dtype=np.float16)
        check("the stored Siamese features are the saved network's batch-normalised features, L2-normalised",
              np.allclose(paper3.embed(paper3.match_features(sw), Xs), s0["feats"][:16].astype(np.float32), atol=1e-2))
        a1 = paper3.load_emb(os.path.join(out, "emb_main_rgb_scale_removed_random_s0_e2.npz"))
        a2 = paper3.load_emb(os.path.join(out, "emb_main_rgb_scale_removed-rgbmask_random_s0_e2.npz"))
        check("the colour-mask run embeds the same frames under its own name, with other features",
              np.array_equal(a1["rows"], a2["rows"]) and not np.allclose(a1["feats"], a2["feats"]))
        man, keep = paper3.load_prep(prep)
        A1 = paper3.training_people(man, keep, argparse.Namespace(kind="fold", fold=0, arm="one"))
        A2 = paper3.training_people(man, keep, argparse.Namespace(kind="fold", fold=0, arm="two"))
        check("fold arms: the same 21 people with equal frames, two sessions half and half in arm two",
              len(A1) == 21 and sorted(A1) == sorted(A2)
              and all(sum(map(len, A1[s])) == sum(map(len, A2[s])) for s in A1)
              and all(len(A2[s]) == 2 and len(A2[s][0]) == len(A2[s][1]) for s in A2)
              and all(set(man["session"][A2[s][1]]) == {"B"} for s in A2))
        e = paper3.load_emb(os.path.join(out, "emb_fold0_two_depth_scale_removed_random_s0_e2.npz"))
        held = paper3.test_folds(paper3.people(man)[1])[0]
        check("fold gallery: 7 held-out people and 21 single-session people; probes only the 7",
              len(set(e["subject"][e["seq"] == "Training"])) == 28
              and set(e["subject"][e["seq"] != "Training"]) == set(held)
              and not set(held) & set(A1))
        e = paper3.load_emb(os.path.join(out, "emb_main_depth_scale_removed_random_s0_e2.npz"))
        check("main embeddings cover all eligible frames of the 28 and are unit length",
              len(e["rows"]) == 28 * 64 and np.allclose(np.linalg.norm(e["feats"].astype(np.float32), axis=1), 1, atol=1e-2))
        p = paper3.load_emb(os.path.join(out, "emb_pilot0_depth_scale_removed_random_s0_e2.npz"))
        check("pilot embeds only held-out training people, gallery before probes",
              set(p["subject"]) <= {f"{i:03d}" for i in range(22)} and {"g", "p"} == set(p["role"]))
        before = sorted(os.listdir(out))
        train(prep, out, "--kind main --modality depth --condition full --seed 0")
        check("a finished run is skipped and nothing is rewritten", sorted(os.listdir(out)) == before)
        paper3.main(["pilot", "--out", out])
        paper3.main(["table", "--out", out, "--E", "2"])
        res = {os.path.basename(f).split("_2")[0]: json.load(open(f))
               for f in glob.glob(os.path.join(out, "*_20*.json")) if not os.path.basename(f).startswith("run_")}
        check("pilot and table each wrote a result", {"pilot", "table_E2_frame"} <= set(res))
        pl = res.get("pilot", {})
        check("pilot: all four networks with their E, and the one that identifies better named",
              set(pl.get("networks", {})) == {"random", "random-siamese", "random-pairbce", "random-contrastive"}
              and pl.get("better") in pl.get("networks", {})
              and all(n["E"] in (1, 2) for n in pl.get("networks", {}).values()))
        t = res.get("table_E2_frame", {})
        rows = t.get("rows", [])
        check("table: 11 cells x 4 protocols, rates within [0, 1]",
              len(rows) == 44 and all(0 <= r["rank1"] <= 1 and 0 <= r["lo"] <= r["hi"] <= 1 for r in rows))
        cm = t.get("colour_minus_depth", [])
        check("colour minus depth for 5 input-network pairs x 4 protocols (colour with its own mask against "
              "depth's normalised person included), none for depth-only inputs",
              len(cm) == 20 and not any(c["input"] in ("bg_plate", "sil_scaled") for c in cm)
              and sum(c["input"] == "scale_removed-rgbmask" for c in cm) == 4
              and sum(c["input"] == "interior_only" for c in cm) == 4)

        def latest(prefix):
            return json.load(open(sorted(glob.glob(os.path.join(out, prefix + "_20*.json")))[-1]))

        paper3.main(["table", "--out", out, "--E", "2", "--E-siamese", "2"])
        ts = latest("table_E2_S2_frame")
        pmt = ts["pair_minus_triplet"]
        check("table with the pair-loss networks: 15 cells x 4 protocols; minus triplet for siamese's 2 cells and "
              "the 1 cell of pairbce and of contrastive, x 4 protocols",
              len(ts["rows"]) == 60 and sum(r["network"] == "random-siamese" for r in ts["rows"]) == 8
              and sum(r["network"] == "random-pairbce" for r in ts["rows"]) == 4
              and [sum(c["network"] == f"random-{n}" for c in pmt) for n in paper3.PAIR_NETS] == [8, 4, 4]
              and all(0 <= r["rank1"] <= 1 for r in ts["rows"]))

        def units(t):
            return {(r["modality"], r["input"], r["network"], r["protocol"]): r["n_units"] for r in t["rows"]}

        base = units(t)
        k = ("depth", "scale_removed", "random", "cross")
        paper3.main(["table", "--out", out, "--E", "2", "--unit", "window"])
        w = latest("table_E2_window")
        check("windows of 4 synthetic frames: 3 per Walking recording, 28 x 3 = 84 units",
              units(w)[k] == 84 and all(0 <= r["rank1"] <= 1 for r in w["rows"]))
        paper3.main(["table", "--out", out, "--E", "2", "--unit", "recording"])
        check("whole recordings: one unit per probe person (28)", units(latest("table_E2_recording"))[k] == 28)
        paper3.main(["table", "--out", out, "--E", "2", "--prep", prep, "--full-body"])
        fb = units(latest("table_E2_frame_fullbody"))
        check("full-body probes drop the 4 clipped Walking frames per person (336 -> 224)",
              base[k] == 336 and fb[k] == 224 and fb[("depth", "scale_removed", "random", "same_reversed")] == 336)
        paper3.main(["table", "--out", out, "--E", "2", "--prep", prep, "--measure"])
        paper3.main(["table", "--out", out, "--E", "2", "--prep", prep, "--measure-only"])
        mo = latest("table_E2_frame_only")
        check("the synthetic measurements identify people: measurements alone above 50% across sessions",
              all(r["rank1"] > 0.5 for r in mo["rows"] if r["protocol"] == "cross"))
        m = latest("table_E2_frame_measure")
        check("adding the measurements raises the trained depth network across sessions",
              {(r["modality"], r["input"], r["network"], r["protocol"]): r["rank1"] for r in m["rows"]}[k]
              > {(r["modality"], r["input"], r["network"], r["protocol"]): r["rank1"] for r in t["rows"]}[k])
        for extra in ([], ["--measure-only"]):
            paper3.main(["table", "--out", out, "--E", "2", "--prep", prep, "--measure" if not extra else extra[0],
                         "--measure-on", "full-body", "--measure-match", "nearest", "--unit", "window", "--full-body"])
        nm = latest("table_E2_window_fullbody_measure_on-fullbody_nearest")
        no = latest("table_E2_window_fullbody_on-fullbody_nearest_only")
        ex = paper3.Extra(prep, True)
        g = np.array([0, 0, 0, 1, 1]); G = np.array([[0.0, 0], [1, 0], [5, 0], [2, 0], [9, 9]])
        Sk = paper3.measure_scores(G, np.arange(5), g, np.array([0]), np.array([0, 1]), k=2)
        check("--measure-match nearest: mean distance to the k nearest enrolment frames (0 and 1 for candidate "
              "0, 2 and 12.73 for candidate 1); same rows as the median table, a nearest-minus-median contrast "
              "per cell and protocol; measurements alone still above 50% across sessions",
              np.allclose(Sk, [[-0.5, -(2 + np.hypot(9, 9)) / 2]])
              and len(nm["rows"]) == len(no["rows"]) > 0 and len(nm["nearest_minus_median"]) == len(nm["rows"])
              and all(r["rank1"] > 0.5 for r in no["rows"] if r["protocol"] == "cross"))
        for extra in ([], ["--measure-only"]):
            paper3.main(["table", "--out", out, "--E", "2", "--prep", prep, "--measure" if not extra else extra[0],
                         "--measure-on", "full-body", "--measure-match", "nearest", "--measure-weights", "two-day",
                         "--unit", "window", "--full-body"])
        tw = latest("table_E2_window_fullbody_measure_on-fullbody_nearest_twoday")
        tow = latest("table_E2_window_fullbody_on-fullbody_nearest_twoday_only")
        # toy: b first session 0, 0, 3 (median 0, mean 1), second 2, 4 -> 10; c 10 then 11 -> 1; a 0 then 1 -> 1.
        # Fold 0 (a held out) from b and c with equal weight: 5.5 (the mean instead of the median: 3; frames
        # pooled instead of people: 7); fold 1 (b, c held out) from a: 1
        T, Wk = "Training", "Testing/Walking"
        W1 = paper3.two_day_weights(np.array([[0.0], [0], [3], [2], [4], [10], [11], [0], [1]]), np.ones(9, bool),
                                    np.array(list("bbbbbccaa")), np.array([T, T, T, Wk, Wk, T, Wk, T, Wk]),
                                    np.array(list("AAABBABAB")), [["a"], ["b", "c"]])
        man_t, keep_t = paper3.load_prep(prep)
        folds_t = paper3.test_folds(paper3.people(man_t)[1])
        Mp = ex.M.copy()            # fold 0's second session (column 0) and first session (column 1) changed:
        in0 = np.isin(man_t["subject"], folds_t[0])          # fold 0's weights stay, the other folds' move
        Mp[in0 & (man_t["session"] == "B"), 0] += 50.0
        Mp[in0 & (man_t["seq"] == T), 1] += 50.0
        Wp = paper3.two_day_weights(Mp, keep_t & ex.full_body, man_t["subject"], man_t["seq"], man_t["session"], folds_t)
        o_two = argparse.Namespace(unit="frame", full_body=False, measure=False, measure_only=True,
                                   measure_on="full-body", measure_weights="two-day")
        St, cT, psT, prT = paper3.unit_scores(e, T, Wk, o_two, ex)
        gT = (e["seq"] == T) & ex.full_body[e["rows"]]
        own = []                    # every fold's probes with its own weights, not with the next fold's
        for f in range(4):
            fk = np.isin(psT, folds_t[f]) & ex.full_body[prT]
            sc = lambda w: paper3.standardise(paper3.measure_scores(ex.M * w, e["rows"][gT], e["subject"][gT], prT[fk], cT))
            own.append(fk.sum() > 0 and np.allclose(St[fk], sc(ex.W[f])) and not np.allclose(St[fk], sc(ex.W[(f + 1) % 4])))
        key = lambda r: (r["modality"], r["input"], r["network"], r["protocol"])
        eq_t, eq_o = {key(r): r["rank1"] for r in nm["rows"]}, {key(r): r["rank1"] for r in no["rows"]}
        tw_r, tow_r = {key(r): r["rank1"] for r in tw["rows"]}, {key(r): r["rank1"] for r in tow["rows"]}
        ref_ok = all(abs(tw_r[key(c)] - c["diff"] - eq_t[key(c)]) < 1e-9 for c in tw["two_day_minus_equal"]) \
            and all(abs(tow_r[key(c)] - c["diff"] - eq_o[key(c)]) < 1e-9 for c in tow["two_day_minus_equal"])
        check("--measure-weights two-day: one over the root of the mean squared second-session difference from the "
              "person's first-session median, averaged over the people of the other folds (1/sqrt(5.5) and 1 in "
              "the toy); changing fold 0's first or second session leaves fold 0's weights as they were and moves "
              "the others; every fold's probes scored with its own weights, not the next fold's; the two-day-minus-"
              "equal contrast is the difference from the equal-weight nearest table, per cell and protocol; "
              "measurements alone still above 50% across sessions",
              np.allclose(W1[0], [1 / np.sqrt(5.5)]) and np.allclose(W1[1], [1.0])
              and set(ex.W) == {0, 1, 2, 3} and np.allclose(Wp[0], ex.W[0])
              and all(not np.allclose(Wp[f][:2], ex.W[f][:2]) for f in (1, 2, 3)) and all(own)
              and set(tw_r) == set(tow_r) == set(eq_t) and ref_ok
              and len(tw["two_day_minus_equal"]) == len(tw["rows"]) == len(tw["nearest_minus_median"])
              and all(r["rank1"] > 0.5 for r in tow["rows"] if r["protocol"] == "cross"))
        # window against window (the goal's measure)
        two28_t = sorted(set(e["subject"][e["seq"] != T].tolist()))
        PW = paper3.pair_weights(ex, two28_t)
        learn01 = sorted(set(two28_t) - set(folds_t[0]) - set(folds_t[1]))
        fbE = ex.full_body[e["rows"]]
        ws, wb = paper3.window_blocks(e, fbE, Wk, two28_t)
        o_win = argparse.Namespace(unit="window", full_body=True, measure=False, measure_only=False, measure_on="all")
        uw = paper3.unit_scores(e, T, Wk, o_win, ex)
        Wc = paper3.window_codes(e["feats"], wb[:1])
        f0 = e["feats"][wb[0]].astype(np.float64)
        m0 = f0 / np.linalg.norm(f0, axis=1, keepdims=True)
        gsw, gbw = paper3.window_blocks(e, fbE, T, two28_t)
        fgw = np.array([{s: f for f, h in enumerate(folds_t) for s in h}[s] for s in gsw])
        fpw = np.array([{s: f for f, h in enumerate(folds_t) for s in h}[s] for s in ws])
        Sw = (paper3.window_codes(e["feats"], gbw) @ paper3.window_codes(e["feats"], wb).T).astype(np.float64)
        impw = gsw[:, None] != ws[None, :]
        Zw = paper3.znorm_by_others(Sw, fgw, fpw, impw)
        inv0 = (fgw == 0)[:, None] | (fpw == 0)[None, :]
        Sw2 = Sw.copy()
        Sw2[inv0] += 5.0             # every pair with a fold-0 person moved by 5
        dZ = paper3.znorm_by_others(Sw2, fgw, fpw, impw) - Zw
        fpw_of = paper3.fold_pairs(fgw, fpw)
        own0 = [k for k in fpw_of if 0 in k]   # their standardisation never uses fold 0: they move by 5 / SD alone
        own0_ok = len(own0) == 4 and all(np.allclose(dZ[fpw_of[k]], dZ[fpw_of[k]][0]) and dZ[fpw_of[k]][0] > 0
                                         for k in own0)
        k23 = fpw_of[(2, 3)]
        paper3.main(["winpairs", "--out", out, "--E", "2", "--prep", prep])
        wp = latest("winpairs_E2_w4")
        paper3.main(["winpairs", "--out", out, "--E", "2", "--prep", prep, "--window", "2"])
        wp3 = latest("winpairs_E2_w2")
        w3 = len(paper3.window_blocks(e, fbE, Wk, two28_t, 2)[1])
        wkey = lambda r: (r["modality"], r["input"], r["network"], r["protocol"], r["scoring"])
        wrows = {wkey(r): r for r in wp["rows"]}
        wcells = {k[:3] for k in wrows}
        added = [c for c in wp["contrasts"] if c["contrast"] == "measurements added"]
        parts_w = dict(
            weights_one_fold=all(np.allclose(PW[(f, f)], ex.W[f]) for f in range(4)) and len(PW) == 10,
            weights_two_folds=bool(np.allclose(PW[(0, 1)], paper3.drift_weights(ex.M, *ex.drift_rows, learn01))),
            windows_as_table=bool(np.array_equal(ws, uw[2]) and len(wb) == len(uw[2])),
            code_is_mean=bool(np.allclose(Wc[0], m0.mean(0) / np.linalg.norm(m0.mean(0)), atol=1e-5)),
            reference_without_own_folds=bool(own0_ok and k23.any() and not np.allclose(dZ[k23], 0)),
            rows=len(wrows) == len(wcells) * 4 * 5 and len(wcells) > 0,
            window_option=wp3["window"] == 2 and w3 > len(wb)
            and any(r["probe_windows"] == w3 for r in wp3["rows"] if r["protocol"] == "cross"),
            ranges=all(0 <= r["lo"] <= r["hi"] <= 1 and 0 <= r["auroc"] <= 1 and r["tar_far10"] >= r["tar_far1"]
                       for r in wp["rows"]),
            added=len(added) == len(wcells) * 4
            and all(abs(c["diff"] - wrows[(c["modality"], c["input"], c["network"], c["protocol"],
                                           "network + measurements")]["auroc"]
                        + wrows[(c["modality"], c["input"], c["network"], c["protocol"], "network")]["auroc"]) < 1e-9
                    for c in added))
        print("window against window, each part:", parts_w, "windows", len(wb), len(uw[2]), "dZ per fold pair with 0:",
              {k: (float(dZ[fpw_of[k]].min()), float(dZ[fpw_of[k]].max())) for k in own0})
        check("window against window: the pair weights of one fold equal --measure-weights two-day's, those of "
              "two folds come from the people outside both; the probe windows are the table's window units; a "
              "window's code is the normalised mean of its normalised frames; moving every pair with a fold-0 person "
              "by 5 moves the standardised score of each pair with a fold-0 person by one constant per fold pair "
              "(its reference never holds fold 0) and moves the fold-2-3 pairs (whose reference does); every cell "
              "has 4 protocols x 5 scorings, AUROC inside [0, 1], more accepted at 10% than at 1% false accepts, "
              "and 'measurements added' is the difference of the two rows", all(parts_w.values()))
        Agw, Apw = paper3.window_measures(ex.M, e["rows"], gbw), paper3.window_measures(ex.M, e["rows"], wb)
        Zm = paper3.measure_two_day_z(Agw, Apw, fgw, fpw, impw, PW)
        PW3 = dict(PW)
        PW3[(2, 3)] = PW[(2, 3)] * (1 + np.arange(len(PW[(2, 3)])))      # other relative weights for folds 2 and 3
        Zm3 = paper3.measure_two_day_z(Agw, Apw, fgw, fpw, impw, PW3)
        sel01, k23 = fpw_of[(0, 1)], fpw_of[(2, 3)]
        S01 = paper3.measure_pair_scores(Agw, Apw, PW[(0, 1)])
        ref01 = S01[impw & ~np.isin(fgw, [0, 1])[:, None] & ~np.isin(fpw, [0, 1])[None, :] & np.isfinite(S01)]
        check("two-day measurements, window against window (measure_two_day_z): a fold-0-1 pair is its score with the "
              "weights learnt without folds 0 and 1, standardised by the different-person pairs of folds 2 and 3 "
              "scored with those same weights; other weights for folds 2 and 3 move only the fold-2-3 pairs",
              sel01.any() and np.allclose(Zm[sel01], np.nan_to_num((S01[sel01] - ref01.mean()) / ref01.std()))
              and np.allclose(Zm3[~k23], Zm[~k23]) and not np.allclose(Zm3[k23], Zm[k23]))
        # network features, toy: b first session (0.6, 0.8) and (0.6, -0.8), normalised mean (1, 0) (not
        # normalised: (0.6, 0)), second (0.6, 0.8) -> (0.16, 0.64); c prototype (0, 1), second (0, 1) and
        # (0.6, 0.8) -> (0.18, 0.02); fold 0 from b and c: (0.17, 0.33) (frames pooled instead: (0.173, 0.227));
        # fold 1 from a: prototype (1, 0), second (0.8, 0.6) -> (0.04, 0.36), its second (0, 1) not in Bok
        Wn = paper3.net_two_day_weights(np.array([[0.6, 0.8], [0.6, -0.8], [0.6, 0.8], [0, 1], [0, 1], [0.6, 0.8],
                                                  [1, 0], [0.8, 0.6], [0, 1]]), np.array(list("bbbcccaaa")),
                                        np.array([T, T, Wk, T, Wk, Wk, T, Wk, Wk]), np.arange(9) != 8,
                                        [["a"], ["b", "c"]])
        gN, pN, fbN = e["seq"] == T, e["seq"] == Wk, ex.full_body[e["rows"]]
        Wnet = paper3.net_two_day_weights(e["feats"], e["subject"], e["seq"], np.ones(len(e["rows"]), bool), folds_t)
        Wfb = paper3.net_two_day_weights(e["feats"], e["subject"], e["seq"], fbN, folds_t)

        def cos_w(w, psel):
            Fw = e["feats"].astype(np.float32) * w
            Fw /= np.linalg.norm(Fw, axis=1, keepdims=True)
            return paper3.scores(Fw[gN], e["subject"][gN], Fw[psel])[1]
        own_n = []                  # all probe frames, and full-body probes with weights from full-body frames
        for fb, Wx in ((False, Wnet), (True, Wfb)):
            o_nw = argparse.Namespace(unit="frame", full_body=fb, measure=False, measure_only=False, measure_on="all",
                                      net_weights="two-day")
            Sw, _, psW, _ = paper3.unit_scores(e, T, Wk, o_nw, ex)
            for f in range(4):
                fk, ps = np.isin(psW, folds_t[f]), pN & np.isin(e["subject"], folds_t[f]) & (fbN if fb else True)
                gap = lambda w: float(np.abs(Sw[fk] - cos_w(w, ps)).max()) if fk.any() else np.inf
                own_n.append((fb, f, int(fk.sum()), gap(Wx[f]), gap(Wx[(f + 1) % 4])))
        print("net weights (full-body, fold, probes, largest gap to own weights, to the next fold's):", own_n)
        print("net weights: largest weight", float(Wnet[0].max()), "median", float(np.median(Wnet[0])),
              "full-body minus all frames, largest", float(np.abs(Wfb[0] - Wnet[0]).max()))
        paper3.main(["table", "--out", out, "--E", "2", "--prep", prep, "--measure", "--measure-on", "full-body",
                     "--measure-match", "nearest", "--measure-weights", "two-day", "--net-weights", "two-day",
                     "--unit", "window", "--full-body"])
        tnw = latest("table_E2_window_fullbody_measure_on-fullbody_nearest_twoday_nettwoday")
        tnw_r = {key(r): r["rank1"] for r in tnw["rows"]}
        check("--net-weights two-day, toy: one over the root of each feature's mean squared second-session difference "
              "from the person's normalised first-session prototype, averaged over the people of the other folds "
              "(1/sqrt(0.17), 1/sqrt(0.33); 5, 1/0.6, a second-session frame outside Bok left out)",
              np.allclose(Wn[0], 1 / np.sqrt([0.17, 0.33])) and np.allclose(Wn[1], [5, 1 / 0.6]))
        check("--net-weights two-day: every fold's probes scored with exactly its own weights (gap below 1e-9) and "
              "not the next fold's (a larger gap: the toy network's features barely vary within a person, so its "
              "weights are near 1e4 and another fold's move the cosines by about 1e-6), with and without --full-body",
              all(n > 0 and own < 1e-9 and nxt > own for _, _, n, own, nxt in own_n))
        check("--net-weights two-day: with --full-body the weights come from full-body second-session frames and "
              "differ from all frames'; the folds are the measurement weights'",
              not np.allclose(Wfb[0], Wnet[0])
              and paper3.test_folds(sorted(set(e["subject"][e["seq"] != T].tolist()))) == folds_t)
        check("--net-weights two-day: the two-day-network-minus-equal contrast is the difference from the table with "
              "equal network weights, per cell and protocol",
              set(tnw_r) == set(tw_r) and len(tnw["net_two_day_minus_equal"]) == len(tnw["rows"])
              and all(abs(tnw_r[key(c)] - c["diff"] - tw_r[key(c)]) < 1e-9 for c in tnw["net_two_day_minus_equal"]))
        # day directions, toy: b (0, 1) -> (2, 1), c (0, 3) -> (2, 4): shifts (2, 0) and (2, 1), not centred, so
        # the strongest direction is (0.9665, 0.2566) (centred it would be (0, 1)); removing it leaves (3, 4) as
        # the perpendicular (-0.2566, 0.9665)
        Vd = paper3.day_directions(np.array([[0.0, 1], [2, 1], [0, 3], [2, 4]]), np.array(list("bbcc")),
                                   np.array([T, Wk, T, Wk]), np.ones(4, bool), ["b", "c"])
        bump = 0.3 * np.sin(np.arange(e["feats"].shape[1], dtype=np.float32))
        in0 = np.isin(e["subject"], folds_t[0])
        F2 = e["feats"].astype(np.float32)          # fold 0's second session changed
        F2[in0 & (e["seq"] != T)] += bump
        F3 = e["feats"].astype(np.float32)          # fold 0's first session changed
        F3[in0 & (e["seq"] == T)] += bump
        V0, r0 = paper3.nap_choice(e["feats"], e, T, Wk, fbN, folds_t, 0)
        same0 = all(np.array_equal(V0, Vx) and r0 == rx for Vx, rx in
                    (paper3.nap_choice(Fx, e, T, Wk, fbN, folds_t, 0) for Fx in (F2, F3)))
        moved1 = not np.allclose(paper3.nap_choice(e["feats"], e, T, Wk, fbN, folds_t, 1)[0],
                                 paper3.nap_choice(F2, e, T, Wk, fbN, folds_t, 1)[0])
        o_np = argparse.Namespace(unit="frame", full_body=True, measure=False, measure_only=False, measure_on="all",
                                  net_project="two-day")
        nap_was, paper3.NAP_R = paper3.NAP_R, (2,)  # two directions removed in every fold, so V is exercised
        Sp, _, psP, _ = paper3.unit_scores(e, T, Wk, o_np, ex)
        choice = [paper3.nap_choice(e["feats"], e, T, Wk, fbN, folds_t, f) for f in range(4)]
        paper3.NAP_R = nap_was

        def proj_scores(Vr, ps):
            return paper3.scores(paper3.projected(e["feats"][gN], *Vr), e["subject"][gN],
                                 paper3.projected(e["feats"][ps], *Vr))[1]
        own_p = []
        for f in range(4):
            fk, ps = np.isin(psP, folds_t[f]), pN & np.isin(e["subject"], folds_t[f]) & fbN
            own_p.append(fk.sum() > 0 and choice[f][1] == 2
                         and float(np.abs(Sp[fk] - proj_scores(choice[f], ps)).max()) < 1e-9
                         and float(np.abs(Sp[fk] - proj_scores(choice[(f + 1) % 4], ps)).max()) > 0)
        paper3.main(["table", "--out", out, "--E", "2", "--prep", prep, "--measure", "--measure-on", "full-body",
                     "--measure-match", "nearest", "--measure-weights", "two-day", "--net-project", "two-day",
                     "--unit", "window", "--full-body"])
        tnp = latest("table_E2_window_fullbody_measure_on-fullbody_nearest_twoday_netproj")
        tnp_r = {key(r): r["rank1"] for r in tnp["rows"]}
        print("day directions chosen in the toy table (windows of 4):", tnp["nap_chosen"])
        try:
            paper3.main(["table", "--out", out, "--E", "2", "--net-weights", "two-day", "--net-project", "two-day"])
            both = False
        except SystemExit:
            both = True
        check("--net-project two-day: the day-change directions are the singular vectors of the people's mean "
              "second-session minus first-session features, not centred (toy: (0.9665, 0.2566); (3, 4) becomes "
              "(-0.2566, 0.9665)); fold 0's directions and number chosen do not move when fold 0's first or second "
              "session changes, fold 1's directions do; every fold's probes scored with its own directions, not the "
              "next fold's (two removed); the table's day-directions-removed-minus-none contrast is the difference "
              "from the table without, per cell and protocol; some fold chose to remove directions; not together "
              "with --net-weights two-day",
              np.allclose(np.abs(Vd[0]), [0.9665, 0.2566], atol=1e-3)
              and np.allclose(paper3.projected(np.array([[3.0, 4]]), Vd, 1), [[-0.2566, 0.9665]], atol=1e-3)
              and np.allclose(paper3.projected(np.array([[3.0, 4]]), Vd, 0), [[0.6, 0.8]])
              and same0 and moved1 and all(own_p)
              and set(tnp_r) == set(tw_r) and len(tnp["net_project_minus_none"]) == len(tnp["rows"])
              and all(abs(tnp_r[key(c)] - c["diff"] - tw_r[key(c)]) < 1e-9 for c in tnp["net_project_minus_none"])
              and all(c["directions"] in paper3.NAP_R for c in tnp["nap_chosen"])
              and any(c["directions"] > 0 for c in tnp["nap_chosen"]) and both)
        o_net = argparse.Namespace(unit="frame", full_body=False, measure=False, measure_only=False, measure_on="all")
        o_fb = argparse.Namespace(unit="frame", full_body=False, measure=True, measure_only=False, measure_on="full-body")
        Sn, _, _, prow = paper3.unit_scores(e, "Training", "Testing/Walking", o_net, ex)
        Sg = paper3.unit_scores(e, "Training", "Testing/Walking", o_fb, ex)[0]
        fbp = ex.full_body[prow]
        check("measurements on full-body frames: every probe frame kept (336); a clipped frame keeps the network's "
              "standardised score alone, a full-body frame gets the measurements added; with the measurements "
              "loaded but not asked for, the network's raw cosine",
              len(Sg) == 336 and (~fbp).sum() == 112 and np.allclose(Sg[~fbp], paper3.standardise(Sn[~fbp]))
              and not np.allclose(Sg[fbp], paper3.standardise(Sn[fbp]))
              and np.allclose(Sn, paper3.scores(e["feats"][e["seq"] == "Training"], e["subject"][e["seq"] == "Training"],
                                                e["feats"][e["seq"] == "Testing/Walking"])[1]))
        g_w, p_s = e["seq"] == "Testing/Walking", e["seq"] == "Testing/Still"
        gm = g_w & ex.full_body[e["rows"]]
        want = paper3.standardise(paper3.measure_scores(ex.M, e["rows"][gm], e["subject"][gm], e["rows"][p_s],
                                                        np.array(sorted(set(e["subject"][g_w].tolist())))))
        Sr = paper3.unit_scores(e, "Testing/Walking", "Testing/Still", o_fb, ex)[0]
        Srn = paper3.unit_scores(e, "Testing/Walking", "Testing/Still", o_net, ex)[0]
        check("measurements on full-body frames: the gallery's measurement prototypes leave out its clipped frames "
              "(Walking as gallery, 4 clipped per person)",
              gm.sum() == g_w.sum() - 112 and np.allclose(Sr - paper3.standardise(Srn), want))
        check("crown bands: valid where the crown is in view and the band lies wholly above the lowest visible "
              "point (offset + 40 mm <= stature); nothing where stature is unknown or the crown is cut",
              np.array_equal(paper3.crown_valid(["hw_100", "r_200_700", "hc_800"], np.array([600, 800, np.nan, 2000.0]),
                                                np.array([True, True, True, False])),
                             [[True, False, False], [True, True, False], [False] * 3, [False] * 3]))
        Xw = np.array([[1.0, 0.0], [3.0, 2.0], [10.0, 5.0], [14.0, 7.0]])
        okw = np.ones((4, 2), bool); okw[3, 1] = False
        check("within-person scale: 0.0 and invalid values become NaN; each column over its pooled within-person SD "
              "(1 where it is 0)",
              np.allclose(paper3.within_scaled(Xw, okw, np.ones(4, bool), np.array(["a", "a", "b", "b"])),
                          [[1 / np.sqrt(2.5), np.nan], [3 / np.sqrt(2.5), 2], [10 / np.sqrt(2.5), 5],
                           [14 / np.sqrt(2.5), np.nan]], equal_nan=True))
        Xc = np.array([[0, 0, 1], [3, np.nan, 1], [0, 4, np.nan], [np.nan] * 3])
        check("clip distance: only the columns the probe and every candidate have (column 1 dropped for all, b "
              "lacks it); a probe without any gets zeros",
              np.allclose(paper3.clip_scores(Xc, np.array([0, 1]), np.array(["a", "b"]), np.array([2, 3]),
                                             np.array(["a", "b"])), [[0, -3], [0, 0]]))
        man_ = np.load(os.path.join(prep, "manifest.npz"), allow_pickle=False)
        cu = np.load(os.path.join(prep, "cues.npz"), allow_pickle=False)
        mf = np.load(os.path.join(prep, "metric_features.npz"), allow_pickle=False)
        have = np.zeros(len(man_["frame"]), bool); have[mf["manifest_row"]] = True
        top = cu["cues"][:, 1] > 0
        hw_sent = np.zeros(len(have), bool)
        hw_sent[mf["manifest_row"][mf["feats"][:, list(mf["names"]).index("hw_100")] == 0]] = True
        r22 = np.isin(man_["subject"], [f"{i:03d}" for i in range(22)]) & (man_["seq"] == "Training")

        def sd_ok(X):                # pooled within-person SD of each column over the 22's Training frames
            res = [X[r22 & (man_["subject"] == q)] - np.nanmean(X[r22 & (man_["subject"] == q)], 0)
                   for q in sorted(set(man_["subject"][r22].tolist()))]
            return np.allclose(np.nanstd(np.concatenate(res), 0), 1, atol=1e-9)

        from hiride_metric import BASE_METRIC
        raw = np.full((len(have), 12), np.nan, np.float32)    # step 1's z-scored twelve, rebuilt by hand
        raw[mf["manifest_row"]] = mf["feats"][:, [i for i, nm in enumerate(mf["names"]) if str(nm) in BASE_METRIC]]
        raw = raw.astype(np.float64)
        mu_, sd_ = raw[have & r22].mean(0), raw[have & r22].std(0)
        step1_M = (raw - mu_) / np.where(sd_ > 0, sd_, 1.0)
        check("clip measurements in Extra: the twelve NaN exactly off full-body frames and frames without "
              "measurements; the crown bands NaN exactly where the crown is cut, without measurements, and in hw_100 "
              "at its 0.0 marks; every column at within-person SD 1 over the 22's Training frames; ex.M still "
              "step 1's z-scored twelve",
              ex.M12.shape[1] == 12 and ex.MC.shape[1] == len(CROWN)
              and np.array_equal(np.isnan(ex.M12), np.repeat((~ex.full_body | ~have)[:, None], 12, 1))
              and np.array_equal(np.isnan(ex.MC[:, 1:]), np.repeat((top | ~have)[:, None], len(CROWN) - 1, 1))
              and np.array_equal(np.isnan(ex.MC[:, 0]), top | ~have | hw_sent) and hw_sent.sum() > 0
              and sd_ok(ex.M12) and sd_ok(ex.MC) and np.array_equal(ex.M, step1_M, equal_nan=True))
        check("clip edge flags: the cue flags and the measurement flags agree on every measured frame",
              ex.edge_agree == [1.0, 1.0, int(have.sum())])
        p3 = os.path.join(d, "prep_x3")
        os.makedirs(p3)
        for fn in ("manifest.npz", "cues.npz"):
            np.savez(os.path.join(p3, fn), **{k_: np.load(os.path.join(prep, fn), allow_pickle=False)[k_]
                                              for k_ in np.load(os.path.join(prep, fn), allow_pickle=False).files})
        r28 = np.isin(man_["subject"][mf["manifest_row"]], [f"{i:03d}" for i in range(22, 50)])
        np.savez(os.path.join(p3, "metric_features.npz"), feats=np.where(r28[:, None], 3 * mf["feats"], mf["feats"]),
                 names=mf["names"], manifest_row=mf["manifest_row"])
        ex3 = paper3.Extra(p3, True)
        t28 = np.isin(man_["subject"], [f"{i:03d}" for i in range(22, 50)])
        check("nothing in the clip measurements is fitted on the 28: their measurements times 3 leave the 22's "
              "rows unchanged and give exactly 3 times on the 28's",
              all(np.allclose(A3[~t28], A[~t28], equal_nan=True) and np.allclose(A3[t28], 3 * A[t28], equal_nan=True)
                  for A, A3 in ((ex.M12, ex3.M12), (ex.MC, ex3.MC))))
        o_cl = argparse.Namespace(unit="frame", full_body=False, measure=True, measure_only=False, measure_on="clip")
        o_clo = argparse.Namespace(unit="frame", full_body=False, measure=False, measure_only=True, measure_on="clip")
        Sc, cands_, _, prow_c = paper3.unit_scores(e, "Training", "Testing/Walking", o_cl, ex)
        Sco = paper3.unit_scores(e, "Training", "Testing/Walking", o_clo, ex)[0]
        gT = e["seq"] == "Training"
        G = (e["rows"][gT], e["subject"][gT])
        wh, tc = ex.full_body[prow_c], top[prow_c]
        fc = ~wh & ~tc
        std = paper3.standardise
        check("measurements by clip, across sessions per frame: all 336 probe frames; the 224 with the whole body "
              "get the twelve, the 84 cut only at the feet the crown bands, the 28 cut at the top the network alone "
              "(and zeros with the measurements alone)",
              len(Sc) == 336 and (wh.sum(), fc.sum(), tc.sum()) == (224, 84, 28) and np.array_equal(prow_c, prow)
              and np.allclose(Sc[wh], std(Sn[wh]) + std(paper3.clip_scores(ex.M12, *G, prow_c[wh], cands_)))
              and np.allclose(Sc[fc], std(Sn[fc]) + std(paper3.clip_scores(ex.MC, *G, prow_c[fc], cands_)))
              and np.allclose(Sc[tc], std(Sn[tc])) and np.allclose(Sco[tc], 0)
              and not np.allclose(Sc[fc], std(Sn[fc])))
        paper3.main(["table", "--out", out, "--E", "2", "--prep", prep, "--measure", "--measure-on", "clip"])
        mclip = {(r["modality"], r["input"], r["network"], r["protocol"]): r["rank1"]
                 for r in latest("table_E2_frame_measure_on-clip")["rows"]}
        ppl, Rp = paper3.person_rates([(np.array([1.0, 1, 1, 0]), np.array(["a", "a", "a", "b"]))])
        check("per person: a named 3 of 3 times and b 0 of 1 gives 1 and 0, so 0.5 (0.75 per unit)",
              list(ppl) == ["a", "b"] and np.allclose(Rp, [[1, 0]])
              and paper3.people_seeds_interval(Rp)[0] == 0.5)
        v2, lo2, hi2 = paper3.people_seeds_interval(np.array([[1.0, 1], [0.0, 0]]))
        two = np.array(["a", "b"])
        check("the people-and-seeds interval resamples seeds: one seed always right and one always wrong gives "
              "0.5 [0, 1], where resampling people alone gives [0.5, 0.5]",
              (v2, lo2, hi2) == (0.5, 0.0, 1.0) and paper3.interval([(np.ones(2), two), (np.zeros(2), two)]) == (0.5, 0.5))
        nb, paper3.N_BOOT = paper3.N_BOOT, 300
        paper3.main(["grid", "--out", out, "--E", "2", "--prep", prep])
        paper3.N_BOOT = nb
        gr = latest("grid_E2")["rows"]

        def cell(probes, meas, unit, key=k):
            hit = [r for r in gr if (r["modality"], r["input"], r["network"], r["protocol"]) == key
                   and (r["probes"], r["measurements"], r["unit"]) == (probes, meas, unit)]
            return hit[0] if len(hit) == 1 else None

        rank1 = {key: {(r["modality"], r["input"], r["network"], r["protocol"]): r["rank1"] for r in tb["rows"]}[k]
                 for key, tb in (("net", t), ("measure", m), ("fullbody", latest("table_E2_frame_fullbody")),
                                 ("window", w))}
        c0, cfb = cell("all", "none", "frame"), cell("all", "full-body frames", "frame")
        check("grid: 11 cells x 2 protocols x 36 settings; the network on single frames of all probes minus itself "
              "is exactly 0 [0, 0]; every rate and interval within [0, 1] and ordered",
              len(gr) == 11 * 2 * 36 and c0 is not None and (c0["minus_frame"], c0["minus_frame_lo"],
                                                             c0["minus_frame_hi"]) == (0.0, 0.0, 0.0)
              and all(0 <= r["lo"] <= r["hi"] <= 1 and r["minus_frame_lo"] <= r["minus_frame_hi"] for r in gr))
        check("grid per unit matches table: network, network + measurements on every frame, full-body probes, "
              "windows; measurements on full-body frames keep all 336 probe frames of all 28 people",
              cell("all", "none", "frame")["unit_rank1"] == rank1["net"]
              and abs(cell("all", "every frame", "frame")["unit_rank1"] - rank1["measure"]) < 1e-12
              and abs(cell("full-body", "none", "frame")["unit_rank1"] - rank1["fullbody"]) < 1e-12
              and abs(cell("all", "none", "window")["unit_rank1"] - rank1["window"]) < 1e-12
              and cell("full-body", "none", "frame")["n_units"] == 224
              and (cfb["n_units"], cfb["n_people"]) == (336, 28))
        ccl = cell("all", "by clip", "frame")
        vs = [r for r in gr if r["against"]]
        pair = lambda r: [x for x in gr if (x["modality"], x["input"], x["network"], x["protocol"], x["probes"],
                                            x["measurements"], x["unit"]) == (r["modality"], r["input"], r["network"],
                                                                              r["protocol"], r["probes"], r["against"],
                                                                              r["unit"])][0]
        check("grid by clip: matches table --measure-on clip and is at least the measurements on full-body frames "
              "(the stand-in's crown bands identify people); by clip (alone) minus full-body frames (alone) is the "
              "paired difference with its interval around it; every other row has no such contrast",
              abs(ccl["unit_rank1"] - mclip[k]) < 1e-12 and mclip[k] >= cfb["unit_rank1"]
              and (ccl["n_units"], ccl["n_people"]) == (336, 28) and len(vs) == 11 * 2 * 2 * 2 * 3
              and {r["measurements"] for r in vs} == {"by clip", "by clip alone"}
              and all(r["against"] == {"by clip": "full-body frames", "by clip alone": "alone"}[r["measurements"]]
                      and abs(r["minus_step1"] - (r["person_rank1"] - pair(r)["person_rank1"])) < 1e-12
                      and r["minus_step1_lo"] - 1e-12 <= r["minus_step1"] <= r["minus_step1_hi"] + 1e-12 for r in vs)
              and all(r["minus_step1"] is None for r in gr if not r["against"]))
        paper3.main(["folds", "--out", out, "--E", "2"])
        f = latest("folds_E2_frame")
        check("folds: both arms pooled over 4 folds and two minus one reported",
              {"depth_one", "depth_two", "depth_two_minus_one"} <= set(f))
        paper3.main(["folds", "--out", out, "--E", "2", "--E-siamese", "2"])
        fs = latest("folds_E2_S2_frame")
        check("folds with the Siamese networks: both arms, two minus one, and Siamese minus triplet per arm",
              {"depth_one", "depth_one_siamese", "depth_two_siamese", "depth_two_minus_one_siamese",
               "depth_one_siamese_minus_triplet", "depth_two_siamese_minus_triplet"} <= set(fs))
        paper3.main(["reject", "--out", out, "--E", "2"])
        rjd = latest("reject_E2_frame_best")
        rj = rjd["rows"]
        check("rejection: every main cell (11) x 2 protocols; AUROC in [0, 1]; TPIR at FPIR 1% <= at 10% <= "
              "rank-1 among the enrolled; FPIR reached in [0, 1]; the DET points rise with the FPIR",
              len(rj) == 22 and all(0 <= r["auroc"] <= 1 and r["tpir_fpir1"] <= r["tpir_fpir10"] + 1e-12
                                    <= r["closed_rank1"] + 2e-12 and 0 <= r["fpir_reached10"] <= 1
                                    and all(x["tpir"] <= y["tpir"] + 1e-12 for x, y in zip(r["det"], r["det"][1:]))
                                    for r in rj))
        check("rejection: colour minus depth in TPIR for 5 colour cells x 2 protocols x 2 FPIRs, no pair-loss "
              "contrast without the pair-loss networks",
              sum(c["contrast"] == "colour minus depth" for c in rjd["contrasts"]) == 20
              and not any(c["contrast"].endswith("minus triplet") for c in rjd["contrasts"]))
        paper3.main(["reject", "--out", out, "--E", "2", "--E-siamese", "2"])
        rs = latest("reject_E2_S2_frame_best")
        check("rejection with the pair-loss networks: 15 cells x 2 protocols; minus triplet for siamese's 2 cells "
              "and 1 cell each of pairbce and contrastive, x 2 protocols x 2 FPIRs; every interval ordered",
              len(rs["rows"]) == 30
              and [sum(c["contrast"] == f"{n} minus triplet" for c in rs["contrasts"]) for n in paper3.PAIR_NETS]
              == [8, 4, 4]
              and all(c["lo"] <= c["hi"] for c in rs["contrasts"])
              and all(r["tpir_fpir10_interval"][0] <= r["tpir_fpir10_interval"][1] for r in rs["rows"]))
        try:
            paper3.main(["reject", "--out", out, "--E", "2", "--prep", prep, "--measure"])
            check("reject refuses --measure (standardised scores cannot be thresholded)", False)
        except SystemExit as x:
            check("reject refuses --measure (standardised scores cannot be thresholded)", "standardised" in str(x))
        paper3.main(["reject", "--out", out, "--E", "2", "--unit", "recording"])
        rr = latest("reject_E2_recording_best")["rows"]
        check("rejection over whole recordings runs and stays within [0, 1]",
              len(rr) == 22 and all(0 <= r["auroc"] <= 1 and 0 <= r["tpir_fpir10"] <= 1 for r in rr))
        paper3.main(["reject", "--out", out, "--E", "2", "--folds", "--diagnose"])
        rf = latest("reject_E2_frame_best_folds")["rows"]
        d0 = rf[0]["diagnosis"] if rf else {}
        check("rejection with the fold networks: depth arms one and two, with the diagnosis stored",
              [r["input"] for r in rf] == ["scale_removed, arm one", "scale_removed, arm two"]
              and {"best_correct", "best_wrong", "best_unknown", "true_score", "auroc_true_vs_unknown"} <= set(d0))
        paper3.main(["reject", "--out", out, "--E", "2", "--E-siamese", "2", "--folds"])
        rfs = latest("reject_E2_S2_frame_best_folds")["rows"]
        check("rejection with the fold networks of both kinds: depth arms one and two, triplet and Siamese",
              sorted((r["input"], r["network"]) for r in rfs)
              == sorted((f"scale_removed, arm {arm}", n) for arm in ("one", "two") for n in ("random", "random-siamese")))
        ef = paper3.load_emb(os.path.join(out, "emb_fold0_one_depth_scale_removed_random_s0_e2.npz"))
        seven = set(ef["subject"][ef["seq"] == "Testing/Walking"].tolist())
        others = sorted(set(ef["subject"][ef["seq"] == "Training"].tolist()) - seven)
        check("fold rejection enrols, with a fold's 6, the first 15 of the fold experiment's 21 single-session "
              "people, none of whom the fold network saw",
              len(seven) == 7 and len(others) == 21
              and paper3.hash_order(others, paper3.TEST_SALT + "-distractors")[:paper3.N_UNSEEN]
              == paper3.distractors(paper3.people(man)[0])[:15] and not set(others) & set(A1))
        check("run list: 15 colour-mask runs", len(paper3.run_lines("rgbmask", "triplet")) == 15)
        check("run list: 20 cohort runs", len(paper3.run_lines("cohort", "triplet")) == 20)
        check("run list: 40 runs of the 43-person arm", len(paper3.run_lines("folds43", "triplet")) == 40)
        rng = np.random.default_rng(3)
        p_, n_ = rng.normal(1, 1, 300), rng.normal(0, 1, 400)
        check("weighted AUROC with unit weights equals AUROC; EER of identical scores is 0.5",
              abs(paper3.weighted_auroc(p_, np.ones(300), n_, np.ones(400)) - paper3.auroc(p_, n_)) < 1e-12
              and abs(paper3.eer(np.zeros(50), np.zeros(50)) - 0.5) < 1e-9)
        paper3.N_PAIRS, paper3.N_PAIR_BOOT = 600, 40
        e1 = paper3.load_emb(os.path.join(out, "emb_main_depth_full_random_s0_e2.npz"))
        e2 = paper3.load_emb(os.path.join(out, "emb_main_rgb_scale_removed_random_s1_e2.npz"))
        d1 = paper3.draw_pairs(e1, "Training", "Testing/Walking", np.random.default_rng(0))
        d2 = paper3.draw_pairs(e2, "Training", "Testing/Walking", np.random.default_rng(0))
        check("random pairs: the same image pairs for every network; same-person pairs share a person, "
              "the others never do",
              all(np.array_equal(x, y) for x, y in zip(d1, d2))
              and all(e1["subject"][i] == e1["subject"][j] for i, j in d1[1])
              and all(e1["subject"][i] != e1["subject"][j] for i, j in d1[3]))
        paper3.main(["pairs", "--out", out, "--E", "2"])
        pr = latest("pairs_E2")
        rows_p = {(r["modality"], r["input"], r["protocol"]): r for r in pr["rows"]}
        check("pairs: 9 trained cells x 2 protocols, AUROC in [0, 1] inside its interval, colour minus depth "
              "for the 3 inputs both modalities have, and the identity-coded synthetic full frame verified",
              len(pr["rows"]) == 18 and all(0 <= r["lo"] <= r["hi"] <= 1 and 0 <= r["eer"] <= 0.6 for r in pr["rows"])
              and sum(c["contrast"] == "colour minus depth" for c in pr["contrasts"]) == 6
              and rows_p[("depth", "full", "same")]["auroc"] > 0.9)
        paper3.main(["pairs", "--out", out, "--E", "2", "--E-siamese", "2"])
        ps = latest("pairs_E2_S2")
        check("pairs with the pair-loss networks: 13 cells x 2 protocols; minus triplet for siamese's 2 cells and "
              "1 cell each of pairbce and contrastive, x 2 protocols",
              len(ps["rows"]) == 26
              and [sum(c["contrast"] == f"{n} minus triplet" for c in ps["contrasts"]) for n in paper3.PAIR_NETS]
              == [4, 2, 2]
              and all(0 <= r["auroc"] <= 1 for r in ps["rows"]))
        for n in paper3.ABLATION_NETS:
            for s in (0, 1):
                train(prep, out, f"--kind main --modality depth --condition scale_removed --seed {s}", n)
        li = json.load(open(sorted(glob.glob(os.path.join(
            out, "run_main_depth_scale_removed_random-identity_s0_*.json")))[-1]))
        lf = json.load(open(sorted(glob.glob(os.path.join(
            out, "run_main_depth_scale_removed_random-pairbce-f_s0_*.json")))[-1]))
        check("identity logs only the identification loss, which is the loss it is trained on; pairbce-f logs its "
              "pair loss and the identification loss, which sum to its loss",
              "pair" not in li and "triplet" not in li and len(li["epochs"]) == len(li["identity"]) == 2
              and all(abs(t - v) < 1e-5 for t, v in zip(li["epochs"], li["identity"]))
              and len(lf["pair"]) == 2
              and all(abs(t - u - v) < 1e-5 for t, u, v in zip(lf["epochs"], lf["pair"], lf["identity"])))
        paper3.main(["table", "--out", out, "--E", "2", "--E-siamese", "2"])
        ta = latest("table_E2_S2_frame")
        check("table with the ablation networks: identity and pairbce-f scored by the cosine in depth, normalised "
              "person, x 4 protocols, and each set against triplet",
              all(sum(r["network"] == f"random-{n}" for r in ta["rows"]) == 4
                  and sum(c["network"] == f"random-{n}" and c["modality"] == "depth" and c["input"] == "scale_removed"
                          for c in ta["pair_minus_triplet"]) == 4 for n in paper3.ABLATION_NETS))
        A3 = paper3.training_people(man, keep, argparse.Namespace(kind="fold", fold=0, arm="two22"))
        train22 = paper3.people(man)[0]
        m = int(np.median([sum(map(len, A2[s])) for s in A2]))
        check("arm two22: the 21 from both sessions as in arm two plus the 22 single-session people with "
              "the median frame count of the 21",
              len(A3) == 43 and all(len(A3[s]) == 2 for s in A2) and set(train22) <= set(A3)
              and all(len(A3[s]) == 1 and len(A3[s][0]) == min(m, 40) for s in train22))
        for k in range(4):
            train(prep, out, f"--kind fold --fold {k} --arm two22 --modality depth --condition scale_removed --seed 0")
        paper3.main(["folds", "--out", out, "--E", "2", "--gallery7"])
        g7 = latest("folds_E2_frame_gallery7")
        check("folds with the 7-person gallery: arms one, two and two22 and their differences",
              {"depth_one", "depth_two", "depth_two22", "depth_two_minus_one", "depth_two22_minus_two"} <= set(g7)
              and all(0 <= g7[k]["rank1"] <= 1 for k in ("depth_one", "depth_two", "depth_two22")))
        paper3.main(["pairs", "--out", out, "--E", "2", "--folds"])
        pf = latest("pairs_E2_folds")
        q1 = paper3.draw_pairs(paper3.load_emb(os.path.join(out, "emb_fold1_one_depth_scale_removed_random_s0_e2.npz")),
                               "Training", "Testing/Walking", np.random.default_rng(0))
        q2 = paper3.draw_pairs(paper3.load_emb(os.path.join(out, "emb_fold1_two22_depth_scale_removed_random_s0_e2.npz")),
                               "Training", "Testing/Walking", np.random.default_rng(0))
        check("pairs with the fold networks: depth arms one, two and two22 x 2 protocols, AUROC and EER in [0, 1], "
              "each arm against the others; the arms score identical pairs, drawn among a fold's 7 people",
              sorted((r["input"], r["protocol"]) for r in pf["rows"])
              == sorted((f"scale_removed, arm {arm}", p) for arm in ("one", "two", "two22") for p in ("same", "cross"))
              and all(0 <= r["lo"] <= r["hi"] <= 1 and 0 <= r["auroc"] <= 1 and 0 <= r["eer"] <= 1 for r in pf["rows"])
              and sorted(c["contrast"] for c in pf["contrasts"])
              == sorted(["arm two minus arm one", "arm two22 minus arm two", "arm two22 minus arm one"] * 2)
              and all(np.array_equal(x, y) for x, y in zip(q1, q2)) and len(q1[0]) == 7
              and set(q1[0]) == set(paper3.test_folds(paper3.people(man)[1])[1]))
        paper3.main(["winpairs", "--out", out, "--E", "2", "--prep", prep, "--folds"])
        wf = latest("winpairs_E2_w4_folds")
        exf = paper3.Extra(prep, True)
        hand = []                    # arm one, seed 0, across sessions: each fold network on its own 7, by hand
        for k in range(4):
            ef = paper3.load_emb(os.path.join(out, f"emb_fold{k}_one_depth_scale_removed_random_s0_e2.npz"))
            okf = exf.full_body[ef["rows"]]
            sv = sorted(set(ef["subject"][ef["seq"] != "Training"].tolist()))
            g_s, g_b = paper3.window_blocks(ef, okf, "Training", sv)
            p_s, p_b = paper3.window_blocks(ef, okf, "Testing/Walking", sv)
            Sf = paper3.window_codes(ef["feats"], g_b) @ paper3.window_codes(ef["feats"], p_b).T
            sm = g_s[:, None] == p_s[None, :]
            hand.append((paper3.auroc(Sf[sm], Sf[~sm]), set(sv) == set(paper3.test_folds(paper3.people(man)[1])[k])))
        r1 = [r for r in wf["rows"] if r["input"] == "scale_removed, arm one" and r["protocol"] == "cross"]
        check("window against window with the fold networks: arms one, two and two22 x 4 protocols, the three arm "
              "contrasts per protocol, AUROC in [0, 1]; arm one's seed-0 AUROC across sessions is the mean over its "
              "4 fold networks of the window pairs among each fold's own 7 people",
              sorted((r["input"], r["protocol"]) for r in wf["rows"])
              == sorted((f"scale_removed, arm {arm}", p) for arm in ("one", "two", "two22") for p in paper3.PROTOCOLS)
              and len(wf["contrasts"]) == 3 * 4
              and all(0 <= r["lo"] <= r["hi"] <= 1 and 0 <= r["auroc"] <= 1 for r in wf["rows"])
              and len(r1) == 1 and all(h[1] for h in hand)
              and abs(r1[0]["auroc_per_seed"][0] - np.mean([h[0] for h in hand])) < 1e-9)
        for line in ("depth --condition scale_removed --seed 0", "depth --condition scale_removed --seed 1",
                     "rgb --condition scale_removed --seed 0"):
            train(prep, out, f"--kind main --modality {line} --cohort --cohort-e 2")
        c0 = paper3.load_emb(os.path.join(out, "cohort_main_depth_scale_removed_random_s0_e2.npz"))
        check("cohort: the 22 training people's first-session frames, embedded with the saved network",
              sorted(set(c0["subject"])) == paper3.people(man)[0] and set(c0["seq"]) == {"Training"}
              and len(c0["rows"]) == 22 * 40)
        cf = paper3.load_emb(os.path.join(out, "cohortf_main_depth_scale_removed_random_s0_e2.npz"))
        tw, _, _ = paper3.build(1, S, 22, pretrained=False, net="triplet")
        tw.load_weights(os.path.join(out, "w_main_depth_scale_removed_random_s0_e2.weights.h5"))
        Xc = paper3.load_images(open_shards(prep, "depth"), None, man, c0["rows"][:16],
                                argparse.Namespace(modality="depth", condition="scale_removed"), dtype=np.float16)
        got = cf["feats"][:16].astype(np.float32)
        to_f = float(np.abs(paper3.embed(lambda x: tw(x, training=False)[0], Xc) - got).max())
        to_bn = float(np.abs(paper3.embed(paper3.match_features(tw), Xc) - got).max())
        check(f"cohortf: the same frames as cohort_, and the saved network's features before the batch "
              f"normalisation, L2-normalised (largest difference {to_f:.1e} from them, {to_bn:.1e} from the "
              f"matching features)",
              np.array_equal(cf["rows"], c0["rows"]) and to_f < 1e-3 < to_bn)
        before = sorted(os.listdir(out))
        train(prep, out, "--kind main --modality depth --condition scale_removed --seed 0 --cohort --cohort-e 2")
        check("a cohort that exists is skipped", sorted(os.listdir(out)) == before)
        paper3.main(["reject", "--out", out, "--E", "2", "--rule", "tnorm"])
        rt = latest("reject_E2_frame_tnorm")["rows"]
        check("rule tnorm: only the cells with a cohort (depth and colour normalised person), seeds 0-1 and 0",
              len(rt) == 4 and {r["modality"] for r in rt} == {"depth", "rgb"}
              and all(0 <= r["auroc"] <= 1 for r in rt)
              and [r["seeds"] for r in rt if r["modality"] == "depth"][0] == [0, 1])
        paper3.main(["reject", "--out", out, "--E", "2", "--rule", "consistency", "--unit", "recording"])
        rc = latest("reject_E2_recording_consistency")["rows"]
        check("rule consistency over whole recordings: 22 rows, scores are shares of frames in [0, 1]",
              len(rc) == 22 and all(0 <= r["auroc"] <= 1 and 0 <= r["diagnosis"]["best_unknown"] <= 1 for r in rc))
        try:
            paper3.main(["reject", "--out", out, "--E", "2", "--rule", "consistency"])
            check("rule consistency refuses single frames", False)
        except SystemExit as x:
            check("rule consistency refuses single frames", "window or recording" in str(x))

        # steps 3 and 4 of the accuracy plan: T-norm with the measurements, verification, seed ensembles
        NS = argparse.Namespace
        f0 = os.path.join(out, "emb_main_depth_scale_removed_random_s0_e2.npz")
        f1 = os.path.join(out, "emb_main_depth_scale_removed_random_s1_e2.npz")
        e1 = paper3.load_net(f0, True)
        gT, pW = e1["seq"] == "Training", e1["seq"] == "Testing/Walking"
        psW, pfW = e1["subject"][pW], e1["frame"][pW]
        blocks = [np.where(psW == q)[0][np.argsort(pfW[psW == q], kind="stable")][i:i + 4]
                  for q in np.unique(psW) for i in range(0, 12, 4)]
        win = lambda X: np.array([np.nanmean(X[b], 0) for b in blocks])
        Sg = paper3.scores(e1["feats"][gT], e1["subject"][gT], e1["feats"][pW])[1]
        Cg = paper3.scores(e1["cohort_feats"] if "cohort_feats" in e1 else e1["cohort_ens"][0], e1["cohort_subject"],
                           e1["feats"][pW])[1]
        tno = lambda S, C: (S - C.mean(1, keepdims=True)) / np.maximum(C.std(1, keepdims=True), 1e-12)
        o_t = lambda **kw: NS(**{**dict(unit="frame", full_body=False, measure=False, measure_only=False,
                                       measure_on="all", rule="tnorm"), **kw})
        Tf = paper3.unit_scores(e1, "Training", "Testing/Walking", o_t(), None)[0]
        Tw = paper3.unit_scores(e1, "Training", "Testing/Walking", o_t(unit="window"), None)[0]
        check("T-norm of the network alone is the old formula: the unit's mean scores against the 28 minus the "
              "mean of those against the 22, over their SD, per frame and per window",
              np.allclose(Tf, tno(Sg, Cg), atol=1e-6) and np.allclose(Tw, tno(win(Sg), win(Cg)), atol=1e-6)
              and Tw.shape == (84, 28))
        cands_ = np.array(sorted(set(e1["subject"][gT].tolist())))
        prW = e1["rows"][pW]
        A0 = paper3.measure_scores(ex.M, e1["rows"][gT], e1["subject"][gT], prW, cands_)
        An = paper3.measure_scores(ex.M, e1["rows"][gT], e1["subject"][gT], prW, cands_, np.nan)
        B0 = paper3.clip_scores(ex.MC, e1["rows"][gT], e1["subject"][gT], prW, cands_)
        Bn = paper3.clip_scores(ex.MC, e1["rows"][gT], e1["subject"][gT], prW, cands_, np.nan)
        check("missing: NaN exactly where the default gives a zero row, the same values elsewhere",
              all(np.array_equal(np.isnan(N).all(1), (Z == 0).all(1)) and (Z == 0).all(1).any()
                  and np.array_equal(N[~np.isnan(N).all(1)], Z[~(Z == 0).all(1)]) for Z, N in ((A0, An), (B0, Bn))))
        Xj = np.array([[0, 1, 1], [2, 3, 3], [np.nan, 1, 1], [5, 1, 1]])
        two_ = paper3.clip_scores(Xj, np.array([0, 1]), np.array(["a", "b"]), np.array([3]), np.array(["a", "b"]))
        three = paper3.clip_scores(Xj, np.array([0, 1, 2]), np.array(["a", "b", "k"]), np.array([3]),
                                   np.array(["a", "b", "k"]))
        check("the 22 share the columns: a column one of them lacks is dropped for every candidate too",
              np.allclose(two_, [[-np.sqrt(25 / 3), -np.sqrt(17 / 3)]]) and np.allclose(three[0, :2], [0, -2]))
        ref_ = np.isin(np.array(sorted(set(np.r_[e1["subject"][gT], e1["cohort_subject"]].tolist()))),
                       e1["cohort_subject"])
        gs_u, gr_u = np.r_[e1["subject"][gT], e1["cohort_subject"]], np.r_[e1["rows"][gT], e1["cohort_rows"]]
        cu_ = np.array(sorted(set(gs_u.tolist())))
        fm = ex.full_body[gr_u]
        M2 = paper3.measure_scores(ex.M, gr_u[fm], gs_u[fm], prW, cu_, np.nan)
        M2[~ex.full_body[prW]] = np.nan
        Tm = np.nan_to_num(paper3.standardise(win(M2), ref_))[:, ~ref_]
        Wmo = paper3.unit_scores(e1, "Training", "Testing/Walking",
                                 o_t(unit="window", measure_only=True, measure_on="full-body"), ex)[0]
        Wme = paper3.unit_scores(e1, "Training", "Testing/Walking",
                                 o_t(unit="window", measure=True, measure_on="full-body"), ex)[0]
        first = np.arange(84) % 3 == 0              # each person's first window: frames 0-30, all clipped
        check("T-norm with the measurements (full-body, windows): a window without a measured frame adds exactly "
              "0 (the network alone decides); elsewhere the measurements' window mean over their measured frames, "
              "T-normed by the 22, added to the network's T-score",
              np.array_equal(Wmo[first], np.zeros((28, 28))) and np.array_equal(Wme[first], Tw[first])
              and np.allclose(Wmo, Tm, atol=1e-9) and np.allclose(Wme, Tw + Tm, atol=1e-9)
              and not np.allclose(Wme[~first], Tw[~first]))
        Fco = paper3.unit_scores(e1, "Training", "Testing/Walking", o_t(measure_only=True, measure_on="clip"), ex)[0]
        whp, tcp = ex.full_body[prW], top[prW]
        tnf = lambda X: np.nan_to_num(paper3.standardise(X, ref_))[:, ~ref_]
        check("T-norm with the measurements by clip, per frame: the 28 frames cut at the top are 0, the 84 cut at "
              "the feet the crown bands' T-score, the 224 whole frames the twelve's, all scored with the 22",
              np.array_equal(Fco[tcp], np.zeros((28, 28)))
              and np.allclose(Fco[~whp & ~tcp], tnf(paper3.clip_scores(ex.MC, gr_u, gs_u, prW[~whp & ~tcp], cu_, np.nan)))
              and np.allclose(Fco[whp], tnf(paper3.clip_scores(ex.M12, gr_u, gs_u, prW[whp], cu_, np.nan))))
        o_w = NS(unit="window", full_body=False, measure=True, measure_only=False, measure_on="full-body")
        ep = paper3.load_emb(f0)
        e01 = paper3.load_net([f0, f1])
        o_f = NS(unit="frame", full_body=False, measure=False, measure_only=False, measure_on="all")
        S0 = paper3.unit_scores(paper3.load_emb(f0), "Training", "Testing/Walking", o_f, None)[0]
        S1 = paper3.unit_scores(paper3.load_emb(f1), "Training", "Testing/Walking", o_f, None)[0]
        std = paper3.standardise
        try:
            paper3.load_net([f0, os.path.join(out, "emb_fold0_one_depth_scale_removed_random_s0_e2.npz")])
            mixed = False
        except SystemExit:
            mixed = True
        check("seed ensembles: one member is the single network bit for bit; two are their standardised scores "
              "summed and standardised again; networks on different frames are refused",
              all(np.array_equal(x, y) for x, y in zip(paper3.match(ep, "Training", "Testing/Walking", o_w, ex),
                                                       paper3.match(dict(ep, ens=[ep["feats"]]), "Training",
                                                                    "Testing/Walking", o_w, ex)))
              and np.allclose(paper3.unit_scores(e01, "Training", "Testing/Walking", o_f, None)[0],
                              std(std(S0) + std(S1))) and mixed)
        pa, pb = (np.array([1.0]), np.array([0]), np.array([0.0]), np.array([0])), \
                 (np.array([0.0]), np.array([0]), np.array([1.0]), np.array([0]))
        r1_, r2_ = paper3.boot_auroc([[pa], [pb]], 1), paper3.boot_auroc([[pa], [pb]], 1)
        check("boot_auroc: identical draws for identical input; seeds with AUROC 1 and 0 resampled give "
              "0, 0.5 or 1, from 0 to 1",
              np.array_equal(r1_, r2_) and set(np.round(r1_, 9)) <= {0.0, 0.5, 1.0}
              and np.percentile(r1_, 2.5) == 0 and np.percentile(r1_, 97.5) == 1)
        vrow = [r for r in rjd["rows"] if (r["modality"], r["input"], r["network"], r["protocol"])
                == ("depth", "scale_removed", "random", "cross")][0]
        va_, ng = [], []
        for fx in (f0, f1):
            Sx, cx, px = paper3.unit_scores(paper3.load_emb(fx), "Training", "Testing/Walking", o_f, None)[:3]
            own = cx[None, :] == px[:, None]
            va_.append(paper3.auroc(Sx[own], Sx[~own])); ng.append((own.sum(), (~own).sum()))
        check("verification in reject: every unit against all 28 (336 genuine and 336 x 27 impostor scores per "
              "seed), AUROC as computed by hand, EER in [0, 1], ordered intervals, per-person rank-1 among 28 as "
              "the grid's; every row has an ordered rejection AUROC interval; fold rows have no verification",
              abs(vrow["verify_auroc"] - np.mean(va_)) < 1e-12 and ng == [(336, 336 * 27)] * 2
              and abs(vrow["person_rank1_28"][0] - cell("all", "none", "frame")["person_rank1"]) < 1e-12
              and all(0 <= r["verify_eer"] <= 1 and r["verify_interval"][0] <= r["verify_interval"][1]
                      and r["auroc_interval"][0] <= r["auroc_interval"][1] for r in rjd["rows"])
              and not any("verify_auroc" in r for r in rf))
        paper3.main(["reject", "--out", out, "--E", "2", "--rule", "tnorm", "--unit", "window"])
        plain = {(r["modality"], r["protocol"]): r for r in latest("reject_E2_window_tnorm")["rows"]}
        for on, unit in (("full-body", "window"), ("clip", "recording")):
            paper3.main(["reject", "--out", out, "--E", "2", "--prep", prep, "--rule", "tnorm", "--measure",
                         "--measure-on", on, "--unit", unit])
            rm = latest(f"reject_E2_{unit}_measure_on-{on.replace('-', '')}_tnorm")
            alone = [r for r in rm["rows"] if r["scoring"] == "network alone"]
            ac = rm["auroc_contrasts"]
            mine = [c for c in ac if c["contrast"] == "network + measurements minus network alone"]
            check(f"reject --rule tnorm --measure --measure-on {on} --unit {unit}: 8 rows (2 cells with a cohort x "
                  f"2 protocols x network alone and + measurements); the network-alone rows as the run without "
                  f"--measure (window); one rejection and one verification contrast with its reading per cell and "
                  f"protocol; TPIR contrasts at both FPIRs; every interval ordered",
                  len(rm["rows"]) == 8 and len(alone) == 4
                  and (unit != "window" or all(all(r[f] == plain[r["modality"], r["protocol"]][f] for f in
                                                   ("auroc", "tpir_fpir10", "closed_rank1", "verify_auroc"))
                                               for r in alone))
                  and sorted((c["quantity"], c["reading"] in ({"improved", "limitation"} if c["quantity"] ==
                              "rejection AUROC" else {"gain", "loss", "not shown"})) for c in mine)
                  == sorted([("rejection AUROC", True), ("verification AUROC", True)] * 4)
                  and sum(c["contrast"] == "network + measurements minus network alone" for c in rm["contrasts"]) == 8
                  and all(c["lo"] <= c["hi"] for c in ac + rm["contrasts"]))
        dsr = [r for r in alone if r["modality"] == "depth" and r["protocol"] == "cross"]
        ct = cell("all", "none", "recording")
        check("T-norm keeps each unit's order: the network alone's per-person rank-1 among 28 is the cosine "
              "network's (recording, seeds 0-1)",
              len(dsr) == 1 and abs(dsr[0]["person_rank1_28"][0] - ct["person_rank1"]) < 1e-12)
        for bad, why in ((["--ensemble"], "without tnorm"), (["--ensemble", "--rule", "tnorm", "--folds"], "with --folds")):
            try:
                paper3.main(["reject", "--out", out, "--E", "2"] + bad)
                check(f"reject --ensemble is refused {why}", False)
            except SystemExit as x:
                check(f"reject --ensemble is refused {why}", "--ensemble needs" in str(x))
        sg, nb = paper3.SEED_GROUPS, paper3.N_BOOT
        paper3.N_BOOT = 300
        paper3.SEED_GROUPS = ((0,), (1,))
        paper3.main(["ensemble", "--out", out, "--E", "2", "--prep", prep, "--unit", "window", "--measure",
                     "--measure-on", "full-body"])
        en1 = latest("ensemble_E2_window_measure_on-fullbody")
        r_dsr = [r for r in en1["rows"] if (r["modality"], r["input"], r["protocol"]) == ("depth", "scale_removed", "cross")]
        check("ensemble with groups of one seed: every ensemble minus singles exactly 0, every verdict stop (5 "
              "cells with both seeds x 2 protocols); the mean of the groups' singles is the grid's per-person rank-1",
              all(tuple(r["minus_singles"]) == (0.0, 0.0, 0.0) for r in en1["rows"])
              and len(en1["verdicts"]) == 10 and all(v["verdict"] == "stop" for v in en1["verdicts"])
              and abs(np.mean([r["singles"][0] for r in r_dsr]) - cell("all", "full-body frames", "window")["person_rank1"])
              < 1e-12)
        paper3.SEED_GROUPS = ((0, 1),)
        time.sleep(1.1)              # the same result name, stamped to the second
        paper3.main(["ensemble", "--out", out, "--E", "2", "--prep", prep, "--unit", "window", "--measure",
                     "--measure-on", "full-body"])
        en2 = latest("ensemble_E2_window_measure_on-fullbody")
        check("ensemble of seeds 0-1: 5 cells x 2 protocols; ensemble minus singles is the difference of the two; "
              "intervals ordered; colour minus depth for full frame and normalised person x 2 protocols",
              len(en2["rows"]) == 10 and not en2["verdicts"]
              and all(abs(r["minus_singles"][0] - (r["ensemble"][0] - r["singles"][0])) < 1e-12
                      and all(x[1] <= x[2] for x in (r["ensemble"], r["singles"], r["minus_singles"]))
                      for r in en2["rows"])
              and len(en2["colour_minus_depth"]) == 4)
        paper3.main(["reject", "--out", out, "--E", "2", "--rule", "tnorm", "--ensemble"])
        ren = latest("reject_E2_frame_tnorm_ensemble")["rows"]
        check("reject --rule tnorm --ensemble: only depth normalised person has a cohort for both seeds; 2 rows "
              "with seeds 0-1",
              len(ren) == 2 and all(r["modality"] == "depth" and r["seeds"] == [0, 1] and 0 <= r["auroc"] <= 1
                                    and r["auroc_interval"][0] <= r["auroc_interval"][1] for r in ren))
        paper3.SEED_GROUPS, paper3.N_BOOT = sg, nb

        dep, msk = np.full((256, 256), 3000, np.uint16), np.zeros((256, 256), np.uint8)
        msk[40:200, 100:150] = 1
        w1 = paper3.torso_width(dep, msk)
        msk[:, 125:150] = 0
        w2 = paper3.torso_width(dep, msk)
        msk[:, :125] = 1
        check("torso width: 50 shard pixels of 256 at 3 m are 50 x 2.5 x 3000 / 575.816 mm, half as many half "
              "as wide; nan at the side of the frame",
              abs(w1 - 50 * 2.5 * 3000 / 575.816) < 0.5 and abs(w2 - w1 / 2) < 0.5
              and np.isnan(paper3.torso_width(dep, msk)))
        Gv = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
        cands, Sv, fb = paper3.matched_scores(Gv, np.array(["a", "a", "b"]), np.array([1.0, 0.55, 1.0]),
                                              np.array([[0, 1, 0], [1, 0, 0]], np.float32), np.array([0.55, np.nan]))
        check("view-matched prototype: a probe turned side-on meets a's side-on frame; b, with no such frame, "
              "and the probe without a view use every frame; 3 of 4 pairs fell back",
              list(cands) == ["a", "b"] and np.allclose(Sv, [[1, 0], [2 ** -0.5, 0]], atol=1e-6) and abs(fb - 0.75) < 1e-9)
        paper3.main(["view", "--out", out, "--prep", prep, "--E", "2"])
        vw = latest("view_E2")
        n_all = {(r["modality"], r["input"], r["protocol"]): r["n_probes"] for r in vw["rows"] if r["rule"] == "all"}
        check("view on the synthetic prep, whose masks all have one width: every frame faces the camera, so the "
              "facing probes are all probes, nothing falls back, and matched equals all; 4 cells x 2 protocols x "
              "4 rules, 2 contrasts each; the widths are kept",
              len(vw["rows"]) == 32 and len(vw["contrasts"]) == 16
              and all(v["facing"] == 1.0 and v["no_ratio"] == 0.0 for v in vw["views"].values())
              and all(r["n_probes"] == n_all[(r["modality"], r["input"], r["protocol"])] for r in vw["rows"])
              and all(r["fallback"] in (None, 0.0) and 0 <= r["lo"] <= r["hi"] <= 1 for r in vw["rows"])
              and all(abs(c["diff"]) < 0.02 for c in vw["contrasts"])
              and os.path.exists(os.path.join(out, "view_width.npz")))

        paper3.main(["relief", "--out", out, "--prep", prep, "--E", "2", "--no-mixed"])
        rl = latest("relief_E2")
        by = {(r["version"], r["protocol"], r["unit"]): r for r in rl["rows"]}
        check("relief: both saved depth networks reproduce their embeddings; 3 versions x 4 protocols x 2 units, "
              "the edited ones with a contrast; the relief spans part of the input; agreement of the depth "
              "network with the silhouette network (seed 0) and with its other seed",
              rl["seeds"] == [0, 1] and min(rl["reproduced_cosine_min"]) > 0.999 and len(rl["rows"]) == 24
              and all(("minus_as_trained" in r) == (r["version"] != "as trained") for r in rl["rows"])
              and all(0 <= r["rank1"][1] <= r["rank1"][0] <= r["rank1"][2] <= 1 for r in rl["rows"])
              and 0 <= rl["input"]["relief_p1_p99_in_input_units"] < 1
              and abs(rl["moves"]["as trained"]["cosine_to_as_trained"] - 1) < 1e-4
              and sorted({g["pair"] for g in rl["agreement"]}) == ["depth~depth", "depth~silhouette"]
              and all(0 <= g["frame"] <= 1 and 0 <= g["recording"] <= 1 for g in rl["agreement"])
              and by["as trained", "cross", "frame"]["rank1"][0] >= 0)

        import io
        import tarfile
        import zipfile
        from PIL import Image
        zpath = os.path.join(d, "casia.zip")     # 3 people, 4 walks, views 000 and 090, 13 frames each
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
            for p in range(1, 4):
                buf = io.BytesIO()
                with tarfile.open(fileobj=buf, mode="w:gz") as t:
                    for walk in ("nm-01", "nm-02", "bg-01", "cl-01"):
                        for view in ("000", "090"):
                            for f in range(1, 14):
                                im = np.zeros((240, 320), np.uint8)
                                if f == 12:
                                    im[:] = 255                          # most of the frame
                                elif f == 13:
                                    im[100:150, 150:170] = 255           # under a third of the height
                                elif f != 11:                            # 11 is empty
                                    im[40:200, 140:160 + 10 * p] = 255   # the width tells who
                                png = io.BytesIO()
                                Image.fromarray(im).save(png, format="PNG")
                                info = tarfile.TarInfo(f"{p:03d}/{walk}/{view}/{p:03d}-{walk}-{view}-{f:03d}.png")
                                info.size = len(png.getvalue())
                                t.addfile(info, io.BytesIO(png.getvalue()))
                z.writestr(f"GaitDatasetB-silh/{p:03d}.tar.gz", buf.getvalue())
        paper3.main(["casia", "--zip", zpath, "--out", out, "--size", str(S)])
        cb = np.load(os.path.join(out, "casia_b.npz"))
        sil = np.zeros((240, 320), bool)
        sil[40:200, 140:170] = True
        want = np.packbits(sil[(np.arange(S) * 240) // S][:, (np.arange(S) * 320) // S], axis=1)
        try:
            paper3.main(["casia", "--zip", zpath, "--out", out, "--size", str(S)])
            again = False
        except SystemExit as x:
            again = "exists" in str(x)
        check("casia: 8 of each walk's 10 eligible frames, spread over it, view 000 only (090 is a side view); "
              "the empty, oversized and short frames left out; masks squashed as the prep's; never overwritten",
              len(cb["frame"]) == 96 and set(cb["view"]) == {"000"} and int(cb["size"]) == S
              and sorted(set(cb["frame"].tolist())) == [1, 2, 4, 5, 6, 7, 9, 10]
              and all(np.array_equal(m, want) for m in cb["mask"][cb["subject"] == "001"]) and again)
        Xc, posc = paper3.casia_set(argparse.Namespace(out=out), S)
        width = (Xc[..., 0] > 0).any(1).sum(1)
        narrow = np.array([width[i] == width[np.concatenate(posc[s])].min() for s in posc for i in np.concatenate(posc[s])])
        check("casia_set: normalised silhouettes (person 70% of the height, background -1); each person's normal "
              "walks and bag and coat walks; about half the frames cut at the bottom, which widens them",
              Xc.shape == (96, S, S, 1) and Xc.dtype == np.float16 and Xc.min() == -1 and Xc.max() <= 1
              and all(int((x[..., 0] > 0).any(1).sum()) == round(0.7 * S) for x in Xc)
              and sorted(posc) == ["001", "002", "003"] and all([len(g) for g in posc[s]] == [16, 16] for s in posc)
              and 0.3 < 1 - narrow.mean() < 0.7)
        train(prep, out, "--kind main --modality depth --condition sil_scaled --seed 0")    # the triplet baseline
        pre = paper3.run_lines("casia", "triplet")
        for line in (pre[0], pre[-1]):
            train(prep, out, line)
        e_pre = paper3.load_emb(os.path.join(out, "emb_main_depth_sil_scaled_casia-only_s0_e2.npz"))
        e_base = paper3.load_emb(os.path.join(out, "emb_main_depth_sil_scaled_random_s0_e2.npz"))
        log_pre = json.load(open(sorted(glob.glob(os.path.join(out, "run_main_depth_sil_scaled_casia-only_s0_*.json")))[-1]))
        check("CASIA-B pretraining: CASIA_E epochs of 96 // 32 steps on the 3 people, the 28 embedded after each "
              "epoch like a main run; ImageNet alone on the silhouettes",
              paper3.CASIA_E == 2 and log_pre["steps_per_epoch"] == 3 and len(log_pre["epochs"]) == 2
              and os.path.exists(os.path.join(out, "emb_main_depth_sil_scaled_casia-only_s0_e1.npz"))
              and np.array_equal(e_pre["rows"], e_base["rows"])
              and os.path.exists(os.path.join(out, "emb_main_depth_sil_scaled_random-untrained_s0_e0.npz")))
        src = paper3.build(1, S, 3, pretrained=False, net="triplet")[0]
        src.load_weights(os.path.join(out, "w_main_depth_sil_scaled_casia-only_s0_e2.weights.h5"))
        dst = paper3.build(1, S, 22, pretrained=False, net="triplet")[0]
        paper3.start_from_casia(argparse.Namespace(out=out, seed=0, net="triplet", init="casia"), dst, 1, S)
        check("start_from_casia: every layer but the classifier copied from the CASIA-B network; the classifier "
              "is the 22's",
              all(np.array_equal(x, y) for ls, ld in zip(src.layers, dst.layers) if ld.name != "cls"
                  for x, y in zip(ls.get_weights(), ld.get_weights()))
              and tuple(dst.get_layer("cls").kernel.shape) == (paper3.DIM, 22)
              and tuple(src.get_layer("cls").kernel.shape) == (paper3.DIM, 3))
        train(prep, out, paper3.run_lines("casiaft", "triplet")[0])
        jl = paper3.run_lines("joint", "triplet")
        train(prep, out, jl[0])
        log_j = json.load(open(sorted(glob.glob(os.path.join(out, "run_main_depth_sil_scaled_casia-joint_s0_*.json")))[-1]))
        e_j = paper3.load_emb(os.path.join(out, "emb_main_depth_sil_scaled_casia-joint_s0_e2.npz"))
        jw = paper3.build(1, S, 3 + 22, pretrained=False, net="triplet")[0]
        jw.load_weights(os.path.join(out, "w_main_depth_sil_scaled_casia-joint_s0_e2.weights.h5"))
        check("joint training: CASIA-B's 3 people and the 22 in one classifier of 25 (CASIA-B's ids 001-003, which "
              "BIWI's people share, kept apart), (96 + 22 x 40) // 32 steps per epoch, CASIA_E epochs, the 28 "
              "embedded after each like a main run; run list joint 5 (ImageNet start, seeds 0 to 4), triplet only",
              log_j["steps_per_epoch"] == (96 + 22 * 40) // 32 and len(log_j["epochs"]) == paper3.CASIA_E
              and tuple(jw.get_layer("cls").kernel.shape) == (paper3.DIM, 25)
              and np.array_equal(e_j["rows"], e_base["rows"])
              and os.path.exists(os.path.join(out, "emb_main_depth_sil_scaled_casia-joint_s0_e1.npz"))
              and len(jl) == 5 and all(l.startswith("--kind joint ") and "--init imagenet" in l and f"--seed {s} " in l
                                       for s, l in enumerate(jl))
              and paper3.run_lines("joint", "siamese") == [])
        sc = paper3.run_lines("scratch", "triplet")
        for line in (sc[0], sc[5], paper3.run_lines("scratchft", "triplet")[0]):
            train(prep, out, line)       # CASIA-B from scratch, the 22 from scratch, the 22 after CASIA-B
        log_sc = json.load(open(sorted(glob.glob(
            os.path.join(out, "run_main_depth_sil_scaled_scratch-casia-only_s0_*.json")))[-1]))
        w_of = lambda n, e: os.path.join(out, f"w_main_depth_sil_scaled_{n}_s0_e{e}.weights.h5")
        pre_sc = paper3.build(1, S, 3, pretrained=False, net="triplet", scratch=True)[0]
        pre_sc.load_weights(w_of("scratch-casia-only", paper3.SCRATCH_CASIA_E))
        ft_sc = paper3.build(1, S, 22, pretrained=False, net="triplet", scratch=True)[0]
        paper3.start_from_casia(argparse.Namespace(out=out, seed=0, net="triplet", init="scratch-casia"), ft_sc, 1, S)
        for n in ("scratch", "scratch-casia"):
            paper3.build(1, S, 22, pretrained=False, net="triplet", scratch=True)[0].load_weights(w_of(n, 2))
        conv1 = lambda m: [l for l in m.layers if isinstance(l, tf.keras.layers.Conv2D)][0].filters
        check("paper 2's CNN from scratch: CASIA-B pretraining for SCRATCH_CASIA_E epochs with checkpoints 2, 5 "
              "and SCRATCH_CASIA_E (scratch-casia-only), the 22 from scratch (scratch) and from that network "
              "(scratch-casia), all built with build_alexnet; start_from_casia copies that network",
              paper3.SCRATCH_CASIA_E == 10 and len(log_sc["epochs"]) == 10 and log_sc["steps_per_epoch"] == 3
              and all(os.path.exists(os.path.join(out, f"emb_main_depth_sil_scaled_scratch-casia-only_s0_e{e}.npz"))
                      for e in (2, 5, 10))
              and all(os.path.exists(os.path.join(out, f"emb_main_depth_sil_scaled_{n}_s0_e2.npz"))
                      for n in ("scratch", "scratch-casia"))
              and conv1(pre_sc) == 4 and conv1(paper3.build(1, S, 3, pretrained=False, net="triplet")[0]) == 8
              and all(np.array_equal(x, y) for ls, ld in zip(pre_sc.layers, ft_sc.layers) if ld.name != "cls"
                      for x, y in zip(ls.get_weights(), ld.get_weights())))
        hiride_train.build_alexnet = real_alexnet
        m96, _, bb96 = paper3.build(1, 96, 3, pretrained=False, net="triplet", scratch=True)
        hiride_train.build_alexnet = tiny_alexnet
        out96 = m96(np.zeros((2, 96, 96, 1), np.float32), training=False)
        check("paper 2's CNN from scratch in build: five convolutional blocks (96 11x11 with stride 4, 256 5x5, "
              "384, 384 and 256 3x3), row-wise pooling (two rows of 256 at 96 pixels), then the branch",
              [tuple(l.kernel.shape) for l in m96.layers if isinstance(l, tf.keras.layers.Conv2D)]
              == [(11, 11, 1, 96), (5, 5, 96, 256), (3, 3, 256, 384), (3, 3, 384, 384), (3, 3, 384, 256)]
              and tuple(bb96.output_shape) == (None, 512)
              and [tuple(o.shape) for o in out96] == [(2, paper3.DIM), (2, paper3.DIM), (2, 3)])
        refused = []
        for line, why in (("--kind main --modality depth --condition sil_scaled --seed 3 --init casia", "missing"),
                          ("--kind casia --modality depth --condition scale_removed --seed 0", "CASIA-B runs"),
                          ("--kind pilot --modality depth --condition sil_scaled --seed 0 --init casia", "--init casia"),
                          ("--kind casia --modality depth --condition sil_scaled --seed 0 --epochs 0", "trains"),
                          ("--kind main --modality depth --condition sil_scaled --seed 3 --init scratch-casia",
                           "(runs scratch)"),
                          ("--kind fold --modality depth --condition sil_scaled --seed 0 --init scratch-casia",
                           "scratch-casia are"),
                          ("--kind casia --modality depth --condition sil_scaled --seed 0 --init random", "starts from"),
                          ("--kind joint --modality depth --condition sil_scaled --seed 0", "starts from ImageNet")):
            try:
                train(prep, out, line)
                refused.append(False)
            except SystemExit as x:
                refused.append(why in str(x))
        check("fine-tuning from the CASIA-B network writes the casia network's files; refused without the "
              "pretrained seed (also from scratch), for another input, outside the main runs (also from "
              "scratch), untrained, and CASIA-B pretraining from neither ImageNet nor scratch",
              os.path.exists(os.path.join(out, "emb_main_depth_sil_scaled_casia_s0_e2.npz")) and all(refused))
        paper3.main(["table", "--out", out, "--E", "2"])
        tc = [c for c in latest("table_E2_frame")["pair_minus_triplet"] if c["input"] == "sil_scaled"]
        paper3.main(["pairs", "--out", out, "--E", "2"])
        pc = [c for c in latest("pairs_E2")["contrasts"] if c["input"] == "sil_scaled"]
        both = paper3.PRE_NETS + paper3.SCRATCH_NETS
        cm = paper3.cells_main(argparse.Namespace(out=out, E=2, E_siamese=None))
        emb_of = lambda n, e: os.path.join(out, f"emb_main_depth_sil_scaled_{n}_s0_e{e}.npz")
        ft = paper3.run_lines("scratchft", "triplet")
        check("table and pairs: the CASIA-B and scratch networks minus triplet, and scratch-casia and "
              "scratch-casia-only also minus scratch, on the normalised silhouette, seed 0, every protocol of "
              "each; scratch-casia-only scored at SCRATCH_CASIA_E, the others at E; run lists casia 6 (ImageNet "
              "start named), casiaft 5, scratch 10 (task i of scratchft needs task i of scratch), scratchft 5, "
              "none for the other networks",
              sorted((c["network"], c["against"], c["protocol"]) for c in tc)
              == sorted([(n, paper3.NET, p) for n in both for p in paper3.PROTOCOLS]
                        + [(n, "scratch", p) for n in paper3.SCRATCH_NETS[1:] for p in paper3.PROTOCOLS])
              and all(c["seeds"] == [0] for c in tc)
              and sorted((c["contrast"], c["protocol"]) for c in pc)
              == sorted([(f"{n} minus triplet", p) for n in both for p in ("same", "cross")]
                        + [(f"{n} minus scratch", p) for n in paper3.SCRATCH_NETS[1:] for p in ("same", "cross")])
              and len(pre) == 6 and all("--init imagenet" in l for l in pre[:5])
              and len(paper3.run_lines("casiaft", "triplet")) == 5 and len(sc) == 10 and len(ft) == 5
              and all(sc[s].startswith("--kind casia ") and f"--seed {s} " in sc[s]
                      and sc[5 + s].startswith("--kind main ") and f"--seed {s} " in sc[5 + s]
                      and f"--seed {s} " in ft[s] for s in range(5))
              and cm[("depth", "sil_scaled", "scratch-casia-only")] == {0: emb_of("scratch-casia-only", 10)}
              and cm[("depth", "sil_scaled", "scratch")] == {0: emb_of("scratch", 2)}
              and cm[("depth", "sil_scaled", "scratch-casia")] == {0: emb_of("scratch-casia", 2)}
              and paper3.run_lines("scratch", "siamese") == paper3.run_lines("scratchft", "pairbce") == [])
        parts, nb = ["--partners", "casia-only,casia-joint"], paper3.N_WIN_BOOT
        paper3.N_WIN_BOOT = 100      # the intervals are only range-checked here
        paper3.main(["winpairs", "--out", out, "--E", "2", "--prep", prep, "--folds"] + parts)
        wqf = latest("winpairs_E2_w4_partners_folds")    # seed 0: the fold networks have no other seed
        for line in (pre[1], jl[1]):                       # a second seed of both partners, for the averaging
            train(prep, out, line)
        paper3.main(["winpairs", "--out", out, "--E", "2", "--prep", prep] + parts)
        wq = latest("winpairs_E2_w4_partners")             # seeds 0 and 1
        paper3.N_WIN_BOOT = nb
        q = {(r["arm"], r["protocol"], r["scoring"]): r for r in wq["rows"] + wqf["rows"]}
        wpc = {(r["protocol"], r["scoring"]): r for r in wp["rows"]
               if (r["modality"], r["input"], r["network"]) == ("depth", "scale_removed", "random")}
        at0 = lambda r: r["auroc_per_seed"][r["seeds"].index(0)]
        single = ["depth", "depth + measurements"] + [f"depth + measurements + {p}" for p in ("casia-only", "casia-joint")]
        keys = lambda arm: [(arm, pr, sc) for pr in paper3.PROTOCOLS for sc in single + [f"seeds averaged: {x}"
                                                                                       for x in single[1:]]]
        emb = lambda n, s: paper3.load_emb(os.path.join(out, f"emb_main_depth_{n}_s{s}_e2.npz"))
        em = [emb("scale_removed_random", s) for s in (0, 1)]
        ec = [emb("sil_scaled_casia-only", s) for s in (0, 1)]
        t28 = sorted(set(em[0]["subject"][em[0]["seq"] != "Training"].tolist()))
        tf28, PWx = paper3.test_folds(t28), paper3.pair_weights(exf, t28)
        fo = {x: f for f, h in enumerate(tf28) for x in h}
        okm = exf.full_body[em[0]["rows"]]
        hg_s, hg_b = paper3.window_blocks(em[0], okm, "Training", t28)
        hp_s, hp_b = paper3.window_blocks(em[0], okm, "Testing/Walking", t28)
        hfg, hfp, him = np.array([fo[x] for x in hg_s]), np.array([fo[x] for x in hp_s]), hg_s[:, None] != hp_s[None, :]
        hz = lambda X: paper3.znorm_by_others(X, hfg, hfp, him)
        hcos = lambda E: paper3.codes_on(E, hg_b, em[0]) @ paper3.codes_on(E, hp_b, em[0]).T
        hzm = paper3.measure_two_day_z(paper3.window_measures(exf.M, em[0]["rows"], hg_b),
                                       paper3.window_measures(exf.M, em[0]["rows"], hp_b), hfg, hfp, him, PWx)
        hau = lambda Z, sm: paper3.auroc(Z[sm], Z[~sm])
        hand_one = hau(hz(hcos(em[0])) + hzm + hz(hcos(ec[0])), ~him)
        hand_avg = hau(hz((hcos(em[0]) + hcos(em[1])) / 2) + hzm + hz((hcos(ec[0]) + hcos(ec[1])) / 2), ~him)
        hand_fold = []               # arm one, seed 0, across sessions, + measurements + casia-only, fold by fold
        for k in range(4):
            ek = paper3.load_emb(os.path.join(out, f"emb_fold{k}_one_depth_scale_removed_random_s0_e2.npz"))
            okk = exf.full_body[ek["rows"]]
            gs_, gb_ = paper3.window_blocks(ek, okk, "Training", tf28[k])
            ps_, pb_ = paper3.window_blocks(ek, okk, "Testing/Walking", tf28[k])
            Zk = (paper3.label_free(paper3.window_codes(ek["feats"], gb_) @ paper3.window_codes(ek["feats"], pb_).T)
                  + paper3.label_free(paper3.measure_pair_scores(paper3.window_measures(exf.M, ek["rows"], gb_),
                                                                 paper3.window_measures(exf.M, ek["rows"], pb_), PWx[(k, k)]))
                  + paper3.label_free(paper3.codes_on(ec[0], gb_, ek) @ paper3.codes_on(ec[0], pb_, ek).T))
            hand_fold.append(hau(Zk, gs_[:, None] == ps_[None, :]))
        ef0 = paper3.load_emb(os.path.join(out, "emb_fold0_one_depth_scale_removed_random_s0_e2.npz"))
        gb_f = paper3.window_blocks(ef0, exf.full_body[ef0["rows"]], "Training", tf28[0])[1]
        gb_m = paper3.window_blocks(em[0], okm, "Training", tf28[0])[1]
        qc = wq["contrasts"] + wqf["contrasts"]
        parts_q = dict(
            seeds=wq["seeds"] == [0, 1] and wqf["seeds"] == [0],
            rows=sorted(q) == sorted(keys("all 28") + [k for arm in ("main", "one", "two", "two22") for k in keys(arm)]),
            as_winpairs=all(abs(at0(q[("all 28", pr, "depth")]) - at0(wpc[(pr, "network")])) < 1e-9
                            and abs(at0(q[("all 28", pr, "depth + measurements")])
                                    - at0(wpc[(pr, "network + measurements, two-day weights")])) < 1e-9
                            for pr in paper3.PROTOCOLS),
            partner_by_hand=abs(at0(q[("all 28", "cross", "depth + measurements + casia-only")]) - hand_one) < 1e-9,
            averaged_by_hand=abs(q[("all 28", "cross", "seeds averaged: depth + measurements + casia-only")]["auroc"]
                                 - hand_avg) < 1e-9,
            folds_by_hand=abs(q[("one", "cross", "depth + measurements + casia-only")]["auroc"]
                              - np.mean(hand_fold)) < 1e-9,
            folds_depth_as_winpairs=all(abs(q[("one", r["protocol"], "depth")]["auroc"] - at0(r)) < 1e-9 for r in wf["rows"]
                                        if r["input"] == "scale_removed, arm one" and r["network"] == "random"),
            codes_on=np.allclose(paper3.codes_on(em[0], gb_f, ef0), paper3.window_codes(em[0]["feats"], gb_m))
            and len(gb_f) > 0 and not np.array_equal(ef0["rows"], em[0]["rows"]),
            contrasts=len(wq["contrasts"]) == 4 * 6 and len(wqf["contrasts"]) == 4 * (6 + 3 * 13)
            and all(abs(c["diff"] - q[(c["arm"], c["protocol"], c["scoring"])]["auroc"]
                        + q[tuple(c["against"])]["auroc"]) < 1e-9 for c in qc),
            ranges=all(0 <= r["lo"] <= r["hi"] <= 1 for r in wq["rows"] + wqf["rows"]))
        print("winpairs --partners, each part:", parts_q, "by hand:", hand_one, hand_avg, np.mean(hand_fold))
        check("winpairs --partners: on all 28 (seeds 0 and 1) and with --folds (seed 0; arms main, one, two and two22), "
              "4 protocols x (depth, + measurements, + each partner, and those with the seeds averaged); depth and depth "
              "+ measurements are winpairs' network and network + two-day measurements; depth + measurements + "
              "casia-only across sessions equals the hand sum of the standardised scores, seed 0 and the two seeds' "
              "cosines averaged, and per fold with every score standardised by its fold's pairs; arm one's depth is "
              "winpairs --folds'; a partner's codes on a fold network's windows are its codes on the same frames; each "
              "contrast is the difference of its rows", all(parts_q.values()))
    print("ALL CHECKS HELD" if not FAILS else f"{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
