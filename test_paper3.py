"""Test of paper3.py on a small synthetic prep, with a tiny stand-in network (under a minute).

    python test_paper3.py
"""
import argparse
import glob
import json
import os
import sys
import tempfile

import numpy as np

import paper3

S = 32                     # image size of the synthetic prep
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
    np.savez(os.path.join(d, "cues.npz"), cues=cues, feats=np.array(["n_person_px", "top_touch", "bot_touch"]))
    from hiride_metric import BASE_METRIC
    pid = np.array([int(x) for x in man["subject"]], dtype=np.float32)
    F = np.stack([1000 + 7 * pid * (k + 1) + rng.normal(0, 5, n) for k in range(len(BASE_METRIC) + 1)], 1)
    have = np.arange(n) % 10 != 3                                       # some frames have none
    np.savez(os.path.join(d, "metric_features.npz"), feats=F[have].astype(np.float32),
             names=np.array(list(BASE_METRIC) + ["stand_dist_mm"]), manifest_row=np.where(have)[0])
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


def tiny_backbone(input_shape, n_classes, pretrained=True, head="gap"):
    """Stand-in for paper 2's ConvNeXt-Tiny with the same tail (pooled -> Dropout -> Dense)."""
    import tensorflow as tf
    L = tf.keras.layers
    inp = L.Input(shape=input_shape)
    x = L.GlobalAveragePooling2D()(L.Conv2D(8, 3, strides=2, activation="relu")(inp))
    out = L.Dense(n_classes, activation="softmax")(L.Dropout(0.3)(x))
    return tf.keras.Model(inp, out)


def train(prep, out, line):
    paper3.main(["train", "--prep", prep, "--out", out, "--no-mixed", "--init", "random",
                 "--epochs", "2", "--ckpts", "1,2"] + line.split())


def main():
    import hiride_train
    hiride_train.build_convnext = tiny_backbone
    paper3.CKPTS = (1, 2)
    paper3.NET = "random"
    paper3.WINDOW = 4
    check("validation folds of 22 have sizes 5, 5, 4, 4, 4",
          [len(f) for f in paper3.val_folds([f"{p:03d}" for p in range(22)])] == [5, 5, 4, 4, 4])
    G = np.array([[1, 0], [0, 1], [1, 0]], np.float32)
    r = paper3.ranks(G, np.array(["a", "b", "c"]), np.array([[1, 0]], np.float32), np.array(["a"]))
    check("a tie with another person ranks the true person second", list(r) == [2])
    check("AUROC: 1 when every enrolled score is higher, 0.5 for ties, 0 when all are lower",
          paper3.auroc([2, 3], [1]) == 1.0 and paper3.auroc([1], [1]) == 0.5 and paper3.auroc([0], [1, 2]) == 0.0)
    lines = paper3.run_lines()
    check("run list: 6 pilot, 20 main, 4 untrained", len(lines) == 30
          and sum("pilot" in l for l in lines) == 6 and sum("--epochs 0" in l for l in lines) == 4)
    check("fold runs: 2 modalities x 2 arms x 4 folds x 5 seeds = 80", len(paper3.run_lines("folds")) == 80)
    extra = paper3.run_lines("inputs")
    check("input manipulations: 35 depth and 25 colour runs, no colour silhouette",
          len(extra) == 60 and sum("depth" in l for l in extra) == 35
          and not any("rgb" in l and "silhouette" in l or "rgb" in l and "sil_scaled" in l for l in extra))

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
        paper3.main(["folds", "--out", out, "--E", "2"])
        f = latest("folds_E2_frame")
        check("folds: both arms pooled over 4 folds and two minus one reported",
              {"depth_one", "depth_two", "depth_two_minus_one"} <= set(f))
        paper3.main(["reject", "--out", out, "--E", "2"])
        rj = latest("reject_E2_frame_best")["rows"]
        check("rejection: 2 modalities x 2 inputs x 2 protocols; AUROC in [0, 1]; identified at 1% "
              "false acceptance <= at 10% <= without rejection",
              len(rj) == 8 and all(0 <= r["auroc"] <= 1 and r["dir_far1"] <= r["dir_far10"] + 1e-12
                                   <= r["closed_rank1"] + 2e-12 for r in rj))
        try:
            paper3.main(["reject", "--out", out, "--E", "2", "--prep", prep, "--measure"])
            check("reject refuses --measure (standardised scores cannot be thresholded)", False)
        except SystemExit as x:
            check("reject refuses --measure (standardised scores cannot be thresholded)", "standardised" in str(x))
        paper3.main(["reject", "--out", out, "--E", "2", "--unit", "recording"])
        rr = latest("reject_E2_recording_best")["rows"]
        check("rejection over whole recordings runs and stays within [0, 1]",
              len(rr) == 8 and all(0 <= r["auroc"] <= 1 and 0 <= r["dir_far10"] <= 1 for r in rr))
        paper3.main(["reject", "--out", out, "--E", "2", "--folds", "--diagnose"])
        rf = latest("reject_E2_frame_best_folds")["rows"]
        d0 = rf[0]["diagnosis"] if rf else {}
        check("rejection with the fold networks: depth arms one and two, with the diagnosis stored",
              [r["input"] for r in rf] == ["scale_removed, arm one", "scale_removed, arm two"]
              and {"best_correct", "best_wrong", "best_unknown", "true_score", "auroc_true_vs_unknown"} <= set(d0))
        check("run list: 15 colour-mask runs", len(paper3.run_lines("rgbmask")) == 15)
        check("run list: 20 cohort runs", len(paper3.run_lines("cohort")) == 20)
        check("run list: 40 runs of the 43-person arm", len(paper3.run_lines("folds43")) == 40)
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
              and len(pr["colour_minus_depth"]) == 6 and rows_p[("depth", "full", "same")]["auroc"] > 0.9)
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
        for line in ("depth --condition scale_removed --seed 0", "depth --condition scale_removed --seed 1",
                     "rgb --condition scale_removed --seed 0"):
            train(prep, out, f"--kind main --modality {line} --cohort --cohort-e 2")
        c0 = paper3.load_emb(os.path.join(out, "cohort_main_depth_scale_removed_random_s0_e2.npz"))
        check("cohort: the 22 training people's first-session frames, embedded with the saved network",
              sorted(set(c0["subject"])) == paper3.people(man)[0] and set(c0["seq"]) == {"Training"}
              and len(c0["rows"]) == 22 * 40)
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
        check("rule consistency over whole recordings: 8 rows, scores are shares of frames in [0, 1]",
              len(rc) == 8 and all(0 <= r["auroc"] <= 1 and 0 <= r["diagnosis"]["best_unknown"] <= 1 for r in rc))
        try:
            paper3.main(["reject", "--out", out, "--E", "2", "--rule", "consistency"])
            check("rule consistency refuses single frames", False)
        except SystemExit as x:
            check("rule consistency refuses single frames", "window or recording" in str(x))
    print("ALL CHECKS HELD" if not FAILS else f"{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
