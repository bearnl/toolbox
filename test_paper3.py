"""Test of paper3.py on a small synthetic prep, with a tiny stand-in network (under a minute).

    python test_paper3.py
"""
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
    np.savez(os.path.join(d, "cues.npz"), cues=np.tile([5000.0, 0.0, 0.0], (n, 1)),
             feats=np.array(["n_person_px", "top_touch", "bot_touch"]))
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
    check("validation folds of 22 have sizes 5, 5, 4, 4, 4",
          [len(f) for f in paper3.val_folds([f"{p:03d}" for p in range(22)])] == [5, 5, 4, 4, 4])
    G = np.array([[1, 0], [0, 1], [1, 0]], np.float32)
    r = paper3.ranks(G, np.array(["a", "b", "c"]), np.array([[1, 0]], np.float32), np.array(["a"]))
    check("a tie with another person ranks the true person second", list(r) == [2])
    lines = paper3.run_lines()
    check("run list: 6 pilot, 20 main, 4 untrained", len(lines) == 30
          and sum("pilot" in l for l in lines) == 6 and sum("--epochs 0" in l for l in lines) == 4)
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
        n_emb = len(glob.glob(os.path.join(out, "emb_*.npz")))
        check(f"every run wrote its embeddings ({n_emb} files, expected 2 x (3 x 2 + 4 x 2 + 1) + 4 x 2 = 38)", n_emb == 38)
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
        check("pilot and table each wrote a result", {"pilot", "table_E2"} <= set(res))
        t = res.get("table_E2", {})
        rows = t.get("rows", [])
        check("table: 10 cells x 4 protocols, rates within [0, 1]",
              len(rows) == 40 and all(0 <= r["rank1"] <= 1 and 0 <= r["lo"] <= r["hi"] <= 1 for r in rows))
        cm = t.get("colour_minus_depth", [])
        check("colour minus depth for 4 input-network pairs x 4 protocols, none for depth-only inputs",
              len(cm) == 16 and not any(c["input"] in ("bg_plate", "sil_scaled") for c in cm)
              and sum(c["input"] == "interior_only" for c in cm) == 4)
    print("ALL CHECKS HELD" if not FAILS else f"{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
