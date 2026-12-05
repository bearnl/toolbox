#!/usr/bin/env python3
"""How does the operating point scale with COHORT SIZE?

    python hiride_cohort.py --prep $SCRATCH/hiride2/prep --runs $SCRATCH/hiride2/runs \
        --arch alexnet/stripe/aug8/tf10 --condition scale_removed --full-body \
        --out $SCRATCH/hiride2/results

49.90 % at R4 is on 28 enrolled people, where chance is 3.57 %. That figure is
bound to the gallery it was measured on, and identification gets harder as the
gallery grows. A deployment reader -- a care bedroom enrolling six residents, a
ward enrolling sixty -- needs the CURVE so they can find their own cohort on
it. This is one of the two open external-validity axes (handoff section 3); the
other is a second corpus, which no analysis of this one can supply.

TWO ARMS, WITH DIFFERENT STANDING:

  metric  RETRAINED per cohort. The RandomForest is refitted on exactly the K
          enrolled subjects, so this is a real measurement.
  cnn     APPROXIMATED. The network was trained once on all 28 classes; only
          the decision is restricted to the K enrolled columns. That is not the
          same as training on K, and it is stated rather than hidden -- wave 18
          retrains the CNN per cohort at K = 7/14/21 precisely so the gap
          between the two can be quantified instead of assumed.

THREE DRAWS PER K by default. One subset of seven people is a sample of an
easy-or-hard cohort, not a measurement of cohort size; the spread across draws
is reported next to the mean because at small K it is large.
"""
import os
import json
import argparse
import numpy as np

from hiride_data import load_manifest, make_split, eligible_mask
from hiride_fuse import cnn_cells, load_metric
from hiride_sequence import windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--policy", default="R4_cross_session")
    ap.add_argument("--modality", default="depth")
    ap.add_argument("--arch", default="alexnet/stripe/aug8/tf10")
    ap.add_argument("--condition", default="scale_removed")
    ap.add_argument("--features", default="metric",
                    choices=("metric", "shape", "metric+shape"))
    ap.add_argument("--cohorts", default="4,7,10,14,21,28")
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--window", type=int, default=25)
    ap.add_argument("--full-body", action="store_true")
    ap.add_argument("--agg", choices=("geo", "mean"), default="geo",
                    help="window decision rule: product rule (geo, the historical default) or the "
                         "arithmetic mean of per-frame posteriors, which is immune to the float16 veto "
                         "that hiride_errors.py found suppressing the metric model (HIRIDE_HANDOFF 14.15). "
                         "The fused posterior is normalised per frame, as in hiride_sequence.py: under geo "
                         "that changes nothing, under mean an unnormalised product would weight frames by "
                         "their agreement mass.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.out:
        os.makedirs(args.out, exist_ok=True)
    Ks = [int(x) for x in args.cohorts.split(",")]

    man = load_manifest(os.path.join(args.prep, "manifest.npz"))
    full, have, cols, keep = load_metric(args.prep, man, args.features)
    subj_all = np.asarray(man["subject"], dtype=str)
    if args.full_body:
        zc = np.load(os.path.join(args.prep, "cues.npz"), allow_pickle=False)
        gate = eligible_mask(zc["cues"], [str(f) for f in zc["feats"]], full_body=True)
        keep = keep & gate
    else:
        gate = None

    cells = cnn_cells(args.runs, args.policy, args.modality, args.arch, args.condition)
    if not cells:
        raise SystemExit(f"no runs for {args.arch} {args.condition} at {args.policy}")
    from sklearn.ensemble import RandomForestClassifier

    hdr = (f"{'K':>4s}{'chance':>9s}{'draws':>7s}{'cnn frame':>11s}{'metric frame':>14s}"
           f"{'cnn @W':>9s}{'metric @W':>12s}{'geo @W':>9s}{'x chance':>10s}"
           f"{'spread @W':>11s}{'cnn retrain':>13s}{'met(rt-draws)@W':>17s}"
           f"{'geo retrain @W':>16s}")
    print(f"\n{args.policy}  {args.modality}  {args.arch}  {args.condition}"
          f"{'  [full-body gated]' if args.full_body else ''}"
          f"   W={args.window} frames/decision\n")
    print(hdr); print("-" * len(hdr))
    report = {"_meta": dict(policy=args.policy, arch=args.arch,
                            condition=args.condition, features=args.features,
                            full_body=bool(args.full_body), window=args.window,
                            cohorts=Ks, draws=args.draws)}
    for K in Ks:
        per = {k: [] for k in ("cnn_f", "met_f", "cnn_w", "met_w", "geo_w", "cnn_rt",
                               "met_rt_draws_w", "met_rt_frames_w", "geo_rt_w")}
        for d in range(args.draws):
            accs = {k: [] for k in per}
            for meta, cm_path in cells:
                seed = int(meta["seed"])
                z = np.load(cm_path, allow_pickle=False)
                classes = [str(c) for c in z["classes"]]
                te_rows = z["test_rows"]
                sel = have[te_rows] & (gate[te_rows] if gate is not None else True)
                rows_s = te_rows[sel]
                truth = z["truth"].astype(int)[sel]
                prob = z["prob"].astype(np.float64)[sel]

                tr, _, _ = make_split(man, args.policy, seed=seed, keep=keep)
                common = sorted(set(subj_all[tr].tolist())
                                & set(subj_all[rows_s].tolist()))
                if K > len(common):
                    continue
                # SAME draw rule as hiride_train.py --cohort-seed, so the CPU
                # curve and wave 18's retrained points use identical cohorts
                # SORTED, and sorted immediately. The CNN arm indexes columns
                # through `cidx` (draw order) and the metric arm through
                # `cmapK` (sorted order); fusing them multiplied two different
                # orderings together, which put geo BELOW both of its own
                # inputs -- 37.43 % against cnn 62.76 % and metric 88.20 % at
                # K=4. Sorting here fixes every downstream index at once.
                # hiride_train.py uses this draw as a SET membership test, so
                # ordering does not change which subjects it picks.
                pick = np.sort(np.random.default_rng([d, K]).choice(
                    np.array(common), size=K, replace=False))
                cidx = np.array([classes.index(p) for p in pick if p in classes])
                if len(cidx) < K:
                    continue
                keepK = keep & np.isin(subj_all, pick)
                trK, _, _ = make_split(man, args.policy, seed=seed, keep=keepK)
                cmapK = {c: i for i, c in enumerate(pick.tolist())}
                trK = trK[np.array([s in cmapK for s in subj_all[trK]], bool)]
                if len(trK) < 40:
                    continue
                mrow = np.isin(subj_all[rows_s], pick)
                if mrow.sum() < 30:
                    continue
                rs, tt = rows_s[mrow], truth[mrow]
                # CNN: restrict the decision to the enrolled columns only
                sub = prob[mrow][:, cidx]
                # cidx now follows sorted(pick), so this is cmapK's order too
                gold = np.array([cmapK[s] for s in subj_all[rs]])
                accs["cnn_f"].append(float((sub.argmax(1) == gold).mean()))
                # The RETRAINED counterpart, if wave 18 covered this (K, draw).
                # Evaluated on the same gated frames as the approximation, and
                # both were TRAINED ungated, so the only difference is whether
                # the network saw K classes or 28.
                rt_cells = []
                for _rm, rpath in cnn_cells(args.runs, args.policy, args.modality,
                                            args.arch, f"{args.condition}/k{K}d{d}"):
                    rz = np.load(rpath, allow_pickle=False)
                    rr = rz["test_rows"]
                    rsel = have[rr] & (gate[rr] if gate is not None else True)
                    if rsel.sum() < 30:
                        continue
                    accs["cnn_rt"].append(
                        float((rz["pred"][rsel] == rz["truth"][rsel]).mean()))
                    rt_cells.append((rz, rsel))
                # metric: genuinely retrained on the K enrolled subjects
                rf = RandomForestClassifier(n_estimators=300, random_state=seed,
                                            n_jobs=-1)
                rf.fit(full[trK][:, cols],
                       np.array([cmapK[s] for s in subj_all[trK]]))
                pm = np.zeros((len(rs), K))
                pm[:, rf.classes_.astype(int)] = rf.predict_proba(full[rs][:, cols])
                goldK = gold
                accs["met_f"].append(float((pm.argmax(1) == goldK).mean()))
                # and the same, one decision per W frames within a recording
                assert list(cidx) == [classes.index(p) for p in pick], \
                    "cnn columns must follow sorted(pick) -- see the geo bug"
                sn = sub / np.clip(sub.sum(1, keepdims=True), 1e-12, None)
                pg = np.exp(np.log(sn + 1e-12) + np.log(pm + 1e-12))
                pg /= np.clip(pg.sum(1, keepdims=True), 1e-12, None)
                rec = np.array([f"{a}|{b}" for a, b in
                                zip(np.asarray(man["seq"], str)[rs], subj_all[rs])])
                frame = np.asarray(man["frame"])[rs].astype(np.int64)
                def win_acc(P, g, rec_a=rec, frame_a=frame):
                    ok = n = 0
                    for r in np.unique(rec_a):
                        m = np.flatnonzero(rec_a == r)
                        m = m[np.argsort(frame_a[m])]
                        for blk in windows(m, args.window):
                            score = (np.log(P[blk] + 1e-12).mean(0) if args.agg == "geo"
                                     else P[blk].mean(0))
                            ok += int(score.argmax() == g[blk[0]])
                            n += 1
                    return ok / max(n, 1)

                for name, P, g in (("cnn_w", sn, gold), ("met_w", pm, goldK),
                                   ("geo_w", pg, goldK)):
                    accs[name].append(win_acc(P, g))
                # 13.18: "the FUSION column inherits the optimism" of the
                # approximated CNN. Where wave 18 retrained the network on this
                # exact (K, draw), fuse the metric posteriors with the
                # RETRAINED posteriors on the shared frames instead -- this is
                # the honest fusion point for the curve. Class order matches by
                # construction: the trainer's classes are sorted subjects of
                # the drawn cohort, which is exactly sorted(pick) = cmapK.
                for rz, rsel in rt_cells:
                    rclasses = [str(c) for c in rz["classes"]]
                    if rclasses != [str(p) for p in pick]:
                        print(f"    !! K={K} d={d}: retrained classes differ from "
                              f"the draw -- skipped (retrained {rclasses[:3]}..., "
                              f"draw {[str(p) for p in pick][:3]}...)")
                        continue
                    rr = rz["test_rows"][rsel]
                    pos = {int(r): i for i, r in enumerate(rr)}
                    idx = np.array([pos.get(int(r), -1) for r in rs])
                    okr = idx >= 0
                    if okr.sum() < 30:
                        continue
                    rp = rz["prob"].astype(np.float64)[rsel][idx[okr]]
                    rp /= np.clip(rp.sum(1, keepdims=True), 1e-12, None)
                    pg_rt = np.exp(np.log(rp + 1e-12) + np.log(pm[okr] + 1e-12))
                    pg_rt /= np.clip(pg_rt.sum(1, keepdims=True), 1e-12, None)
                    accs["geo_rt_w"].append(
                        win_acc(pg_rt, goldK[okr], rec[okr], frame[okr]))
                    accs["met_rt_frames_w"].append(
                        win_acc(pm[okr], goldK[okr], rec[okr], frame[okr]))
            if accs["geo_rt_w"] and accs["met_w"]:
                accs["met_rt_draws_w"] = list(accs["met_w"])
            for k in per:
                if accs[k]:
                    per[k].append(float(np.mean(accs[k])))
        if not per["met_w"]:
            print(f"{K:>4d}   (no usable draws)")
            continue
        m = {k: 100 * float(np.mean(v)) for k, v in per.items() if v}
        spread = 100 * (max(per["geo_w"]) - min(per["geo_w"])) if per["geo_w"] else 0
        print(f"{K:>4d}{100/K:>8.2f}%{len(per['met_w']):>7d}{m['cnn_f']:>10.2f}%"
              f"{m['met_f']:>13.2f}%{m['cnn_w']:>8.2f}%{m['met_w']:>11.2f}%"
              f"{m['geo_w']:>8.2f}%{m['geo_w'] * K / 100:>9.1f}x"
              f"{spread:>10.1f}pp"
              + (f"{m['cnn_rt']:>11.2f}% " if 'cnn_rt' in m else f"{'--':>13s}")
              + (f"{m['met_rt_draws_w']:>15.2f}% " if 'met_rt_draws_w' in m else f"{'--':>17s}")
              + (f"{m['geo_rt_w']:>14.2f}% " if 'geo_rt_w' in m else f"{'--':>16s}"))
        report[str(K)] = dict(mean=m, spread_geo_w=spread,
                              draws={k: v for k, v in per.items()})

    print("\nREAD: `metric` is RETRAINED per cohort and is a real measurement. `cnn` is")
    print("APPROXIMATED -- trained once on all 28 classes, with only the decision")
    print("restricted to the K enrolled columns; wave 18 retrains it per cohort so the")
    print("size of that approximation can be quantified. `spread` is the range across")
    print("draws: at small K a cohort can be easy or hard, and the mean hides that.")
    print("`geo retrain @W` fuses metric with the RETRAINED posteriors where wave 18")
    print("covered the (K, draw) -- the honest fusion point; `geo @W` inherits the")
    print("approximated CNN's optimism and must be labelled an upper bound where the")
    print("retrained column is absent.")
    if args.out:
        path = os.path.join(args.out, "cohort.json")
        json.dump(report, open(path, "w"), indent=1)
        print(f"\n[written] {path}")


if __name__ == "__main__":
    main()
