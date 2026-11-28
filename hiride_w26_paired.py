"""Wave 26: the narrowed depth range against its reference, paired on identical frames.

    python hiride_w26_paired.py --runs $SCRATCH/hiride2/runs
    python hiride_w26_paired.py --runs $SCRATCH/hiride2/runs --conds sil_scaled   # smoke test

hiride_stats.py gives every cell its own interval, and its paired outputs pair a
cell with its colour twin or with its full-frame twin. Neither pairs a narrowed
range with the 6,000 mm reference, which is the comparison Table VII of the
manuscript needs. This script does that one comparison the way the manuscript
states differences are computed (Section V-D): on identical test frames, with one
resample of people per bootstrap replicate shared by all seeds.

For each condition it prints the mean over seeds, the sample standard deviation,
the interval over people, and the difference from the reference with its interval.
It refuses to pair two cells whose test frames differ, and it says so when a
condition has fewer than five seeds or an expected width is missing.

Reads only the cells it needs (not the whole runs folder), so it is light enough
for a login node.
"""
import os
import glob
import json
import argparse

import numpy as np

from hiride_keys import cell_key
from hiride_stats import joint_cluster_boot, boot_rng

EXPECTED = ("scale_removed/slab1200", "scale_removed/slab600", "scale_removed/slab300")


def load(runs, policy, modality, arch, wanted):
    """{condition: {seed: cell}} for the cells of one (policy, modality, arch)."""
    out = {}
    pat = os.path.join(runs, f"results_{policy}_{modality}_{arch}_*.json")
    for f in sorted(glob.glob(pat)):
        with open(f) as fh:
            r = json.load(fh)
        key = cell_key(r)
        pol, _guard, mod, arc, cond, perm = key
        if (pol, mod, arc, perm) != (policy, modality, arch, False):
            continue
        if not wanted(cond):
            continue
        cm = f.replace("results_", "cm_").replace(".json", ".npz")
        if not os.path.exists(cm):
            print(f"  [skip] {os.path.basename(f)} has no per-frame file")
            continue
        z = np.load(cm, allow_pickle=False)
        if "test_rows" not in z.files:
            print(f"  [skip] {os.path.basename(cm)} has no test_rows")
            continue
        seed = int(r["seed"])
        if seed in out.get(cond, {}):
            raise SystemExit(f"two files for {cond} seed {seed}: refusing to choose")
        out.setdefault(cond, {})[seed] = dict(
            meta=r, file=os.path.basename(f), rows=z["test_rows"],
            subj=z["test_subject"].astype(str),
            correct=(z["pred"] == z["truth"]).astype(np.float64))
    return out


def width(cond):
    """Sort key: the reference first, then widths from wide to narrow."""
    if "/slab" in cond:
        return -int(cond.split("/slab")[1].split("/")[0])
    return -10 ** 9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--policy", default="R4_cross_session")
    ap.add_argument("--modality", default="depth")
    ap.add_argument("--arch", default="alexnet")
    ap.add_argument("--ref", default="scale_removed")
    ap.add_argument("--conds", nargs="*", default=None,
                    help="conditions to compare with --ref; default every "
                         "<ref>/slab<mm> found")
    ap.add_argument("--boot", type=int, default=20000)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    if args.conds:
        names = set(args.conds) | {args.ref}
        wanted = lambda c: c in names
    else:
        wanted = lambda c: c == args.ref or c.startswith(args.ref + "/slab")
    cells = load(args.runs, args.policy, args.modality, args.arch, wanted)
    if args.ref not in cells:
        raise SystemExit(f"reference cell {args.ref} not found in {args.runs}")
    ref = cells[args.ref]

    print(f"\n{args.policy}  {args.modality}  {args.arch}   reference: {args.ref} "
          f"(seeds {sorted(ref)})")
    hdr = (f"{'condition':<26s}{'n':>3s}{'mean %':>9s}{'SD(n-1)':>9s}"
           f"{'95% CI over people':>22s}{'diff pp':>10s}{'95% CI of diff':>20s}"
           f"{'n_train':>9s}{'n_test':>8s}")
    print(hdr)
    print("-" * len(hdr))
    report = {}
    for cond in sorted(cells, key=width):
        g = cells[cond]
        seeds = sorted(g)
        accs = np.array([g[s]["correct"].mean() for s in seeds])
        sd1 = float(accs.std(ddof=1)) if len(seeds) > 1 else float("nan")
        lo, hi = joint_cluster_boot([(g[s]["correct"], g[s]["subj"]) for s in seeds],
                                    boot_rng(0, ("w26cell", cond)), args.boot)
        rec = dict(n_seeds=len(seeds), seeds=seeds, mean=float(accs.mean()), sd=sd1,
                   ci=[lo, hi], per_seed=[float(a) for a in accs],
                   n_train=g[seeds[0]]["meta"].get("n_train"),
                   n_test=int(len(g[seeds[0]]["rows"])))
        dtxt = ctxt = ""
        if cond != args.ref:
            shared = [s for s in seeds if s in ref]
            parts, dseed = [], []
            for s in shared:
                a, b = g[s], ref[s]
                if not np.array_equal(a["rows"], b["rows"]):
                    raise SystemExit(f"{cond} seed {s}: test frames differ from the "
                                     f"reference ({a['file']} vs {b['file']}); not paired")
                d = a["correct"] - b["correct"]
                parts.append((d, a["subj"]))
                dseed.append(float(d.mean()))
            if parts:
                dlo, dhi = joint_cluster_boot(parts, boot_rng(0, ("w26diff", cond)),
                                              args.boot)
                rec.update(diff=float(np.mean(dseed)), diff_ci=[dlo, dhi],
                           diff_per_seed=dseed, paired_seeds=shared)
                dtxt = f"{100 * rec['diff']:+.2f}"
                ctxt = f"[{100 * dlo:+.1f}, {100 * dhi:+.1f}]"
        report[cond] = rec
        print(f"{cond:<26s}{len(seeds):>3d}{100 * rec['mean']:>9.2f}{100 * sd1:>9.2f}"
              f"{'[%.1f, %.1f]' % (100 * lo, 100 * hi):>22s}{dtxt:>10s}{ctxt:>20s}"
              f"{str(rec['n_train']):>9s}{rec['n_test']:>8d}")
        print("    per seed: " + ", ".join(f"s{s} {100 * a:.2f}" for s, a in zip(seeds, accs)))

    if args.conds is None:
        problems = [c for c in EXPECTED if c not in report]
        short = [c for c in EXPECTED if c in report and report[c]["n_seeds"] != 5]
        if problems or short or report[args.ref]["n_seeds"] != 5:
            print("\nINCOMPLETE:"
                  + (f" missing {problems};" if problems else "")
                  + (f" fewer than five seeds {short};" if short else "")
                  + ("" if report[args.ref]["n_seeds"] == 5 else " reference lacks seeds;"))
        else:
            print("\ncomplete: three widths and the reference, five seeds each")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report, fh, indent=1)
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
