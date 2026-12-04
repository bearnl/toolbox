"""Paper 3 (clean): Cross-session person verification with a Siamese network on depth vs colour.

Core questions (matching Paper 2's methodology in the Siamese / unseen-person verification setting):
  1. Can depth be on par with (or outperform) colour for cross-session person verification
     (different day, room, clothing) on unseen people, using single images or short windows?
  2. Where is the discriminative information stored in a depth image for Siamese verification?

Clean factorial input conditions (all 256x256, read from Paper 2's prepped BIWI shards untouched):
  rgb_scale        Colour, height normalized to 70% (standard colour baseline)
  rgb_jitter       Colour, height normalized to 70% + strong colour-jitter & random erasing
  depth_scale_6m   Depth, height normalized to 70%, 6000 mm global range (old baseline)
  depth_sil_scale  Binary silhouette, height normalized to 70% (2D proportions only)
  depth_slab_scale Depth, height normalized to 70%, +/-400 mm 3D relief + 3D shading + mask
                   (isolates 3D interior geometry WITHOUT real-world metric scale)
  depth_metric_sil Metric-rectified binary silhouette on a fixed 2200x2200 mm head-anchored canvas
                   (isolates real-world physical stature & widths in mm WITHOUT 3D interior)
  depth_metric_3d  Metric-rectified 3D depth on a fixed 2200x2200 mm head-anchored canvas:
                   Ch0=metric mask, Ch1=body-relative +/-400 mm relief, Ch2=3D surface normal nz
                   (full metric scale + 3D body geometry, invariant to distance & bottom clipping)

Protocol (strictly identity-disjoint, strictly cross-session):
  - 4-fold identity-disjoint CV over the 28 two-session BIWI subjects (same hash split as paper3.py).
  - Fold k trains on the other 21 two-session subjects (Session A + Session B) + the 22 single-session
    subjects (43 training people total), and evaluates ONLY on the 7 held-out unseen people in fold k.
  - Also supports --split main22 (train on 22 single-session people, test on all 28 unseen people).
  - Reports cross-session (Training vs Testing/Walking, and Training vs Testing/Still) verification:
    AUROC [95% subject bootstrap CI], EER, accuracy at EER, TAR@1%FAR, TAR@10%FAR for:
      * Single-frame pairs (all eligible frames, and full-body frames)
      * Short 25-frame windows (mean-embedding cosine, and pose-matched top-k cosine)
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

# ----------------------------------------------------------------------------- constants

TEST_SALT = "paper3-test-2026-11-28"
SEQ_A, SEQ_STILL, SEQ_WALK = "Training", "Testing/Still", "Testing/Walking"

# Kinect v1 intrinsics at original 640x480 resolution (Munaro 2014 / hiride_metric.py)
ORIG_W, ORIG_H = 640.0, 480.0
FX_ORIG, FY_ORIG = 575.816, 575.816

# Canonical head-anchored metric canvas (2200 mm x 2200 mm -> ~8.59 mm/px at 256x256)
CANVAS_MM = 2200.0
TOP_MARGIN_MM = 100.0   # crown sits 100 mm below top edge -> up to 2100 mm tall fits cleanly
RELIEF_MM = 400.0       # +/-400 mm around median torso depth -> full 3D body thickness
NORMAL_STEP_PX = 2      # ~17 mm half-baseline (~34 mm span) on smoothed metric depth

# Training hyperparameters
P_PEOPLE, K_FRAMES = 8, 4
DIM = 256
EPOCHS_DEFAULT = 12
CKPTS_DEFAULT = (4, 8, 12)
LR_MAX = 1e-4
LR_MIN = 1e-5
WEIGHT_DECAY = 1e-2
TRIPLET_MARGIN = 0.3
SUPCON_TEMP = 0.10
COSFACE_S = 16.0
COSFACE_M = 0.20

# Evaluation hyperparameters
N_FRAME_PAIRS = 10000
WINDOW_SIZE = 25
TOPK_FRAC = 0.20
N_BOOT = 2000

CONDITIONS = (
    "rgb_scale",
    "rgb_jitter",
    "depth_scale_6m",
    "depth_sil_scale",
    "depth_slab_scale",
    "depth_metric_sil",
    "depth_metric_3d",
    "depth_anthro_siamese",
    "depth_metric_3d_fusion",
)

BACKBONES = ("convnext_tiny", "efficientnet_b0", "mobilenet_v2")

COND_MODALITY = {
    "rgb_scale": "rgb",
    "rgb_jitter": "rgb",
    "depth_scale_6m": "depth",
    "depth_sil_scale": "depth",
    "depth_slab_scale": "depth",
    "depth_metric_sil": "depth",
    "depth_metric_3d": "depth",
    "depth_anthro_siamese": "depth",
    "depth_metric_3d_fusion": "depth",
}

COND_CHANNELS = {
    "rgb_scale": 3,
    "rgb_jitter": 3,
    "depth_scale_6m": 1,
    "depth_sil_scale": 1,
    "depth_slab_scale": 3,
    "depth_metric_sil": 1,
    "depth_metric_3d": 3,
    "depth_anthro_siamese": 0,
    "depth_metric_3d_fusion": 3,
}

# ----------------------------------------------------------------------------- splits & data


def hash_order(ids, salt):
    key = lambda s: (hashlib.blake2b(f"{salt}|{s}".encode(), digest_size=8).digest(), s)
    return sorted(ids, key=key)


def load_prep(prep):
    from hiride_data import load_manifest, eligible_mask
    man = load_manifest(os.path.join(prep, "manifest.npz"))
    cues = np.load(os.path.join(prep, "cues.npz"), allow_pickle=False)
    feats = [str(f) for f in cues["feats"]]
    keep = eligible_mask(cues["cues"], feats, full_body=False)
    full_body = eligible_mask(cues["cues"], feats, full_body=True)
    return man, keep, full_body


def split_people(man):
    a = set(man["subject"][man["seq"] == SEQ_A].tolist())
    b = set(man["subject"][man["session"] == "B"].tolist())
    return sorted(a - b), sorted(a & b)


def test_folds(test28):
    order = hash_order(test28, TEST_SALT)
    return [order[k::4] for k in range(4)]


def rows_of(man, keep, subj, seq):
    r = np.where(keep & (man["subject"] == subj) & (man["seq"] == seq))[0]
    return r[np.argsort(man["frame"][r], kind="stable")]


def get_split_rows(man, keep, split, fold):
    """Returns (train_dict {subj: [rows_sessA] or [rows_sessA, rows_sessB]}, eval_rows)."""
    train22, test28 = split_people(man)
    if split == "main22":
        tr = {s: [rows_of(man, keep, s, SEQ_A)] for s in train22}
        erows = np.where(keep & np.isin(man["subject"], test28))[0]
        return tr, erows
    if split != "folds43":
        raise ValueError(f"unknown split: {split}")
    held = test_folds(test28)[fold]
    held_set = set(held)
    tr = {}
    for s in test28:
        if s in held_set:
            continue
        rA = rows_of(man, keep, s, SEQ_A)
        rB = np.concatenate([rows_of(man, keep, s, SEQ_STILL), rows_of(man, keep, s, SEQ_WALK)])
        tr[s] = [rA, rB]
    for s in train22:
        tr[s] = [rows_of(man, keep, s, SEQ_A)]
    erows = np.where(keep & np.isin(man["subject"], held))[0]
    return tr, erows


# ----------------------------------------------------------------------------- metric & 3D rendering


def _box_smooth_masked(val, valid, radius=2):
    """Normalized box filter inside valid mask using integral images (zero bg bleed)."""
    H, W = val.shape
    v = np.where(valid, val, 0.0).astype(np.float64)
    w = valid.astype(np.float64)
    k = radius
    vp = np.pad(v, ((k + 1, k), (k + 1, k)), mode="constant")
    wp = np.pad(w, ((k + 1, k), (k + 1, k)), mode="constant")
    vs = vp.cumsum(0).cumsum(1)
    ws = wp.cumsum(0).cumsum(1)
    y0, y1 = 0, 2 * k + 1
    sv = vs[y1:y1 + H, y1:y1 + W] - vs[y0:y0 + H, y1:y1 + W] - vs[y1:y1 + H, y0:y0 + W] + vs[y0:y0 + H, y0:y0 + W]
    sw = ws[y1:y1 + H, y1:y1 + W] - ws[y0:y0 + H, y1:y1 + W] - ws[y1:y1 + H, y0:y0 + W] + ws[y0:y0 + H, y0:y0 + W]
    out = np.where(valid & (sw > 1e-6), sv / np.maximum(sw, 1e-6), 0.0)
    return out.astype(np.float32)


def _depth_3ch_from_canvas(z_mm, mask_b, valid_b, z_med, px_mm):
    """Build 3-channel 3D depth tensor in [-1, 1]:
      Ch 0: clean binary silhouette mask (+1 fg, -1 bg)
      Ch 1: body-relative +/-RELIEF_MM 3D depth relief (closer = positive, -1 bg/dropout)
      Ch 2: frontal-lit 3D surface normal nz on smoothed depth (-1 bg/dropout)
    """
    H, W = z_mm.shape
    ch0 = np.where(mask_b, 1.0, -1.0).astype(np.float32)
    z_rel = np.where(valid_b, z_med - z_mm, 0.0).astype(np.float32)  # positive = closer to camera
    z_sm = _box_smooth_masked(z_rel, valid_b, radius=2)
    ch1 = np.where(valid_b, np.clip(z_sm / RELIEF_MM, -1.0, 1.0), -1.0).astype(np.float32)

    d = NORMAL_STEP_PX
    gx = np.zeros((H, W), dtype=np.float32)
    gy = np.zeros((H, W), dtype=np.float32)
    vx = valid_b[:, 2 * d:] & valid_b[:, :-2 * d]
    vy = valid_b[2 * d:, :] & valid_b[:-2 * d, :]
    span_mm = 2.0 * d * px_mm
    gx[:, d:-d] = np.where(vx, (z_sm[:, 2 * d:] - z_sm[:, :-2 * d]) / span_mm, 0.0)
    gy[d:-d, :] = np.where(vy, (z_sm[2 * d:, :] - z_sm[:-2 * d, :]) / span_mm, 0.0)
    nz = 1.0 / np.sqrt(1.0 + gx * gx + gy * gy)
    ch2 = np.where(valid_b, 2.0 * nz - 1.0, -1.0).astype(np.float32)
    return np.stack([ch0, ch1, ch2], axis=-1)


def render_metric_canvas(depth_u16, mask_u8, return_3d=True):
    """Project (depth_u16, mask_u8) onto a fixed CANVAS_MM x CANVAS_MM head-anchored canvas.

    Uses Kinect v1 intrinsics (accounting for the 640x480 -> SxS shard aspect ratio) so:
      - Real-world stature and body widths in mm are preserved invariant to standing distance.
      - Aspect ratio distortion from 640x480 -> 256x256 is removed.
      - Head-anchoring keeps head/shoulders/torso at identical canvas rows even when legs are cut off.
    """
    S = depth_u16.shape[0]
    m = mask_u8 > 0
    valid = m & (depth_u16 > 0)
    out_ch = 3 if return_3d else 1
    if valid.sum() < 50:
        return np.full((S, S, out_ch), -1.0, dtype=np.float32)

    z_med = float(np.median(depth_u16[valid]))
    if z_med < 400.0 or z_med > 7000.0:
        return np.full((S, S, out_ch), -1.0, dtype=np.float32)

    mm_per_sx = (ORIG_W / S) * (z_med / FX_ORIG)
    mm_per_sy = (ORIG_H / S) * (z_med / FY_ORIG)
    px_mm = CANVAS_MM / float(S)

    ys, xs = np.nonzero(m)
    cx_src = float(np.median(xs))
    top_clip = bool(m[0, :].any())
    bot_clip = bool(m[-1, :].any())

    # Anchor vertically: crown at TOP_MARGIN_MM unless crown itself is clipped
    if not top_clip:
        y_anchor_src = float(np.percentile(ys, 0.5))
        y_anchor_dst = TOP_MARGIN_MM / px_mm
    elif not bot_clip:
        y_anchor_src = float(np.percentile(ys, 99.5))
        y_anchor_dst = (CANVAS_MM - TOP_MARGIN_MM) / px_mm
    else:
        y_anchor_src = float(np.median(ys))
        y_anchor_dst = S / 2.0

    dst_c = np.arange(S, dtype=np.float32)
    dst_r = np.arange(S, dtype=np.float32)
    src_x = cx_src + ((dst_c - S / 2.0) * px_mm) / mm_per_sx
    src_y = y_anchor_src + ((dst_r - y_anchor_dst) * px_mm) / mm_per_sy

    # Nearest-neighbor mask lookup (fast, crisp outline)
    ix_n = np.rint(src_x).astype(np.int32)
    iy_n = np.rint(src_y).astype(np.int32)
    in_x = (ix_n >= 0) & (ix_n < S)
    in_y = (iy_n >= 0) & (iy_n < S)
    ix_c = np.clip(ix_n, 0, S - 1)
    iy_c = np.clip(iy_n, 0, S - 1)
    in_bounds = in_y[:, None] & in_x[None, :]
    mask_c = m[iy_c[:, None], ix_c[None, :]] & in_bounds

    if not return_3d:
        return np.where(mask_c, 1.0, -1.0).astype(np.float32)[..., None]

    # Valid-pixel-aware bilinear interpolation of depth_u16 (zero bg bleed!)
    x0 = np.floor(src_x).astype(np.int32)
    y0 = np.floor(src_y).astype(np.int32)
    wx = (src_x - x0).astype(np.float32)
    wy = (src_y - y0).astype(np.float32)
    x1 = x0 + 1
    y1 = y0 + 1

    z_f = depth_u16.astype(np.float32)
    v_f = valid.astype(np.float32)

    num = np.zeros((S, S), dtype=np.float32)
    den = np.zeros((S, S), dtype=np.float32)
    for yy, wy_i in ((y0, 1.0 - wy), (y1, wy)):
        ok_y = (yy >= 0) & (yy < S)
        yy_c = np.clip(yy, 0, S - 1)
        for xx, wx_i in ((x0, 1.0 - wx), (x1, wx)):
            ok_x = (xx >= 0) & (xx < S)
            xx_c = np.clip(xx, 0, S - 1)
            w_ij = (wy_i[:, None] * wx_i[None, :]) * (ok_y[:, None] & ok_x[None, :])
            vv = v_f[yy_c[:, None], xx_c[None, :]] * w_ij
            num += z_f[yy_c[:, None], xx_c[None, :]] * vv
            den += vv

    valid_c = mask_c & (den > 1e-4)
    z_c = np.where(valid_c, num / np.maximum(den, 1e-4), 0.0)
    return _depth_3ch_from_canvas(z_c, mask_c, valid_c, z_med, px_mm)


def render_slab_scale(depth_u16, mask_u8):
    """Scale-removed (70% bbox height, NO metric scale) WITH high-contrast +/-400 mm 3D relief & shading."""
    S = depth_u16.shape[0]
    m = mask_u8 > 0
    valid = m & (depth_u16 > 0)
    if valid.sum() < 50:
        return np.full((S, S, 3), -1.0, dtype=np.float32)

    z_med = float(np.median(depth_u16[valid]))
    ys, xs = np.nonzero(m)
    r0, r1 = int(ys.min()), int(ys.max()) + 1
    c0, c1 = int(xs.min()), int(xs.max()) + 1
    h, w = r1 - r0, c1 - c0
    target_h = 0.70 * S
    scale = target_h / max(h, 1)
    if w * scale > S:
        scale = S / max(w, 1)

    cy_src = (r0 + r1 - 1) / 2.0
    cx_src = (c0 + c1 - 1) / 2.0
    dst = np.arange(S, dtype=np.float32) - (S - 1) / 2.0
    src_y = cy_src + dst / scale
    src_x = cx_src + dst / scale

    ix_n = np.rint(src_x).astype(np.int32)
    iy_n = np.rint(src_y).astype(np.int32)
    in_x = (ix_n >= 0) & (ix_n < S)
    in_y = (iy_n >= 0) & (iy_n < S)
    ix_c = np.clip(ix_n, 0, S - 1)
    iy_c = np.clip(iy_n, 0, S - 1)
    mask_c = m[iy_c[:, None], ix_c[None, :]] & (in_y[:, None] & in_x[None, :])

    x0 = np.floor(src_x).astype(np.int32)
    y0 = np.floor(src_y).astype(np.int32)
    wx = (src_x - x0).astype(np.float32)
    wy = (src_y - y0).astype(np.float32)
    z_f = depth_u16.astype(np.float32)
    v_f = valid.astype(np.float32)
    num = np.zeros((S, S), dtype=np.float32)
    den = np.zeros((S, S), dtype=np.float32)
    for yy, wy_i in ((y0, 1.0 - wy), (y0 + 1, wy)):
        ok_y = (yy >= 0) & (yy < S)
        yy_c = np.clip(yy, 0, S - 1)
        for xx, wx_i in ((x0, 1.0 - wx), (x0 + 1, wx)):
            ok_x = (xx >= 0) & (xx < S)
            xx_c = np.clip(xx, 0, S - 1)
            w_ij = (wy_i[:, None] * wx_i[None, :]) * (ok_y[:, None] & ok_x[None, :])
            vv = v_f[yy_c[:, None], xx_c[None, :]] * w_ij
            num += z_f[yy_c[:, None], xx_c[None, :]] * vv
            den += vv

    valid_c = mask_c & (den > 1e-4)
    z_c = np.where(valid_c, num / np.maximum(den, 1e-4), 0.0)
    # Approximate px_mm for normal slope computation (assume ~1700 mm person -> 0.7*S px)
    px_mm = 1700.0 / (0.70 * S)
    return _depth_3ch_from_canvas(z_c, mask_c, valid_c, z_med, px_mm)


def load_condition_arrays(shards, man, rows, condition, dtype=np.float16):
    """Load preprocessed (N, 256, 256, C) array in [-1, 1] for the given condition."""
    from hiride_train import load_split_arrays
    if condition in ("rgb_scale", "rgb_jitter"):
        X = np.empty((len(rows), 256, 256, 3), dtype=dtype)
        for i in range(0, len(rows), 1024):
            X[i:i + 1024] = load_split_arrays(shards, rows[i:i + 1024], "rgb", "scale_removed", 16, None, man)
        return X
    if condition == "depth_scale_6m":
        X = np.empty((len(rows), 256, 256, 1), dtype=dtype)
        for i in range(0, len(rows), 1024):
            X[i:i + 1024] = load_split_arrays(shards, rows[i:i + 1024], "depth", "scale_removed", 16, None, man)
        return X
    if condition == "depth_sil_scale":
        X = np.empty((len(rows), 256, 256, 1), dtype=dtype)
        for i in range(0, len(rows), 1024):
            X[i:i + 1024] = load_split_arrays(shards, rows[i:i + 1024], "depth", "sil_scaled", 16, None, man)
        return X

    imgs, masks, where = shards
    ch = COND_CHANNELS[condition]
    S = next(iter(imgs.values())).shape[1]
    X = np.empty((len(rows), S, S, ch), dtype=dtype)
    # Group by shard and read in ascending shard order in large sequential chunks (critical for Lustre!)
    by_tag = {}
    for out_i, r in enumerate(rows):
        tag, pos = where[int(r)]
        by_tag.setdefault(tag, []).append((pos, out_i))
    for tag, pairs in by_tag.items():
        pairs.sort(key=lambda t: t[0])
        pos_arr = np.array([p for p, _ in pairs], dtype=np.int64)
        out_arr = np.array([o for _, o in pairs], dtype=np.int64)
        d_shard, m_shard = imgs[tag], masks[tag]
        # Read contiguous ranges in chunks of up to 512 frames to maximize Lustre throughput
        chunk = 512
        for start in range(0, len(pos_arr), chunk):
            p_sub = pos_arr[start:start + chunk]
            o_sub = out_arr[start:start + chunk]
            lo, hi = int(p_sub[0]), int(p_sub[-1]) + 1
            if hi - lo <= chunk * 4:
                d_buf = np.asarray(d_shard[lo:hi])
                m_buf = np.asarray(m_shard[lo:hi])
                d_sub = d_buf[p_sub - lo]
                m_sub = m_buf[p_sub - lo]
            else:
                d_sub = np.asarray(d_shard[p_sub])
                m_sub = np.asarray(m_shard[p_sub])
            for k in range(len(p_sub)):
                if condition in ("depth_metric_3d", "depth_metric_3d_fusion"):
                    X[o_sub[k]] = render_metric_canvas(d_sub[k], m_sub[k], return_3d=True)
                elif condition == "depth_metric_sil":
                    X[o_sub[k]] = render_metric_canvas(d_sub[k], m_sub[k], return_3d=False)
                elif condition == "depth_slab_scale":
                    X[o_sub[k]] = render_slab_scale(d_sub[k], m_sub[k])
                else:
                    raise ValueError(condition)
    return X


def load_anthro_features(prep, man, train_rows, eval_rows):
    """Load 47 camera-invariant millimetre/ratio features + 2 validity flags (49-D),
    standardized strictly on valid training-fold frames (zero test leakage).

    Returns (At, Ae, n_base):
      At: (len(train_rows), 49) float32
      Ae: (len(eval_rows), 49) float32
      n_base: number of leading full-body columns (12) masked on bottom-clipped frames
    """
    from hiride_metric import BASE_METRIC, SHAPE_PREFIXES, BAND_HALF_MM
    cues = np.load(os.path.join(prep, "cues.npz"), allow_pickle=False)
    cfeats = [str(f) for f in cues["feats"]]
    top_clip_all = cues["cues"][:, cfeats.index("top_touch")] > 0
    bot_clip_all = cues["cues"][:, cfeats.index("bot_touch")] > 0

    mf = np.load(os.path.join(prep, "metric_features.npz"), allow_pickle=False)
    names = [str(n) for n in mf["names"]]
    full = np.full((len(man["frame"]), len(names)), np.nan, dtype=np.float64)
    full[mf["manifest_row"]] = mf["feats"]

    base_idx = [names.index(n) for n in BASE_METRIC]
    shape_idx = [i for i, n in enumerate(names) if n.startswith(SHAPE_PREFIXES)]
    stature = full[:, names.index("stature_mm")]
    cols = base_idx + shape_idx
    n_base = len(base_idx)

    X_raw = full[:, cols].copy()
    valid = np.isfinite(X_raw) & (X_raw != 0.0)
    is_fb = (~top_clip_all) & (~bot_clip_all) & np.isfinite(stature)
    has_cr = (~top_clip_all) & np.isfinite(stature)

    # Full-body columns are valid ONLY when neither top nor bottom edge clips the body
    valid[:, :n_base] &= is_fb[:, None]
    # Crown-anchored columns are valid ONLY when crown is visible and band lies above lowest visible point
    for j, col_i in enumerate(shape_idx):
        cname = names[col_i]
        reach = max(int(t) for t in cname.split("_")[1:]) + BAND_HALF_MM
        with np.errstate(invalid="ignore"):
            valid[:, n_base + j] &= has_cr & (reach <= stature)

    # Compute mean/std STRICTLY on training rows' valid entries
    tr_raw = X_raw[train_rows]
    tr_val = valid[train_rows]
    mu = np.zeros(len(cols), dtype=np.float64)
    sd = np.ones(len(cols), dtype=np.float64)
    for j in range(len(cols)):
        v = tr_raw[tr_val[:, j], j]
        if len(v) > 5:
            mu[j] = float(np.mean(v))
            s_ = float(np.std(v))
            sd[j] = s_ if s_ > 1e-6 else 1.0

    def encode(rows):
        R = X_raw[rows]
        V = valid[rows]
        Z = np.where(V, np.clip((R - mu[None, :]) / sd[None, :], -5.0, 5.0), 0.0)
        flags = np.stack([is_fb[rows].astype(np.float64), has_cr[rows].astype(np.float64)], axis=1)
        return np.concatenate([Z, flags], axis=1).astype(np.float32)

    return encode(train_rows), encode(eval_rows), n_base


def augment_anthro(rng, a_batch, n_base, cut_flags=None):
    """Cross-session augmentation for anthropometric features (synced with image clipping)."""
    out = a_batch.copy()
    n, D = out.shape
    feat_d = D - 2
    for i in range(n):
        if cut_flags is not None and cut_flags[i]:
            # Image was randomly bottom-clipped -> mask full-body stature/widths in sync!
            out[i, :n_base] = 0.0
            out[i, -2] = 0.0
        elif cut_flags is None and rng.random() < 0.30:
            # Pure MLP mode: simulate bottom-clipped frames during training
            out[i, :n_base] = 0.0
            out[i, -2] = 0.0
        # Mild sensor jitter on active features
        nz = out[i, :feat_d] != 0.0
        if nz.any():
            out[i, :feat_d][nz] += rng.normal(0.0, 0.08, size=int(nz.sum())).astype(np.float32)
            # Random 10% feature dropout so MLP uses redundant body dimensions
            drop = rng.random(int(nz.sum())) < 0.10
            if drop.any():
                vals = out[i, :feat_d][nz]
                vals[drop] = 0.0
                out[i, :feat_d][nz] = vals
    return out


# ----------------------------------------------------------------------------- augmentations


def _morph_1px(mask_bool, dilate=True):
    """Fast 3x3 cross dilation or erosion in pure NumPy (simulates clothing bulk change)."""
    m = mask_bool
    p = np.pad(m, 1, mode="constant", constant_values=(False if dilate else True))
    c, u, d, l, r = p[1:-1, 1:-1], p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]
    return (c | u | d | l | r) if dilate else (c & u & d & l & r)


def augment_batch(rng, x, condition, return_cuts=False):
    """Physically grounded cross-session augmentations per condition."""
    n, H, W, C = x.shape
    is_rgb = condition.startswith("rgb_")
    is_metric = condition.startswith("depth_metric_")
    sx, sy = 8, (4 if is_metric else 8)
    pad = np.pad(x, ((0, 0), (sy, sy), (sx, sx), (0, 0)), constant_values=-1.0)
    out = np.empty_like(x)
    cuts = np.zeros(n, dtype=bool)

    for i in range(n):
        dy = int(rng.integers(0, 2 * sy + 1))
        dx = int(rng.integers(0, 2 * sx + 1))
        im = pad[i, dy:dy + H, dx:dx + W].copy()
        if rng.random() < 0.5:
            im = im[:, ::-1]

        if is_rgb:
            if condition == "rgb_jitter":
                # Strong colour/clothing-invariance augmentation for fair RGB comparison
                fg = (im > -0.99).any(axis=-1, keepdims=True)
                # Brightness & contrast
                alpha = float(rng.uniform(0.75, 1.25))
                beta = float(rng.uniform(-0.20, 0.20))
                im = np.where(fg, np.clip(im * alpha + beta, -1.0, 1.0), -1.0)
                # Random channel permutation (destroys clothing hue memorization)
                if rng.random() < 0.5:
                    perm = rng.permutation(3)
                    im = im[..., perm]
                # Random grayscale
                if rng.random() < 0.25:
                    g = im.mean(axis=-1, keepdims=True)
                    im = np.repeat(g, 3, axis=-1)
                # Random erasing on body
                if rng.random() < 0.5:
                    eh = int(rng.integers(20, H // 3))
                    ew = int(rng.integers(20, W // 3))
                    ey = int(rng.integers(0, H - eh))
                    ex_ = int(rng.integers(0, W - ew))
                    im[ey:ey + eh, ex_:ex_ + ew] = rng.uniform(-1.0, 1.0, size=(1, 1, 3)).astype(np.float32)
        else:
            # Depth-specific cross-session augmentations
            # 1. Random bottom-edge truncation (matches Walking leg clipping!)
            if rng.random() < 0.35:
                fg_rows = np.where((im[..., 0] > -0.95).any(axis=1))[0]
                if len(fg_rows) > 30:
                    r_top, r_bot = int(fg_rows[0]), int(fg_rows[-1])
                    keep_frac = float(rng.uniform(0.55, 0.92))
                    cut_r = r_top + int(keep_frac * (r_bot - r_top + 1))
                    im[cut_r:, :, :] = -1.0
                    cuts[i] = True

            # 2. Mild morphological outline jitter (simulates thicker/thinner clothing)
            if rng.random() < 0.30:
                fg = im[..., 0] > -0.95
                if fg.any():
                    dilate = bool(rng.random() < 0.5)
                    fg_new = _morph_1px(fg, dilate=dilate)
                    if not dilate:
                        im[~fg_new] = -1.0
                    else:
                        added = fg_new & ~fg
                        im[..., 0][added] = 1.0 if (C == 3 or "sil" in condition) else 0.0

            # 3. Sensor depth noise + small dropout holes (on relief/depth channels)
            if C == 3:
                if rng.random() < 0.40:
                    fg1 = im[..., 1] > -0.98
                    noise = rng.normal(0.0, 0.04, size=(H, W)).astype(np.float32)
                    im[..., 1] = np.where(fg1, np.clip(im[..., 1] + noise, -1.0, 1.0), -1.0)
                if rng.random() < 0.35:
                    eh = int(rng.integers(8, 28))
                    ew = int(rng.integers(8, 28))
                    ey = int(rng.integers(0, H - eh))
                    ex_ = int(rng.integers(0, W - ew))
                    im[ey:ey + eh, ex_:ex_ + ew, 1:] = -1.0
            elif condition == "depth_scale_6m":
                if rng.random() < 0.35:
                    fg0 = im[..., 0] > -0.98
                    noise = rng.normal(0.0, 0.005, size=(H, W)).astype(np.float32)
                    im[..., 0] = np.where(fg0, np.clip(im[..., 0] + noise, -1.0, 1.0), -1.0)

        out[i] = im
    return (out, cuts) if return_cuts else out


# ----------------------------------------------------------------------------- Siamese model & loss


def build_siamese(ch, size, n_classes, apply_imagenet_rgb_norm=False, anthro_dim=0, backbone="convnext_tiny"):
    """Siamese branch: pretrained CNN stripe encoder (ConvNeXt-Tiny, EfficientNetB0, or MobileNetV2),
    pure anthropometric MLP (ch=0), or dual-branch end-to-end fusion (ch>0 and anthro_dim>0),
    followed by BNNeck + CosineHead.

    Returns model(inputs) -> [pre_bn_f (B, 256), post_bn_f (B, 256), cos_logits (B, n_classes)].
    """
    import tensorflow as tf
    from hiride_train import build_convnext
    L = tf.keras.layers

    # Normalized Cosine Classifier weight matrix (CosFace head)
    class CosineHead(L.Layer):
        def __init__(self, num_classes, **kw):
            super().__init__(dtype="float32", **kw)
            self.num_classes = num_classes

        def build(self, input_shape):
            self.w = self.add_weight(
                name="proto_w",
                shape=(int(input_shape[-1]), self.num_classes),
                initializer="glorot_uniform",
                trainable=True,
                dtype="float32",
            )

        def call(self, inputs):
            fn = tf.math.l2_normalize(tf.cast(inputs, tf.float32), axis=1)
            wn = tf.math.l2_normalize(self.w, axis=0)
            return tf.matmul(fn, wn)

    def build_anthro_branch(dim):
        ainp = L.Input(shape=(dim,), dtype="float32", name="anthro_in")
        a = L.Dense(128, use_bias=False, dtype="float32")(ainp)
        a = L.BatchNormalization(dtype="float32")(a)
        a = L.Activation("swish", dtype="float32")(a)
        a = L.Dropout(0.25)(a)
        a = L.Dense(128, use_bias=False, dtype="float32")(a)
        a = L.BatchNormalization(dtype="float32")(a)
        a = L.Activation("swish", dtype="float32")(a)
        return ainp, a

    if ch == 0:
        # Pure anthropometric Siamese MLP
        ainp, a = build_anthro_branch(anthro_dim)
        x = L.Dropout(0.25)(a)
        f = L.Dense(DIM, use_bias=False, dtype="float32", name="emb")(x)
        bn = L.BatchNormalization(center=False, dtype="float32", name="bnneck")(f)
        cos_sim = CosineHead(max(n_classes, 1), name="cos_cls")(bn)
        return tf.keras.Model(ainp, [f, bn, cos_sim])

    inp = L.Input(shape=(size, size, ch), name="img_in")
    x = inp
    if backbone == "convnext_tiny":
        # Build backbone with paper 2's exact cached ConvNeXt-Tiny weights & stripe pooling
        base = build_convnext((size, size, ch), 2, pretrained=True, head="stripe")
        convnext_sub = [l for l in base.layers if isinstance(l, tf.keras.Model)][0]
        if ch == 3 and apply_imagenet_rgb_norm:
            m = np.array([0.485, 0.456, 0.406])
            s = np.array([0.229, 0.224, 0.225])
            x = L.Normalization(mean=(2 * m - 1), variance=(2 * s) ** 2, name="rgb_imagenet_norm")(x)
        feat_map = convnext_sub(x)
    elif backbone in ("efficientnet_b0", "mobilenet_v2"):
        if ch == 1:
            x = L.Concatenate(name="gray_to_3ch")([x, x, x])
        if backbone == "efficientnet_b0":
            # EfficientNetB0 expects [0, 255] and handles normalization internally
            x = L.Rescaling(127.5, offset=127.5, name="to_255")(x)
            bb = tf.keras.applications.EfficientNetB0(
                include_top=False, weights="imagenet", input_shape=(size, size, 3)
            )
        else:
            # MobileNetV2 natively expects [-1, 1]
            bb = tf.keras.applications.MobileNetV2(
                include_top=False, weights="imagenet", input_shape=(size, size, 3)
            )
        feat_map = bb(x)
        feat_map = L.Conv2D(128, 1, use_bias=False, name="stripe_bottleneck")(feat_map)
        feat_map = L.BatchNormalization(name="stripe_bn")(feat_map)
        feat_map = L.Activation("swish", name="stripe_act")(feat_map)
    else:
        raise ValueError(f"unknown backbone: {backbone}")

    row_mean = L.Lambda(lambda t: tf.reduce_mean(t, axis=2), name="stripe_mean")(feat_map)
    row_max = L.Lambda(lambda t: tf.reduce_max(t, axis=2), name="stripe_max")(feat_map)
    pooled = L.Concatenate()([L.Flatten()(row_mean), L.Flatten()(row_max)])

    if anthro_dim > 0:
        # Balanced dual-branch end-to-end fusion: 256-D visual + 128-D metric -> 256-D Siamese embedding
        v = L.Dropout(0.4)(pooled)
        v = L.Dense(256, use_bias=False, dtype="float32", name="vis_proj")(v)
        v = L.BatchNormalization(dtype="float32")(v)
        v = L.Activation("swish", dtype="float32")(v)
        ainp, a = build_anthro_branch(anthro_dim)
        joint = L.Concatenate(dtype="float32")([v, a])
        joint = L.Dropout(0.3)(joint)
        f = L.Dense(DIM, use_bias=False, dtype="float32", name="emb")(joint)
        bn = L.BatchNormalization(center=False, dtype="float32", name="bnneck")(f)
        cos_sim = CosineHead(max(n_classes, 1), name="cos_cls")(bn)
        return tf.keras.Model([inp, ainp], [f, bn, cos_sim])

    x = L.Dropout(0.4)(pooled)
    f = L.Dense(DIM, use_bias=False, dtype="float32", name="emb")(x)
    bn = L.BatchNormalization(center=False, dtype="float32", name="bnneck")(f)
    cos_sim = CosineHead(max(n_classes, 1), name="cos_cls")(bn)
    return tf.keras.Model(inp, [f, bn, cos_sim])


def siamese_losses(f, bn, cos_sim, y, sess, n_cls):
    """Combined Siamese metric-learning objective:
      1. Cross-session-weighted Supervised Contrastive Loss (SupCon) on L2-normed bn embeddings
      2. Batch-Hard Cosine Triplet Loss on L2-normed pre-BN f embeddings
      3. CosFace additive-margin cosine classification loss (label smoothing 0.1)
    """
    import tensorflow as tf

    # 1. SupCon on post-BN embeddings (explicitly upweights cross-session positive pairs 2x!)
    z = tf.math.l2_normalize(tf.cast(bn, tf.float32), axis=1)
    sim = tf.matmul(z, z, transpose_b=True) / SUPCON_TEMP
    eye = tf.eye(tf.shape(y)[0], dtype=tf.float32)
    # Subtract max over off-diagonal entries for numerical stability, zero diagonal before exp
    max_off = tf.reduce_max(sim - 1e9 * eye, axis=1, keepdims=True)
    logits = tf.where(eye > 0.5, tf.zeros_like(sim), sim - max_off)
    exp_logits = tf.exp(logits) * (1.0 - eye)
    log_prob = logits - tf.math.log(tf.reduce_sum(exp_logits, axis=1, keepdims=True) + 1e-12)

    same_id = tf.cast(tf.equal(y[:, None], y[None, :]), tf.float32) * (1.0 - eye)
    diff_sess = tf.cast(tf.not_equal(sess[:, None], sess[None, :]), tf.float32)
    pos_w = same_id * (1.0 + diff_sess)   # 2.0 for cross-session positive pairs, 1.0 for same-session
    w_sum = tf.maximum(tf.reduce_sum(pos_w, axis=1), 1e-6)
    has_pos = tf.cast(tf.reduce_sum(same_id, axis=1) > 0, tf.float32)
    loss_supcon = tf.reduce_sum(-tf.reduce_sum(pos_w * log_prob, axis=1) / w_sum * has_pos) / tf.maximum(tf.reduce_sum(has_pos), 1.0)

    # 2. Batch-hard cosine triplet loss on pre-BN features
    fn = tf.math.l2_normalize(tf.cast(f, tf.float32), axis=1)
    d = 1.0 - tf.matmul(fn, fn, transpose_b=True)
    same_b = tf.equal(y[:, None], y[None, :])
    hard_pos = tf.reduce_max(tf.where(same_b, d, -1e9), axis=1)
    hard_neg = tf.reduce_min(tf.where(same_b, 1e9, d), axis=1)
    loss_tri = tf.reduce_mean(tf.nn.relu(hard_pos - hard_neg + TRIPLET_MARGIN))

    # 3. CosFace loss
    oh = tf.one_hot(y, n_cls, dtype=tf.float32)
    cos_m = COSFACE_S * (cos_sim - COSFACE_M * oh)
    ce = tf.keras.losses.CategoricalCrossentropy(from_logits=True, label_smoothing=0.1)
    loss_cos = ce(oh, cos_m)

    total = loss_supcon + 0.5 * loss_tri + 0.5 * loss_cos
    return total, loss_supcon, loss_tri, loss_cos


def embed_all(model, X, A=None, bs=64):
    n = len(A) if X is None else len(X)
    outs = []
    for j in range(0, n, bs):
        if X is None:
            inp = A[j:j + bs].astype(np.float32)
        elif A is None:
            inp = X[j:j + bs].astype(np.float32)
        else:
            inp = [X[j:j + bs].astype(np.float32), A[j:j + bs].astype(np.float32)]
        outs.append(np.asarray(model(inp, training=False)[1], dtype=np.float32))
    F = np.concatenate(outs).reshape(n, -1)
    return F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)


# ----------------------------------------------------------------------------- training


def run_tag(a):
    bb = getattr(a, "backbone", "convnext_tiny")
    bb_sfx = "" if (bb == "convnext_tiny" or COND_CHANNELS[a.condition] == 0) else f"__{bb}"
    return f"{a.split}_f{a.fold}_{a.condition}{bb_sfx}_s{a.seed}"


def cmd_train(a):
    tag = run_tag(a)
    os.makedirs(a.out, exist_ok=True)
    ckpts = [e for e in a.ckpts if e <= a.epochs]
    last = os.path.join(a.out, f"emb_{tag}_e{ckpts[-1]}.npz")
    if os.path.exists(last):
        print(f"[skip] {last} exists")
        return

    import tensorflow as tf
    from hiride_train import open_shards

    tf.keras.utils.set_random_seed(a.seed)
    if a.mixed:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")

    t0 = time.time()
    man, keep, full_body = load_prep(a.prep)
    mod = COND_MODALITY[a.condition]
    ch = COND_CHANNELS[a.condition]
    use_anthro = a.condition in ("depth_anthro_siamese", "depth_metric_3d_fusion")
    tr_dict, erows = get_split_rows(man, keep, a.split, a.fold)

    who = sorted(tr_dict.keys())
    labels = {s: i for i, s in enumerate(who)}
    trows = np.concatenate([r for s in who for r in tr_dict[s]])

    Xt = Xe = None
    if ch > 0:
        shards = open_shards(a.prep, mod)
        print(f"[load] {tag}: loading {len(erows)} eval frames...", flush=True)
        Xe = load_condition_arrays(shards, man, erows, a.condition, dtype=np.float16)
        print(f"[load] {tag}: loading {len(trows)} train frames ({len(who)} people)...", flush=True)
        Xt = load_condition_arrays(shards, man, trows, a.condition, dtype=np.float16)
    At = Ae = None
    n_base = 0
    if use_anthro:
        At, Ae, n_base = load_anthro_features(a.prep, man, trows, erows)
        print(f"[load] {tag}: anthro features {At.shape} / {Ae.shape} (n_base={n_base})", flush=True)
    print(f"[load] done in {time.time() - t0:.1f} s", flush=True)

    # Map each person -> list of session index arrays into Xt/At
    pos = {}
    at = 0
    for s in who:
        pos[s] = []
        for r in tr_dict[s]:
            pos[s].append(np.arange(at, at + len(r)))
            at += len(r)

    size = 256 if Xt is None else Xt.shape[1]
    anthro_dim = 0 if At is None else At.shape[1]
    bb = getattr(a, "backbone", "convnext_tiny")
    model = build_siamese(ch, size, len(who), apply_imagenet_rgb_norm=(mod == "rgb"),
                          anthro_dim=anthro_dim, backbone=bb)
    print(f"[model] {tag} backbone={bb} params={model.count_params():,}", flush=True)

    n_train = len(trows)
    steps = max(n_train // (P_PEOPLE * K_FRAMES), 100)
    total_steps = steps * a.epochs
    warmup_steps = steps
    if ch == 0:
        lr_peak, lr_end = 1e-3, 1e-4
    elif bb == "convnext_tiny":
        lr_peak, lr_end = LR_MAX, LR_MIN
    else:
        lr_peak, lr_end = 3e-4, LR_MIN

    def lr_for_step(st):
        if st < warmup_steps:
            return lr_peak * float(st + 1) / float(warmup_steps)
        prog = float(st - warmup_steps) / max(float(total_steps - warmup_steps), 1.0)
        return lr_end + 0.5 * (lr_peak - lr_end) * (1.0 + np.cos(np.pi * prog))

    lr_var = tf.Variable(lr_peak, dtype=tf.float32)
    opt = tf.keras.optimizers.AdamW(learning_rate=lr_var, weight_decay=WEIGHT_DECAY)
    if a.mixed and ch > 0:
        opt = tf.keras.mixed_precision.LossScaleOptimizer(opt)
    use_scaled = bool(a.mixed and ch > 0)

    rng = np.random.default_rng(a.seed * 100 + a.fold)
    n_cls = len(who)

    def sample_batch():
        idx, lab, sess = [], [], []
        # Oversample 2-session people slightly (at least half of every batch has cross-session pairs)
        two_sess = [s for s in who if len(pos[s]) == 2]
        one_sess = [s for s in who if len(pos[s]) == 1]
        if two_sess and one_sess:
            n2 = min(len(two_sess), P_PEOPLE // 2 + 1)
            n1 = P_PEOPLE - n2
            chosen = list(rng.choice(two_sess, n2, replace=False)) + list(rng.choice(one_sess, n1, replace=len(one_sess) < n1))
        else:
            chosen = list(rng.choice(who, P_PEOPLE, replace=len(who) < P_PEOPLE))
        for s in chosen:
            if len(pos[s]) == 2:
                # 2 frames from Session A, 2 frames from Session B
                a_idx = [int(rng.choice(seg)) for seg in np.array_split(pos[s][0], 2)]
                b_idx = [int(rng.choice(seg)) for seg in np.array_split(pos[s][1], 2)]
                idx += a_idx + b_idx
                lab += [labels[s]] * 4
                sess += [0, 0, 1, 1]
            else:
                a_idx = [int(rng.choice(seg)) for seg in np.array_split(pos[s][0], K_FRAMES)]
                idx += a_idx
                lab += [labels[s]] * K_FRAMES
                sess += [0] * K_FRAMES
        yb = np.array(lab, dtype=np.int32)
        sb = np.array(sess, dtype=np.int32)
        if ch == 0:
            ab = augment_anthro(rng, At[idx], n_base, cut_flags=None)
            return ab, yb, sb
        if use_anthro:
            xb, cuts = augment_batch(rng, Xt[idx].astype(np.float32), a.condition, return_cuts=True)
            ab = augment_anthro(rng, At[idx], n_base, cut_flags=cuts)
            return [xb, ab], yb, sb
        xb = augment_batch(rng, Xt[idx].astype(np.float32), a.condition)
        return xb, yb, sb

    @tf.function
    def train_step(x, y, sess):
        with tf.GradientTape() as tape:
            f, bn, cos_sim = model(x, training=True)
            loss, l_sup, l_tri, l_cos = siamese_losses(f, bn, cos_sim, y, sess, n_cls)
            scaled = opt.get_scaled_loss(loss) if use_scaled else loss
        grads = tape.gradient(scaled, model.trainable_variables)
        if use_scaled:
            grads = opt.get_unscaled_gradients(grads)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return loss, l_sup, l_tri, l_cos

    log = dict(tag=tag, args=vars(a), n_train=int(n_train), n_eval=int(len(erows)),
               n_people=len(who), steps_per_epoch=steps, history=[])
    global_step = 0
    for ep in range(1, a.epochs + 1):
        vals = []
        for _ in range(steps):
            lr_var.assign(lr_for_step(global_step))
            global_step += 1
            xb, yb, sb = sample_batch()
            vals.append([float(v) for v in train_step(xb, yb, sb)])
        m = np.mean(vals, axis=0)
        log["history"].append(dict(epoch=ep, loss=float(m[0]), supcon=float(m[1]),
                                   triplet=float(m[2]), cosface=float(m[3]),
                                   lr=float(lr_var.numpy()), elapsed_s=float(time.time() - t0)))
        print(f"[ep {ep:2d}/{a.epochs}] loss={m[0]:.4f} (sup={m[1]:.4f}, tri={m[2]:.4f}, cos={m[3]:.4f}) "
              f"lr={float(lr_var.numpy()):.2e}  {time.time() - t0:.0f}s", flush=True)
        if not np.isfinite(m[0]):
            sys.exit(f"error: non-finite loss at epoch {ep}")
        if ep in ckpts:
            F = embed_all(model, Xe, Ae)
            epath = os.path.join(a.out, f"emb_{tag}_e{ep}.npz")
            tmp = epath + ".part.npz"
            np.savez(tmp, rows=erows, subject=man["subject"][erows], seq=man["seq"][erows],
                     frame=man["frame"][erows], full_body=full_body[erows],
                     feats=F.astype(np.float16))
            os.replace(tmp, epath)
            print(f"[saved] {epath}", flush=True)

    log["seconds"] = float(time.time() - t0)
    with open(os.path.join(a.out, f"run_{tag}.json"), "w") as fh:
        json.dump(log, fh, indent=2)
    print(f"[done] {tag} in {log['seconds'] / 60:.1f} min")


# ----------------------------------------------------------------------------- evaluation (strictly cross-session!)


def auroc(pos, neg):
    neg = np.sort(np.asarray(neg, dtype=np.float64))
    pos = np.asarray(pos, dtype=np.float64)
    below = np.searchsorted(neg, pos, side="left")
    equal = np.searchsorted(neg, pos, side="right") - below
    return float((below + 0.5 * equal).sum() / (len(pos) * len(neg)))


def weighted_auroc(pos, wpos, neg, wneg):
    o = np.argsort(neg, kind="stable")
    neg, wneg = neg[o], wneg[o]
    cum = np.concatenate([[0.0], np.cumsum(wneg)])
    below = cum[np.searchsorted(neg, pos, side="left")]
    equal = cum[np.searchsorted(neg, pos, side="right")] - below
    return float((wpos * (below + 0.5 * equal)).sum() / (wpos.sum() * wneg.sum()))


def eer(pos, neg):
    t = np.quantile(np.concatenate([pos, neg]), np.linspace(0, 1, 2001))
    far = (neg[None, :] >= t[:, None]).mean(1)
    frr = (pos[None, :] < t[:, None]).mean(1)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2.0)


def tar_at_far(pos, neg, far):
    thr = np.quantile(neg, 1.0 - far)
    return float((pos > thr).mean())


def draw_frame_pairs(e, gseq, pseq, full_body_only, rng):
    ok = e["full_body"].astype(bool) if full_body_only else np.ones(len(e["rows"]), dtype=bool)
    P = np.array(sorted(set(e["subject"][(e["seq"] == pseq) & ok].tolist())
                        & set(e["subject"][(e["seq"] == gseq) & ok].tolist())))
    gi = [np.where((e["seq"] == gseq) & (e["subject"] == s) & ok)[0] for s in P]
    pi = [np.where((e["seq"] == pseq) & (e["subject"] == s) & ok)[0] for s in P]
    c = rng.integers(0, len(P), N_FRAME_PAIRS)
    a = rng.integers(0, len(P), N_FRAME_PAIRS)
    b = (a + rng.integers(1, len(P), N_FRAME_PAIRS)) % len(P)
    same = np.array([[rng.choice(gi[i]), rng.choice(pi[i])] for i in c])
    diff = np.array([[rng.choice(gi[i]), rng.choice(pi[j])] for i, j in zip(a, b)])
    return P, same, c, diff, a, b


def cut_windows(e, seq, people, win_size, full_body_only=True):
    ok = e["full_body"].astype(bool) if full_body_only else np.ones(len(e["rows"]), dtype=bool)
    subj, blocks = [], []
    for s in people:
        idx = np.where((e["seq"] == seq) & (e["subject"] == s) & ok)[0]
        if not len(idx):
            continue
        idx = idx[np.argsort(e["frame"][idx], kind="stable")]
        for i in range(0, len(idx) - win_size + 1, win_size):
            subj.append(s)
            blocks.append(idx[i:i + win_size])
    return np.array(subj), blocks


def window_sim_matrix(F, gb, pb, mode="mean"):
    """Compute (len(gb), len(pb)) similarity matrix between windows."""
    if mode == "mean":
        Wg = np.stack([F[b].mean(0) for b in gb])
        Wp = np.stack([F[b].mean(0) for b in pb])
        Wg /= np.maximum(np.linalg.norm(Wg, axis=1, keepdims=True), 1e-12)
        Wp /= np.maximum(np.linalg.norm(Wp, axis=1, keepdims=True), 1e-12)
        return Wg @ Wp.T
    if mode == "topk":
        # Pose-matched top-k frame-pair similarity between two short windows
        ng, np_ = len(gb), len(pb)
        S = np.empty((ng, np_), dtype=np.float32)
        Fg = [F[b] for b in gb]
        Fp = [F[b] for b in pb]
        for i in range(ng):
            for j in range(np_):
                M = Fg[i] @ Fp[j].T
                flat = M.ravel()
                k = max(1, int(round(TOPK_FRAC * len(flat))))
                S[i, j] = float(np.partition(flat, len(flat) - k)[len(flat) - k:].mean())
        return S
    raise ValueError(mode)


def boot_auroc_ci(fold_tuples_per_seed, n_people):
    """Subject-cluster bootstrap over all 28 unseen people (and seeds)."""
    rp = np.random.default_rng(0)
    rs = np.random.default_rng(1)
    n_seeds = len(fold_tuples_per_seed)
    reps = np.empty(N_BOOT, dtype=np.float64)
    for b in range(N_BOOT):
        c = np.bincount(rp.integers(0, n_people, n_people), minlength=n_people).astype(np.float64)
        s_idx = rs.integers(0, n_seeds, n_seeds)
        vals = []
        for s in s_idx:
            fvals = []
            for pos, ip, neg, iq in fold_tuples_per_seed[s]:
                wp = c[ip]
                wn = c[iq[:, 0]] * c[iq[:, 1]]
                if wp.sum() > 0 and wn.sum() > 0:
                    fvals.append(weighted_auroc(pos, wp, neg, wn))
            if fvals:
                vals.append(np.mean(fvals))
        reps[b] = np.mean(vals) if vals else np.nan
    return reps


def cmd_eval(a):
    """Evaluate strictly cross-session verification on unseen people across all available conditions."""
    protocols = [("cross_walk", SEQ_A, SEQ_WALK), ("cross_still", SEQ_A, SEQ_STILL)]
    modes = [
        ("frame_all", "frame", False, None),
        ("frame_fullbody", "frame", True, None),
        ("win25_mean", "window", True, "mean"),
        ("win25_topk", "window", True, "topk"),
    ]

    n_folds = 1 if a.split == "main22" else 4
    anthro_e = a.anthro_E if a.anthro_E is not None else a.E

    # Discover available legacy CONDITIONS and non-default backbone keys
    found = {}
    eval_keys = []
    for cond in CONDITIONS:
        c_seeds = {}
        for seed in range(10):
            paths = [os.path.join(a.out, f"emb_{a.split}_f{k}_{cond}_s{seed}_e{a.E}.npz")
                     for k in range(n_folds)]
            if all(os.path.exists(p) for p in paths):
                c_seeds[seed] = paths
        if c_seeds:
            found[cond] = c_seeds
            eval_keys.append(cond)
        if COND_CHANNELS[cond] > 0:
            for bb in BACKBONES:
                if bb == "convnext_tiny":
                    continue
                key = f"{cond}__{bb}"
                b_seeds = {}
                for seed in range(10):
                    paths = [os.path.join(a.out, f"emb_{a.split}_f{k}_{key}_s{seed}_e{a.E}.npz")
                             for k in range(n_folds)]
                    if all(os.path.exists(p) for p in paths):
                        b_seeds[seed] = paths
                if b_seeds:
                    found[key] = b_seeds
                    eval_keys.append(key)

    if not found:
        sys.exit(f"error: no completed {a.split} embeddings at epoch {a.E} in {a.out}")

    # Load depth_anthro_siamese at anthro_e for virtual 50/50 late cosine fusion
    anthro_seeds = {}
    for seed in range(10):
        paths = [os.path.join(a.out, f"emb_{a.split}_f{k}_depth_anthro_siamese_s{seed}_e{anthro_e}.npz")
                 for k in range(n_folds)]
        if all(os.path.exists(p) for p in paths):
            anthro_seeds[seed] = paths

    late_sources = {}
    if anthro_seeds:
        for img_key in list(eval_keys):
            if img_key.startswith("depth_metric_3d") and not img_key.startswith("depth_metric_3d_fusion"):
                common_seeds = sorted(set(found[img_key]) & set(anthro_seeds))
                if common_seeds:
                    vkey = f"late50_{img_key}"
                    late_sources[vkey] = (img_key, common_seeds)
                    eval_keys.append(vkey)

    def _load_seed_map(seed_paths_map):
        loaded = {}
        everyone = set()
        for seed, paths in sorted(seed_paths_map.items()):
            loaded[seed] = []
            for p in paths:
                d = np.load(p, allow_pickle=False)
                e = {k: d[k] for k in d.files}
                F = e["feats"].astype(np.float32)
                F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
                e["feats"] = F
                loaded[seed].append(e)
                everyone |= set(e["subject"].tolist())
        return loaded, np.array(sorted(everyone))

    results = []
    boot_reps = {}

    for prot_name, gseq, pseq in protocols:
        ant_tag = f", anthro_E={anthro_e}" if (late_sources and anthro_e != a.E) else ""
        print(f"\n================ {prot_name.upper()} ({gseq} <-> {pseq}, split={a.split}, E={a.E}{ant_tag}) ================")
        for mname, kind, fb_only, wmode in modes:
            print(f"\n--- {mname} ---")
            print(f"{'condition':38s} seeds  AUROC [95% CI]       EER     Acc@EER  TAR@1%  TAR@10%")
            for cond in eval_keys:
                per_seed_tuples = []
                per_seed_metrics = []
                if cond in late_sources:
                    img_key, common_seeds = late_sources[cond]
                    img_loaded, people_img = _load_seed_map({s: found[img_key][s] for s in common_seeds})
                    ant_loaded, people_ant = _load_seed_map({s: anthro_seeds[s] for s in common_seeds})
                    assert np.array_equal(people_img, people_ant)
                    people_all = people_img
                    n_used_seeds = len(common_seeds)
                    seed_list = common_seeds
                    for seed in common_seeds:
                        ftups, fmets = [], []
                        for e_img, e_ant in zip(img_loaded[seed], ant_loaded[seed]):
                            assert np.array_equal(e_img["rows"], e_ant["rows"])
                            F_img, F_ant = e_img["feats"], e_ant["feats"]
                            if kind == "frame":
                                P, same, ps, diff, da, db = draw_frame_pairs(
                                    e_img, gseq, pseq, fb_only, np.random.default_rng(0))
                                pos_img = (F_img[same[:, 0]] * F_img[same[:, 1]]).sum(1)
                                neg_img = (F_img[diff[:, 0]] * F_img[diff[:, 1]]).sum(1)
                                pos_ant = (F_ant[same[:, 0]] * F_ant[same[:, 1]]).sum(1)
                                neg_ant = (F_ant[diff[:, 0]] * F_ant[diff[:, 1]]).sum(1)
                                pos = 0.5 * pos_img + 0.5 * pos_ant
                                neg = 0.5 * neg_img + 0.5 * neg_ant
                                gidx = np.searchsorted(people_all, P)
                                ip = gidx[ps]
                                iq = np.stack([gidx[da], gidx[db]], axis=1)
                            else:
                                P = sorted(set(e_img["subject"][e_img["seq"] == pseq].tolist()))
                                gs, gb = cut_windows(e_img, gseq, P, a.window, full_body_only=fb_only)
                                ps, pb = cut_windows(e_img, pseq, P, a.window, full_body_only=fb_only)
                                S_img = window_sim_matrix(F_img, gb, pb, mode=wmode)
                                S_ant = window_sim_matrix(F_ant, gb, pb, mode=wmode)
                                S = 0.5 * S_img + 0.5 * S_ant
                                same_m = gs[:, None] == ps[None, :]
                                pos, neg = S[same_m], S[~same_m]
                                I, J = np.broadcast_arrays(
                                    np.searchsorted(people_all, gs)[:, None],
                                    np.searchsorted(people_all, ps)[None, :],
                                )
                                ip = I[same_m]
                                iq = np.stack([I[~same_m], J[~same_m]], axis=1)
                            ftups.append((pos, ip, neg, iq))
                            fmets.append((auroc(pos, neg), eer(pos, neg),
                                          tar_at_far(pos, neg, 0.01), tar_at_far(pos, neg, 0.10)))
                        per_seed_tuples.append(ftups)
                        per_seed_metrics.append(np.mean(fmets, axis=0))
                else:
                    seed_map = found[cond]
                    loaded, people_all = _load_seed_map(seed_map)
                    n_used_seeds = len(seed_map)
                    seed_list = sorted(seed_map)
                    for seed in sorted(loaded):
                        ftups, fmets = [], []
                        for e in loaded[seed]:
                            F = e["feats"]
                            if kind == "frame":
                                P, same, ps, diff, da, db = draw_frame_pairs(
                                    e, gseq, pseq, fb_only, np.random.default_rng(0))
                                pos = (F[same[:, 0]] * F[same[:, 1]]).sum(1)
                                neg = (F[diff[:, 0]] * F[diff[:, 1]]).sum(1)
                                gidx = np.searchsorted(people_all, P)
                                ip = gidx[ps]
                                iq = np.stack([gidx[da], gidx[db]], axis=1)
                            else:
                                P = sorted(set(e["subject"][e["seq"] == pseq].tolist()))
                                gs, gb = cut_windows(e, gseq, P, a.window, full_body_only=fb_only)
                                ps, pb = cut_windows(e, pseq, P, a.window, full_body_only=fb_only)
                                S = window_sim_matrix(F, gb, pb, mode=wmode)
                                same_m = gs[:, None] == ps[None, :]
                                pos, neg = S[same_m], S[~same_m]
                                I, J = np.broadcast_arrays(
                                    np.searchsorted(people_all, gs)[:, None],
                                    np.searchsorted(people_all, ps)[None, :],
                                )
                                ip = I[same_m]
                                iq = np.stack([I[~same_m], J[~same_m]], axis=1)
                            ftups.append((pos, ip, neg, iq))
                            fmets.append((auroc(pos, neg), eer(pos, neg),
                                          tar_at_far(pos, neg, 0.01), tar_at_far(pos, neg, 0.10)))
                        per_seed_tuples.append(ftups)
                        per_seed_metrics.append(np.mean(fmets, axis=0))

                reps = boot_auroc_ci(per_seed_tuples, len(people_all))
                boot_reps[(prot_name, mname, cond)] = reps
                avg = np.mean(per_seed_metrics, axis=0)
                lo, hi = float(np.nanpercentile(reps, 2.5)), float(np.nanpercentile(reps, 97.5))
                row = dict(protocol=prot_name, mode=mname, condition=cond,
                           seeds=seed_list, n_people=len(people_all),
                           auroc=float(avg[0]), lo=lo, hi=hi,
                           eer=float(avg[1]), acc_eer=float(1.0 - avg[1]),
                           tar1=float(avg[2]), tar10=float(avg[3]),
                           auroc_per_seed=[float(x[0]) for x in per_seed_metrics])
                results.append(row)
                print(f"{cond:38s} {n_used_seeds:5d}  {row['auroc']:.3f} [{lo:.3f}, {hi:.3f}]  "
                      f"{100 * row['eer']:5.1f}%  {100 * row['acc_eer']:6.1f}%  "
                      f"{100 * row['tar1']:5.1f}%  {100 * row['tar10']:6.1f}%")

    # Key paired contrasts (identical test pairs & bootstrap draws!)
    print("\n================ KEY PAIRED CONTRASTS (AUROC delta [95% CI]) ================")
    pairs_to_check = [
        ("depth_metric_3d", "depth_scale_6m", "metric 3D vs old scale_removed"),
        ("depth_metric_3d", "rgb_scale", "metric 3D depth vs colour"),
        ("depth_metric_3d", "rgb_jitter", "metric 3D depth vs colour+jitter"),
        ("depth_metric_3d_fusion", "depth_metric_3d", "fusion vs metric 3D image alone"),
        ("depth_metric_3d_fusion", "depth_anthro_siamese", "fusion vs anthro MLP alone"),
        ("depth_metric_3d_fusion", "rgb_scale", "fusion depth vs colour"),
        ("depth_metric_sil", "depth_sil_scale", "metric scale effect (silhouettes)"),
        ("depth_slab_scale", "depth_sil_scale", "3D relief effect (without metric scale)"),
        ("depth_metric_3d", "depth_metric_sil", "3D relief effect (on top of metric scale)"),
        ("depth_metric_3d", "depth_slab_scale", "metric scale effect (with 3D relief)"),
        ("depth_metric_3d__efficientnet_b0", "depth_metric_3d", "EffNetB0 vs ConvNeXt-Tiny (metric 3D)"),
        ("depth_metric_3d__mobilenet_v2", "depth_metric_3d", "MobileNetV2 vs ConvNeXt-Tiny (metric 3D)"),
        ("depth_metric_3d__efficientnet_b0", "rgb_jitter__efficientnet_b0", "EffNetB0: metric 3D vs RGB+jitter"),
        ("depth_metric_3d__mobilenet_v2", "rgb_jitter__mobilenet_v2", "MobileNetV2: metric 3D vs RGB+jitter"),
        ("late50_depth_metric_3d", "depth_metric_3d", "late50(ConvNeXt+anthro) vs ConvNeXt alone"),
        ("late50_depth_metric_3d", "depth_anthro_siamese", "late50(ConvNeXt+anthro) vs anthro alone"),
        ("late50_depth_metric_3d__efficientnet_b0", "depth_metric_3d__efficientnet_b0", "late50(EffNetB0+anthro) vs EffNetB0 alone"),
        ("late50_depth_metric_3d__efficientnet_b0", "late50_depth_metric_3d", "late50(EffNetB0) vs late50(ConvNeXt)"),
        ("late50_depth_metric_3d__mobilenet_v2", "depth_metric_3d__mobilenet_v2", "late50(MobileNetV2+anthro) vs MobileNetV2 alone"),
        ("late50_depth_metric_3d__mobilenet_v2", "late50_depth_metric_3d", "late50(MobileNetV2) vs late50(ConvNeXt)"),
    ]
    contrasts = []
    for prot_name, _, _ in protocols:
        for mname, _, _, _ in modes:
            for c1, c2, desc in pairs_to_check:
                k1, k2 = (prot_name, mname, c1), (prot_name, mname, c2)
                if k1 in boot_reps and k2 in boot_reps:
                    r1 = next(r for r in results if (r["protocol"], r["mode"], r["condition"]) == k1)
                    r2 = next(r for r in results if (r["protocol"], r["mode"], r["condition"]) == k2)
                    diff_reps = boot_reps[k1] - boot_reps[k2]
                    diff = r1["auroc"] - r2["auroc"]
                    lo, hi = float(np.nanpercentile(diff_reps, 2.5)), float(np.nanpercentile(diff_reps, 97.5))
                    contrasts.append(dict(protocol=prot_name, mode=mname, a=c1, b=c2,
                                          desc=desc, diff=diff, lo=lo, hi=hi))
                    print(f"  {prot_name:11s} {mname:14s} | {desc:42s}: {diff:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    ant_file_sfx = f"_antE{anthro_e}" if anthro_e != a.E else ""
    out_path = os.path.join(a.out, f"eval_{a.split}_E{a.E}{ant_file_sfx}_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(out_path, "w") as fh:
        json.dump(dict(split=a.split, E=a.E, anthro_E=anthro_e, window=a.window,
                       results=results, contrasts=contrasts), fh, indent=2)
    print(f"\n[written] {out_path}")


# ----------------------------------------------------------------------------- sanity check & runs


def cmd_verify_metric(a):
    """Fast CPU sanity check on Nibi: verify sequential load speed, metric height, and TF graph."""
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    from hiride_train import open_shards
    t0 = time.time()
    man, keep, full_body = load_prep(a.prep)
    shards = open_shards(a.prep, "depth")
    idx = np.where(keep & full_body)[0][:512]
    X = load_condition_arrays(shards, man, idx, "depth_metric_3d", dtype=np.float32)
    print(f"[verify_metric] loaded & rendered {len(idx)} frames in {time.time() - t0:.2f} s; shape={X.shape}, finite={np.isfinite(X).all()}")
    # Quick TF model + loss + AdamW smoke check for 1-ch, 3-ch, anthro MLP, dual-branch fusion, & compact backbones
    smoke_cases = [
        ("convnext_tiny", 1, False, 0),
        ("convnext_tiny", 3, False, 0),
        ("convnext_tiny", 3, True, 0),
        ("convnext_tiny", 0, False, 49),
        ("convnext_tiny", 3, False, 49),
        ("efficientnet_b0", 3, False, 0),
        ("efficientnet_b0", 1, False, 0),
        ("mobilenet_v2", 3, False, 0),
        ("mobilenet_v2", 1, False, 0),
    ]
    for bb, ch, rgb_norm, adim in smoke_cases:
        tf.keras.backend.clear_session()
        m = build_siamese(ch, 256, 8, apply_imagenet_rgb_norm=rgb_norm, anthro_dim=adim, backbone=bb)
        opt = tf.keras.optimizers.AdamW(learning_rate=1e-4, weight_decay=WEIGHT_DECAY)
        yb = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int32)
        sb = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int32)
        if ch == 0:
            xb = np.random.randn(8, adim).astype(np.float32)
        elif adim > 0:
            xb = [np.random.randn(8, 256, 256, ch).astype(np.float32), np.random.randn(8, adim).astype(np.float32)]
        else:
            xb = np.random.randn(8, 256, 256, ch).astype(np.float32)
        with tf.GradientTape() as tape:
            f, bn, cos_sim = m(xb, training=True)
            loss, l_sup, l_tri, l_cos = siamese_losses(f, bn, cos_sim, yb, sb, 8)
        grads = tape.gradient(loss, m.trainable_variables)
        opt.apply_gradients(zip(grads, m.trainable_variables))
        assert np.isfinite(float(loss))
        print(f"[smoke] bb={bb:15s} ch={ch} rgb_norm={str(rgb_norm):5s} adim={adim:2d} "
              f"params={m.count_params():,} loss={float(loss):.4f} OK")


def cmd_runs(a):
    """Print run lines for SLURM array submission."""
    conds = a.conditions.split(",") if a.conditions else list(CONDITIONS)
    seeds = [int(s) for s in a.seeds.split(",")]
    folds = [0] if a.split == "main22" else [0, 1, 2, 3]
    bb = getattr(a, "backbone", "convnext_tiny")
    lines = []
    for cond in conds:
        bb_arg = f" --backbone {bb}" if (bb != "convnext_tiny" and cond != "depth_anthro_siamese") else ""
        for s in seeds:
            for f in folds:
                lines.append(f"--split {a.split} --fold {f} --condition {cond}{bb_arg} --seed {s} --epochs {a.epochs}")
    print("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("runs", help="print SLURM array run list")
    r.add_argument("--split", choices=("folds43", "main22"), default="folds43")
    r.add_argument("--conditions", default=None, help="comma-separated subset of conditions")
    r.add_argument("--backbone", choices=BACKBONES, default="convnext_tiny")
    r.add_argument("--seeds", default="0", help="comma-separated seeds (e.g. 0 or 0,1,2)")
    r.add_argument("--epochs", type=int, default=EPOCHS_DEFAULT)

    t = sub.add_parser("train", help="train one Siamese run")
    t.add_argument("--prep", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--split", choices=("folds43", "main22"), default="folds43")
    t.add_argument("--fold", type=int, default=0, choices=(0, 1, 2, 3))
    t.add_argument("--condition", choices=CONDITIONS, required=True)
    t.add_argument("--backbone", choices=BACKBONES, default="convnext_tiny")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=EPOCHS_DEFAULT)
    t.add_argument("--ckpts", type=lambda s: tuple(int(x) for x in s.split(",")), default=CKPTS_DEFAULT)
    t.add_argument("--no-mixed", dest="mixed", action="store_false")

    e = sub.add_parser("eval", help="evaluate cross-session unseen-person verification")
    e.add_argument("--out", required=True)
    e.add_argument("--split", choices=("folds43", "main22"), default="folds43")
    e.add_argument("--E", type=int, default=EPOCHS_DEFAULT)
    e.add_argument("--anthro-E", type=int, default=None, help="epoch for depth_anthro_siamese in 50/50 late fusion (default: E)")
    e.add_argument("--window", type=int, default=WINDOW_SIZE)

    v = sub.add_parser("verify_metric", help="sanity check metric canvas vs stature_mm")
    v.add_argument("--prep", required=True)

    a = ap.parse_args(argv)
    {"runs": cmd_runs, "train": cmd_train, "eval": cmd_eval, "verify_metric": cmd_verify_metric}[a.cmd](a)


if __name__ == "__main__":
    main()
