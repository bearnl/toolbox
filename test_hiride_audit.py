"""Unit tests for the Paper 2 pre-submission audit fixes.

Run directly on a node with numpy/scipy/tensorflow (e.g., Nibi venv311):
    python test_hiride_audit.py
or via pytest:
    pytest test_hiride_audit.py -v
"""
import json
import os
import sys
import tempfile
import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import tensorflow as tf

from hiride_keys import arch_key, cell_key
from hiride_train import (
    DEPTH_CLIP_MM,
    FX_640,
    FY_640,
    attach_aux,
    build_alexnet,
    build_convnext,
    depth_to_normals,
    load_split_arrays,
    open_shards,
    quantise_depth,
    run_tag,
    scale_remove,
)


def _synthetic_tilted_plane(S=256, n_true=(0.30, -0.40, None), z0_mm=2800.0):
    """Build a synthetic tilted plane on a 640x480 -> SxS squashed grid."""
    nx, ny, nz = n_true
    if nz is None:
        nz = float(np.sqrt(1.0 - nx * nx - ny * ny))
    n_vec = np.array([nx, ny, nz], dtype=np.float64)

    fx = FX_640 * S / 640.0
    fy = FY_640 * S / 480.0
    u = (np.arange(S, dtype=np.float64) - S / 2.0)[None, :]
    v = (np.arange(S, dtype=np.float64) - S / 2.0)[:, None]

    denom = nx * (u / fx) + ny * (v / fy) + nz
    z_mm = (nz * z0_mm) / denom

    mask = np.zeros((S, S), dtype=np.uint8)
    mask[40:180, 140:220] = 1
    # Carve a z=0 dropout hole inside the foreground to verify rim-bleed masking.
    mask_hole = mask.copy()
    depth_mm = np.where(mask > 0, z_mm, 0.0)
    depth_mm[100:104, 175:179] = 0.0

    depth01 = (np.clip(depth_mm, 0.0, DEPTH_CLIP_MM) / DEPTH_CLIP_MM).astype(np.float32)[..., None]
    return depth01, mask_hole, n_vec.astype(np.float32)


def test_depth_to_normals_tilted_plane_and_scale_remove():
    S = 256
    d = 4
    depth01, mask, n_true = _synthetic_tilted_plane(S=S)
    nrm = depth_to_normals(depth01, mask, baseline_px=d)

    assert nrm.shape == (S, S, 3)
    assert nrm.dtype == np.float32
    assert np.all(nrm >= -1.0) and np.all(nrm <= 1.0)

    # Strict zero outside valid foreground AND within baseline d of any rim/hole.
    fg = (mask > 0) & (depth01[..., 0] > 0)
    vx = np.zeros((S, S), dtype=bool)
    vy = np.zeros((S, S), dtype=bool)
    vx[:, d:-d] = fg[:, 2 * d:] & fg[:, :-2 * d]
    vy[d:-d, :] = fg[2 * d:, :] & fg[:-2 * d, :]
    valid = fg & vx & vy

    assert np.all(nrm[~valid] == 0.0), "non-zero normal bleed onto invalid/rim pixels"
    assert valid.sum() > 2000

    # Deep interior points recover the exact 3D plane normal (confirming separate fx, fy).
    err = np.linalg.norm(nrm[valid] - n_true[None, :], axis=-1)
    assert float(err.max()) < 1e-4, f"max normal error {err.max():.6f} >= 1e-4"

    # scale_remove transforms the 3-channel normal map alongside the mask cleanly.
    sr_nrm = scale_remove(nrm, mask, fill=0.0, is_depth=False)
    sr_sil = scale_remove(np.ones_like(depth01), mask, fill=0.0, is_depth=False)[..., 0] > 0.5
    assert np.all(sr_nrm >= -1.0) and np.all(sr_nrm <= 1.0)
    assert np.all(sr_nrm[~sr_sil] == 0.0), "rescaled normals leaked outside rescaled mask"

    # Centred interior of sr_nrm must still match n_true accurately.
    cy, cx = S // 2, S // 2
    patch = sr_nrm[cy - 15:cy + 15, cx - 10:cx + 10]
    patch_err = np.linalg.norm(patch - n_true[None, None, :], axis=-1)
    assert float(patch_err.max()) < 1e-3, f"rescaled normal error {patch_err.max():.6f}"


def test_load_split_arrays_normals_no_double_scaling():
    S = 256
    depth01, mask, n_true = _synthetic_tilted_plane(S=S)
    raw_mm = np.round(depth01[..., 0] * DEPTH_CLIP_MM).astype(np.uint16)

    with tempfile.TemporaryDirectory() as tmp:
        np.save(os.path.join(tmp, "training_depth.npy"), raw_mm[None, ...])
        np.save(os.path.join(tmp, "training_mask.npy"), mask[None, ...])
        np.savez(os.path.join(tmp, "training_index.npz"), manifest_row=np.array([0], dtype=np.int64))
        with open(os.path.join(tmp, "prep_meta.json"), "w") as fh:
            json.dump({"shards_ok": True}, fh)

        shards = open_shards(tmp, "depth", "user")
        arr = load_split_arrays(
            shards,
            np.array([0], dtype=np.int64),
            modality="depth",
            condition="scale_removed",
            encoding="normals",
        )

    assert arr.shape == (1, S, S, 3)
    assert float(arr.min()) >= -1.0 and float(arr.max()) <= 1.0
    # Background must remain 0.0 (not -1.0 from out*2 - 1).
    assert np.all(arr[0, 0:10, 0:10] == 0.0)
    cy, cx = S // 2, S // 2
    patch = arr[0, cy - 15:cy + 15, cx - 10:cx + 10]
    patch_err = np.linalg.norm(patch - n_true[None, None, :], axis=-1)
    assert float(patch_err.max()) < 5e-3, f"end-to-end normal error {patch_err.max():.6f}"


def test_bits1_vs_bits2_scale_remove_collision():
    # Construct a person crop with slightly >50% pixels at 3200 mm (>=3 m) and
    # the rest at 2800 mm (<3 m).
    H = W = 128
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[24:104, 44:84] = 1
    img = np.zeros((H, W, 1), dtype=np.float32)
    img[24:66, 44:84, 0] = 3200.0 / DEPTH_CLIP_MM
    img[66:104, 44:84, 0] = 2800.0 / DEPTH_CLIP_MM

    # bits=1: levels {0.25, 0.75}; median is 0.75; target_depth is 0.5.
    # Shift is +0.5 - 0.75 = -0.25, so 0.25 -> 0.0 -> clipped to 0.001 (collides with fill=0).
    q1 = quantise_depth(img, bits=1)
    assert set(np.unique(q1[mask > 0]).tolist()) == {0.25, 0.75}
    assert float(np.median(q1[mask > 0])) == 0.75
    sr1 = scale_remove(q1, mask, fill=0.0, is_depth=True)
    fg1 = sr1[..., 0] > 0
    assert fg1.any()
    assert np.isclose(float(sr1[..., 0][fg1].min()), 1e-3, atol=1e-6), (
        f"expected 0.25 -> 0.001 collision, got {sr1[..., 0][fg1].min()}"
    )

    # bits=2: levels {0.125, 0.375, 0.625, 0.875}; median is 0.625.
    # Shift is +0.5 - 0.625 = -0.125, so 0.375 -> 0.25 (clean 0.25 gap above fill=0).
    q2 = quantise_depth(img, bits=2)
    assert set(np.unique(q2[mask > 0]).tolist()) == {0.375, 0.625}
    assert float(np.median(q2[mask > 0])) == 0.625
    sr2 = scale_remove(q2, mask, fill=0.0, is_depth=True)
    fg2 = sr2[..., 0] > 0
    assert fg2.any()
    assert np.isclose(float(sr2[..., 0][fg2].min()), 0.25, atol=1e-6), (
        f"expected 0.375 -> 0.25 separation, got {sr2[..., 0][fg2].min()}"
    )


def test_attach_aux_film_cross_derivative():
    tf.keras.utils.set_random_seed(0)

    # Backward compatibility: default aux_dim=0 and aux_mode="linear"
    m_plain = build_alexnet((64, 64, 1), 10, head="stripe", aux_dim=0)
    assert len(m_plain.inputs) == 1

    m_lin = build_alexnet((64, 64, 1), 10, head="stripe", aux_dim=4, aux_mode="linear")
    m_film = build_alexnet((64, 64, 1), 10, head="stripe", aux_dim=4, aux_mode="film")
    m_cnxt = build_convnext((64, 64, 1), 10, pretrained=False, head="stripe",
                            aux_dim=4, aux_mode="film")

    x_img = tf.constant(np.random.default_rng(1).normal(size=(2, 64, 64, 1)).astype(np.float32))
    x_aux = tf.constant(np.random.default_rng(2).normal(size=(2, 4)).astype(np.float32))

    for m in (m_lin, m_film, m_cnxt):
        y = m([x_img, x_aux], training=False)
        assert y.shape == (2, 10)
        assert np.all(np.isfinite(y.numpy()))

    # Measure direct multiplicative interaction between feature vector x and aux in attach_aux.
    def attach_cross_deriv(mode):
        L = tf.keras.layers
        inp = L.Input(shape=(16,))
        feat = L.Dense(16, use_bias=False)(inp)
        inputs, fused = attach_aux(L, inp, feat, aux_dim=3, aux_mode=mode)
        out = L.Dense(5)(fused)
        mod = tf.keras.Model(inputs, out)
        f_in = tf.constant([[0.5] * 16], dtype=tf.float32)
        a_in = tf.constant([[1.0, -0.5, 0.25]], dtype=tf.float32)
        with tf.GradientTape() as outer:
            outer.watch(a_in)
            with tf.GradientTape() as inner:
                inner.watch(f_in)
                logits = mod([f_in, a_in], training=False)
                obj = logits[0, 0]
            gf = inner.gradient(obj, f_in)
            gf_energy = tf.reduce_sum(tf.square(gf))
        gc = outer.gradient(gf_energy, a_in)
        return float(np.max(np.abs(gc.numpy())))

    lin_cross = attach_cross_deriv("linear")
    film_cross = attach_cross_deriv("film")
    assert lin_cross == 0.0, f"expected zero linear cross-derivative, got {lin_cross}"
    assert film_cross > 1e-6, f"expected positive FiLM cross-derivative, got {film_cross}"

    # Verify full AlexNet FiLM model also runs under mixed_float16.
    prev_policy = tf.keras.mixed_precision.global_policy()
    try:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        m_fp16 = build_alexnet((64, 64, 1), 10, head="stripe", aux_dim=4, aux_mode="film")
        y_fp16 = m_fp16([x_img, x_aux], training=False)
        assert y_fp16.dtype == tf.float32
        assert np.all(np.isfinite(y_fp16.numpy()))
    finally:
        tf.keras.mixed_precision.set_global_policy(prev_policy)


def test_keys_and_run_tag_preserve_legacy_and_separate_film():
    base = dict(policy="R4_cross_session", modality="depth", arch="alexnet",
                condition="person", seed=0, aux="dist")
    film = dict(base, aux_mode="film")
    assert run_tag(base) == "R4_cross_session_depth_alexnet_person_s0_auxdist"
    assert run_tag(film) == "R4_cross_session_depth_alexnet_person_s0_auxdist_film"
    assert arch_key(base) == "alexnet/auxdist"
    assert arch_key(film) == "alexnet/auxdist_film"
    assert cell_key(base) != cell_key(film)


def main():
    tests = [
        test_depth_to_normals_tilted_plane_and_scale_remove,
        test_load_split_arrays_normals_no_double_scaling,
        test_bits1_vs_bits2_scale_remove_collision,
        test_attach_aux_film_cross_derivative,
        test_keys_and_run_tag_preserve_legacy_and_separate_film,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"  [PASS] {fn.__name__}")
        except Exception as exc:
            failed += 1
            print(f"  [FAIL] {fn.__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
