"""
tests/test_generator.py
=======================
Tests for the synthetic trabecular bone generator (trabecular.generator).

Volumes are kept small (64 x 64 x 32) so the whole file runs in well under
a minute. Covers: output contract, BV/TV control, reproducibility,
connectivity, and the Tb.Th calibration loop including its convergence flag.
"""
import numpy as np
import pytest

from trabecular.generator import generate, generate_calibrated

VOXEL_UM = 39.0
SIZE = dict(nx=64, ny=64, nz=32)


@pytest.fixture(scope="module")
def volume():
    return generate(target_bvtv=0.30, voxel_um=VOXEL_UM, seed=11, verbose=False, **SIZE)


class TestOutputContract:
    def test_required_keys(self, volume):
        for key in ("bone_mask", "morphometrics", "calibration", "field", "seed",
                    "shape_zyx", "voxel_um"):
            assert key in volume, f"missing key: {key}"

    def test_mask_shape_is_zyx(self, volume):
        assert volume["bone_mask"].shape == (SIZE["nz"], SIZE["ny"], SIZE["nx"])

    def test_mask_is_binary(self, volume):
        assert set(np.unique(volume["bone_mask"])) <= {0, 1}

    def test_morphometric_keys(self, volume):
        m = volume["morphometrics"]
        for key in ("BVTV", "TbTh_um_mean", "TbTh_um_p50", "TbSp_um_mean",
                    "TbSp_um_p50", "TbN_per_mm", "lcc_frac"):
            assert key in m, f"missing morphometric: {key}"
        assert m["TbTh_um_mean"] > VOXEL_UM, "Tb.Th should exceed one voxel"
        assert m["TbSp_um_mean"] > 0

    def test_unknown_keyword_raises(self):
        # Guards against arguments that are silently ignored (plate_weight
        # used to be accepted and had no effect).
        with pytest.raises(TypeError):
            generate(target_bvtv=0.30, plate_weight=0.5, verbose=False, **SIZE)


class TestBvtvControl:
    @pytest.mark.parametrize("target", [0.15, 0.25, 0.35, 0.45])
    @pytest.mark.parametrize("seed", [1, 2])
    def test_bvtv_within_tolerance(self, target, seed):
        r = generate(target_bvtv=target, voxel_um=VOXEL_UM, seed=seed,
                     verbose=False, measure=False, **SIZE)
        got = float(r["bone_mask"].astype(bool).mean())
        assert abs(got - target) <= 0.02, f"BV/TV {got:.3f} vs target {target}"


class TestReproducibility:
    def test_same_seed_same_volume(self):
        a = generate(target_bvtv=0.30, seed=5, verbose=False, measure=False, **SIZE)
        b = generate(target_bvtv=0.30, seed=5, verbose=False, measure=False, **SIZE)
        assert np.array_equal(a["bone_mask"], b["bone_mask"])

    def test_different_seed_different_volume(self):
        a = generate(target_bvtv=0.30, seed=5, verbose=False, measure=False, **SIZE)
        b = generate(target_bvtv=0.30, seed=6, verbose=False, measure=False, **SIZE)
        assert not np.array_equal(a["bone_mask"], b["bone_mask"])


class TestConnectivity:
    def test_single_connected_structure(self, volume):
        assert volume["morphometrics"]["lcc_frac"] >= 0.99


class TestTbThCalibration:
    def test_reachable_target_converges(self):
        r = generate_calibrated(target_bvtv=0.33, target_tbth_um=160.0,
                                voxel_um=VOXEL_UM, close_iters=1, seed=3,
                                verbose=False, **SIZE)
        assert r["tbth_converged"], (
            f"asked 160 um, got {r['tbth_achieved_um']:.0f} um")
        assert abs(r["tbth_achieved_um"] - 160.0) <= 10.0
        assert abs(r["morphometrics"]["BVTV"] - 0.33) <= 0.02
        assert len(r["calibration_log"]) >= 1

    def test_unreachable_target_is_flagged(self):
        # 30 um is thinner than one 39 um voxel: it cannot be reached and the
        # result must say so rather than pass silently.
        r = generate_calibrated(target_bvtv=0.33, target_tbth_um=30.0,
                                voxel_um=VOXEL_UM, close_iters=1, seed=3,
                                verbose=False, **SIZE)
        assert r["tbth_converged"] is False
        assert r["tbth_target_um"] == 30.0
        assert r["tbth_achieved_um"] > 30.0

    def test_no_target_falls_back_to_plain_generation(self):
        r = generate_calibrated(target_bvtv=0.30, target_tbth_um=None,
                                seed=5, verbose=False, **SIZE)
        assert "tbth_converged" not in r
        assert r["morphometrics"]["BVTV"] > 0


class TestBoundaryAndAnisotropy:
    def test_bone_reaches_every_face(self):
        # Closing used to strip close_iters voxels of bone from every face,
        # leaving the volume wrapped in marrow (zero stiffness between platens).
        v = generate(target_bvtv=0.35, voxel_um=VOXEL_UM, seed=4, verbose=False,
                     measure=False, close_iters=3, **SIZE)["bone_mask"].astype(bool)
        for axis in range(3):
            faces = np.moveaxis(v, axis, 0)
            assert faces[0].mean() > 0.1 and faces[-1].mean() > 0.1, axis

    def test_aniso_ratio_one_is_unchanged_and_two_aligns_with_z(self):
        from trabecular.generator_comparison import mil_fabric
        kw = dict(nx=48, ny=48, nz=48, target_bvtv=0.35, voxel_um=VOXEL_UM, seed=6,
                  verbose=False, measure=False, close_iters=1)
        iso = generate(**kw)["bone_mask"]
        same = generate(aniso_ratio=1.0, **kw)["bone_mask"]
        assert np.array_equal(iso, same)
        stretched = generate(aniso_ratio=2.0, **kw)
        assert stretched["aniso_ratio"] == 2.0
        da_iso, _, _ = mil_fabric(iso.astype(bool), n_dirs=32)
        da_z, axis, _ = mil_fabric(stretched["bone_mask"].astype(bool), n_dirs=32)
        assert da_z > da_iso + 0.2
        assert abs(axis[0]) > 0.9          # longest intercepts along Z

    def test_calibrated_passes_aniso_ratio_on(self):
        v = generate_calibrated(target_bvtv=0.35, target_tbth_um=200, voxel_um=VOXEL_UM,
                                seed=2, verbose=False, close_iters=1, aniso_ratio=2.0,
                                max_iters=3, nx=48, ny=48, nz=48)
        assert v["aniso_ratio"] == 2.0
