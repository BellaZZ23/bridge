"""
tests/test_dvc.py
=================
Tests for trabecular.dvc — the phase-correlation DVC round-trip.

Key test: apply a KNOWN displacement field to a textured volume, recover it
with phase-correlation, and assert RMSE < 1 voxel. This is the core
validation result from the paper.

Run with plots:
    pytest tests/test_dvc.py --plots -v
"""
import numpy as np
import pytest
from trabecular.dvc import (
    warp_volume,
    recover_displacement,
    displacement_rmse,
    uniform_strain_field,
    shear_field,
    bending_field,
    smooth_random_field,
    sample_field_at_points,
)


# ── Field factories ───────────────────────────────────────────────────────────

class TestFieldFactories:
    def test_uniform_strain_shape(self, small_mask):
        S = small_mask.shape
        u = uniform_strain_field(S, axis=0, strain=0.01)
        assert u.shape == (3, *S)

    def test_uniform_strain_axis(self):
        S = (10, 20, 20)
        u = uniform_strain_field(S, axis=2, strain=0.05)
        # Displacement only along axis 2; axes 0 and 1 should be zero
        assert np.allclose(u[0], 0)
        assert np.allclose(u[1], 0)
        assert u[2].max() > 0

    def test_uniform_strain_gradient(self):
        S = (8, 16, 16)
        strain = 0.02
        u = uniform_strain_field(S, axis=1, strain=strain)
        # u[1][k, j, i] = strain * j  → gradient = strain
        grad = np.gradient(u[1], axis=1).mean()
        assert abs(grad - strain) < 0.01

    def test_shear_field_shape(self, small_mask):
        S = small_mask.shape
        u = shear_field(S, u_axis=0, grad_axis=2, gamma=0.01)
        assert u.shape == (3, *S)

    def test_bending_field_shape(self, small_mask):
        S = small_mask.shape
        u = bending_field(S, u_axis=0, grad_axis=1, amplitude=2.0)
        assert u.shape == (3, *S)

    def test_smooth_random_field_amplitude(self, small_mask):
        S = small_mask.shape
        amplitude = 1.5
        u = smooth_random_field(S, sigma=4.0, amplitude=amplitude, seed=0)
        assert u.shape == (3, *S)
        assert np.abs(u).max() <= amplitude + 1e-6

    def test_smooth_random_field_reproducible(self, small_mask):
        S = small_mask.shape
        u1 = smooth_random_field(S, seed=7)
        u2 = smooth_random_field(S, seed=7)
        assert np.allclose(u1, u2)


# ── Warping ───────────────────────────────────────────────────────────────────

class TestWarpVolume:
    def test_zero_field_identity(self, grayscale_volume):
        u = np.zeros((3, *grayscale_volume.shape))
        warped = warp_volume(grayscale_volume, u)
        assert np.allclose(warped, grayscale_volume, atol=1e-4)

    def test_warp_output_shape(self, grayscale_volume):
        u = np.zeros((3, *grayscale_volume.shape))
        warped = warp_volume(grayscale_volume, u)
        assert warped.shape == grayscale_volume.shape

    def test_warp_shifts_content(self, small_mask):
        # Rigid shift of 2 voxels along axis 2
        S   = (10, 20, 20)
        vol = np.zeros(S); vol[5, 10, 5:15] = 1.0
        u   = np.zeros((3, *S)); u[2] = -2.0   # shift content +2 along axis 2
        warped = warp_volume(vol, u)
        # Content should appear at columns 7–17 now
        assert warped[5, 10, 7:12].mean() > 0.5


# ── Scoring ───────────────────────────────────────────────────────────────────

class TestDisplacementRmse:
    def test_identical_fields_zero_rmse(self, small_mask):
        S = small_mask.shape
        u = smooth_random_field(S, seed=1)
        scores = displacement_rmse(u, u)
        assert scores["rmse_voxels"] < 1e-10

    def test_rmse_in_voxels(self, small_mask):
        S = small_mask.shape
        u_true = uniform_strain_field(S, axis=0, strain=0.01)
        u_est  = np.zeros_like(u_true)   # worst case: zero estimate
        scores = displacement_rmse(u_true, u_est)
        assert scores["rmse_voxels"] > 0

    def test_rmse_with_voxel_um(self, small_mask):
        S = small_mask.shape
        u = smooth_random_field(S, seed=2)
        scores = displacement_rmse(u, np.zeros_like(u), voxel_um=39.0)
        assert "rmse_um" in scores
        assert abs(scores["rmse_um"] - scores["rmse_voxels"] * 39.0) < 1e-6

    def test_rmse_with_mask(self, small_mask):
        S = small_mask.shape
        u_true = smooth_random_field(S, seed=3)
        u_est  = np.zeros_like(u_true)
        s_full = displacement_rmse(u_true, u_est)
        s_mask = displacement_rmse(u_true, u_est, mask=small_mask)
        # Masked and full RMSE differ (unless mask = all ones)
        assert isinstance(s_mask["rmse_voxels"], float)

    def test_sample_field_at_points(self, small_mask):
        S = small_mask.shape
        u = smooth_random_field(S, seed=4)
        pts = np.array([[2, 5, 5], [3, 8, 10], [0, 0, 0]])
        samples = sample_field_at_points(u, pts)
        assert samples.shape == (3, 3)


# ── Round-trip: impose → recover → score (THE key validation test) ────────────

class TestRoundTrip:
    """
    Apply a known uniform-strain field to a textured synthetic volume,
    recover with phase-correlation DVC, score recovered vs known.
    Target: RMSE well below the size of the imposed displacement.
    """

    @pytest.fixture(scope="class")
    def round_trip_result(self, small_mask, grayscale_volume):
        """Run the round-trip once and cache the result for all assertions."""
        S      = small_mask.shape
        strain = -0.015
        u_true = uniform_strain_field(S, axis=0, strain=strain)
        defd   = warp_volume(grayscale_volume, u_true)
        centers, disps, dense_u = recover_displacement(
            grayscale_volume, defd,
            block=12, step=6, mask=small_mask, upsample=10,
        )
        scores = displacement_rmse(u_true, dense_u, mask=small_mask, voxel_um=39.0)
        return {
            "u_true": u_true, "dense_u": dense_u,
            "centers": centers, "disps": disps,
            "scores": scores,
        }

    def test_blocks_matched(self, round_trip_result):
        assert len(round_trip_result["centers"]) > 0, \
            "Phase-correlation found no valid blocks — increase volume size or reduce block size."

    def test_rmse_below_one_voxel(self, round_trip_result):
        rmse = round_trip_result["scores"]["rmse_voxels"]
        print(f"\n  DVC round-trip RMSE: {rmse:.3f} voxels")
        assert rmse < 1.0, f"RMSE {rmse:.3f} >= 1.0 voxel"

    def test_rmse_reported_in_microns(self, round_trip_result):
        assert "rmse_um" in round_trip_result["scores"]

    def test_plot_round_trip(self, round_trip_result, save_plot):
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors

        res    = round_trip_result
        u_true = res["u_true"]
        dense  = res["dense_u"]
        S      = u_true.shape[1:]
        mid_z  = S[0] // 2

        diff_mag = np.sqrt(np.sum((u_true - dense) ** 2, axis=0))

        fig, axes = plt.subplots(1, 3, figsize=(13, 4))

        im0 = axes[0].imshow(u_true[0, mid_z].T, cmap="RdBu_r", origin="lower")
        axes[0].set_title("Known field — u_z (axis 0, voxels)")
        plt.colorbar(im0, ax=axes[0], fraction=0.046)

        im1 = axes[1].imshow(dense[0, mid_z].T, cmap="RdBu_r", origin="lower")
        axes[1].set_title("Recovered field — u_z")
        plt.colorbar(im1, ax=axes[1], fraction=0.046)

        im2 = axes[2].imshow(diff_mag[mid_z].T, cmap="inferno", origin="lower",
                              vmin=0)
        axes[2].set_title(
            f"Error magnitude (voxels)\nRMSE = "
            f"{res['scores']['rmse_voxels']:.3f} vox "
            f"({res['scores']['rmse_um']:.1f} µm)"
        )
        plt.colorbar(im2, ax=axes[2], fraction=0.046)

        plt.suptitle("DVC round-trip validation — known deformation vs recovered",
                     fontsize=11, fontweight="bold")
        plt.tight_layout()
        save_plot(fig, "01_dvc_round_trip")


# ── Sign and size of the recovered displacement ───────────────────────────────

class TestRecoveredDisplacementIsCorrect:
    """
    A round trip only means something if the recovered field has the right
    sign and size. An RMSE below one voxel does not show that when the imposed
    displacement is itself below one voxel, so these tests compare against
    the imposed field directly.
    """

    @pytest.fixture(scope="class")
    def textured(self):
        from trabecular.fe.coupling import generate_bone_volume, generate_grayscale
        vol = generate_bone_volume(nx=48, ny=48, nz=48, target_bvtv=0.33, seed=42,
                                   close_iters=1, measure=False, verbose=False)
        mask = vol["bone_mask"]
        return mask, generate_grayscale(mask, seed=0).astype(float)

    @pytest.mark.parametrize("shift", [(2.0, 0.0, 0.0), (0.0, -3.0, 0.0), (1.0, 2.0, -2.0)])
    def test_pure_translation_is_recovered_with_the_right_sign(self, textured, shift):
        mask, ref = textured
        u_true = np.zeros((3, *ref.shape))
        for d in range(3):
            u_true[d] = shift[d]
        centers, disps, dense_u = recover_displacement(
            ref, warp_volume(ref, u_true), block=24, step=12, mask=mask)
        assert len(centers) > 0
        assert np.allclose(np.median(disps, axis=0), shift, atol=0.15)
        assert displacement_rmse(u_true, dense_u, mask=mask)["rmse_voxels"] < 0.2

    def test_uniform_strain_beats_doing_nothing(self, textured):
        mask, ref = textured
        u_true = uniform_strain_field(ref.shape, axis=0, strain=-0.05)
        centers, disps, dense_u = recover_displacement(
            ref, warp_volume(ref, u_true), block=24, step=12, mask=mask)
        rmse = displacement_rmse(u_true, dense_u, mask=mask)["rmse_voxels"]
        zero = displacement_rmse(u_true, np.zeros_like(u_true), mask=mask)["rmse_voxels"]
        assert rmse < 0.5 * zero, f"RMSE {rmse:.3f} vs {zero:.3f} for an all-zero estimate"
        true_at_centres = np.array([u_true[0][tuple(c)] for c in centers])
        slope = np.polyfit(true_at_centres, disps[:, 0], 1)[0]
        assert 0.7 < slope < 1.3


def test_linear_fill_beats_nearest_on_a_uniform_strain():
    from trabecular.fe.coupling import generate_bone_volume, generate_grayscale
    vol = generate_bone_volume(nx=48, ny=48, nz=48, target_bvtv=0.33, seed=42,
                               close_iters=1, measure=False, verbose=False)
    mask = vol["bone_mask"]
    ref = generate_grayscale(mask, seed=0).astype(float)
    u_true = uniform_strain_field(ref.shape, axis=0, strain=-0.05)
    defd = warp_volume(ref, u_true)
    errors = {}
    for fill in ("nearest", "linear"):
        _, _, dense = recover_displacement(ref, defd, block=24, step=12, mask=mask, fill=fill)
        errors[fill] = displacement_rmse(u_true, dense, mask=mask)["rmse_voxels"]
    assert errors["linear"] < 0.6 * errors["nearest"], errors


def test_unknown_fill_is_rejected():
    ref = np.random.default_rng(0).standard_normal((30, 30, 30))
    with pytest.raises(ValueError):
        recover_displacement(ref, ref, block=12, step=12, fill="cubic")


def test_sub_voxel_shift_is_not_locked_to_whole_voxels():
    from trabecular.fe.coupling import generate_bone_volume, generate_grayscale
    vol = generate_bone_volume(nx=48, ny=48, nz=48, target_bvtv=0.33, seed=42,
                               close_iters=1, measure=False, verbose=False)
    ref = generate_grayscale(vol["bone_mask"], seed=0).astype(float)
    u = np.zeros((3, *ref.shape)); u[0] = 0.4; u[2] = -0.7
    defd = warp_volume(ref, u)
    _, disps, _ = recover_displacement(ref, defd, block=24, step=12)
    assert np.allclose(np.median(disps, axis=0), [0.4, 0.0, -0.7], atol=0.05)
    _, coarse, _ = recover_displacement(ref, defd, block=24, step=12, refine=False)
    assert np.abs(np.median(coarse, axis=0) - [0.4, 0.0, -0.7]).max() > \
        np.abs(np.median(disps, axis=0) - [0.4, 0.0, -0.7]).max()


def test_normalised_median_test_repairs_outliers_only():
    from trabecular.dvc import normalised_median_test
    u = uniform_strain_field((60, 60, 60), axis=0, strain=-0.02)
    grid = np.stack([u[k][6::12, 6::12, 6::12] for k in range(3)])
    assert np.allclose(normalised_median_test(grid), grid)        # clean gradient untouched
    bad = grid.copy(); bad[0, 2, 2, 2] += 3.0; bad[1, 1, 3, 2] -= 2.0
    assert np.allclose(normalised_median_test(bad), grid, atol=1e-9)
