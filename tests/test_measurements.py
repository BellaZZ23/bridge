"""
tests/test_measurements.py
===========================
Tests for trabecular.fe.measurements — BoneJ-equivalent morphometrics.

Run with plots:
    pytest tests/test_measurements.py --plots -v
"""
import numpy as np
import pytest
from trabecular.fe.measurements import (
    measure_thickness,
    measure_connectivity,
    measure_all_bonej,
)

VOXEL_UM = 39.0
REQUIRED_KEYS = {
    "BVTV", "TbTh_um_p50", "TbTh_um_p90", "TbTh_um_mean",
    "TbSp_um_p50", "TbSp_um_p90", "TbSp_um_mean",
    "TbN_per_mm", "Euler", "connectivity", "n_components",
    "lcc_frac", "thickness_map", "spacing_map",
}


class TestMeasureThickness:
    def test_bone_thickness_nonzero(self, small_mask):
        result = measure_thickness(small_mask, VOXEL_UM, is_bone=True)
        assert result["p50"] > 0, "Median Tb.Th should be positive"

    def test_marrow_thickness_nonzero(self, small_mask):
        result = measure_thickness(small_mask, VOXEL_UM, is_bone=False)
        assert result["p50"] > 0, "Median Tb.Sp should be positive"

    def test_empty_mask_returns_zeros(self):
        empty = np.zeros((10, 10, 10), dtype=np.uint8)
        result = measure_thickness(empty, VOXEL_UM, is_bone=True)
        assert result["p50"] == 0.0

    def test_thickness_in_microns(self, small_mask):
        result = measure_thickness(small_mask, VOXEL_UM, is_bone=True)
        # For a 32×32 volume at 39 µm, Tb.Th should be between 1 and 10 voxels
        assert VOXEL_UM < result["p50"] < VOXEL_UM * 15

    def test_map_shape_matches_mask(self, small_mask):
        result = measure_thickness(small_mask, VOXEL_UM, is_bone=True)
        assert result["map"].shape == small_mask.shape

    def test_percentile_ordering(self, small_mask):
        result = measure_thickness(small_mask, VOXEL_UM, is_bone=True)
        assert result["p10"] <= result["p50"] <= result["p90"]


class TestLocalThicknessPhantoms:
    """Local thickness must return the true thickness of simple shapes."""

    def test_plate_thickness_exact(self):
        from trabecular.fe.measurements import local_thickness_map
        plate = np.zeros((24, 40, 40), dtype=bool)
        plate[:, :, 15:21] = True                      # 6 voxels thick
        lt = local_thickness_map(plate)
        assert np.allclose(lt[plate], 6.0)

    def test_rod_diameter_within_ten_percent(self):
        from trabecular.fe.measurements import local_thickness_map
        _, yy, xx = np.mgrid[:24, :40, :40]
        rod = ((yy - 20) ** 2 + (xx - 20) ** 2) <= 5 ** 2   # diameter 10
        assert abs(local_thickness_map(rod)[rod].mean() - 10.0) <= 1.0

    def test_measure_thickness_reports_true_plate_thickness(self):
        plate = np.zeros((24, 40, 40), dtype=np.uint8)
        plate[:, :, 15:21] = 1
        result = measure_thickness(plate, VOXEL_UM, is_bone=True)
        assert result["mean"] == pytest.approx(6 * VOXEL_UM, rel=0.01)
        assert result["p50"] == pytest.approx(6 * VOXEL_UM, rel=0.01)

    def test_background_is_zero(self):
        from trabecular.fe.measurements import local_thickness_map
        plate = np.zeros((16, 24, 24), dtype=bool)
        plate[:, :, 10:14] = True
        assert np.all(local_thickness_map(plate)[~plate] == 0)


class TestMeasureConnectivity:
    def test_returns_required_keys(self, small_mask):
        result = measure_connectivity(small_mask)
        for key in ("euler_number", "connectivity", "n_components", "lcc_fraction"):
            assert key in result

    def test_lcc_fraction_range(self, small_mask):
        result = measure_connectivity(small_mask)
        assert 0.0 <= result["lcc_fraction"] <= 1.0

    def test_n_components_positive(self, small_mask):
        result = measure_connectivity(small_mask)
        assert result["n_components"] >= 1

    def test_euler_is_integer(self, small_mask):
        result = measure_connectivity(small_mask)
        assert isinstance(result["euler_number"], int)


class TestMeasureAllBonej:
    def test_required_keys_present(self, small_mask):
        result = measure_all_bonej(small_mask, VOXEL_UM, verbose=False)
        missing = REQUIRED_KEYS - set(result.keys())
        assert not missing, f"Missing keys: {missing}"

    def test_bvtv_matches_mask(self, small_mask):
        result = measure_all_bonej(small_mask, VOXEL_UM, verbose=False)
        expected_bvtv = float(small_mask.mean())
        assert abs(result["BVTV"] - expected_bvtv) < 1e-6

    def test_bvtv_in_range(self, small_mask):
        result = measure_all_bonej(small_mask, VOXEL_UM, verbose=False)
        assert 0.0 < result["BVTV"] < 1.0

    def test_tbth_positive(self, small_mask):
        result = measure_all_bonej(small_mask, VOXEL_UM, verbose=False)
        assert result["TbTh_um_p50"] > 0

    def test_tbsp_positive(self, small_mask):
        result = measure_all_bonej(small_mask, VOXEL_UM, verbose=False)
        assert result["TbSp_um_p50"] > 0

    def test_tbn_positive(self, small_mask):
        result = measure_all_bonej(small_mask, VOXEL_UM, verbose=False)
        assert result["TbN_per_mm"] > 0

    def test_lcc_frac_range(self, small_mask):
        result = measure_all_bonej(small_mask, VOXEL_UM, verbose=False)
        assert 0.0 <= result["lcc_frac"] <= 1.0

    def test_plot_morphometrics(self, small_mask, save_plot):
        import matplotlib.pyplot as plt

        result = measure_all_bonej(small_mask, VOXEL_UM, verbose=False)
        tmap   = result["thickness_map"]
        smap   = result["spacing_map"]
        mid_z  = small_mask.shape[0] // 2

        fig, axes = plt.subplots(1, 3, figsize=(13, 4))

        axes[0].imshow(small_mask[mid_z].T, cmap="gray", origin="lower")
        axes[0].set_title(f"Bone mask (z={mid_z})\nBV/TV = {result['BVTV']:.3f}")

        im1 = axes[1].imshow(tmap[mid_z].T, cmap="plasma", origin="lower",
                              vmin=0, vmax=tmap[small_mask > 0].max() * 1.1)
        axes[1].set_title(
            f"Tb.Th map (µm)\np50 = {result['TbTh_um_p50']:.0f} µm"
        )
        plt.colorbar(im1, ax=axes[1], fraction=0.046, label="µm")

        im2 = axes[2].imshow(smap[mid_z].T, cmap="viridis", origin="lower",
                              vmin=0)
        axes[2].set_title(
            f"Tb.Sp map (µm)\np50 = {result['TbSp_um_p50']:.0f} µm"
        )
        plt.colorbar(im2, ax=axes[2], fraction=0.046, label="µm")

        plt.suptitle(
            f"BoneJ morphometrics | BV/TV={result['BVTV']:.3f} | "
            f"Tb.Th={result['TbTh_um_p50']:.0f} µm | "
            f"Tb.N={result['TbN_per_mm']:.2f} /mm | "
            f"LCC={result['lcc_frac']:.3f}",
            fontsize=10, fontweight="bold",
        )
        plt.tight_layout()
        save_plot(fig, "03_morphometrics")


def test_trabecular_number_is_inverse_mid_axis_spacing():
    """Parallel plates of thickness t repeating every p voxels: the mid-axes
    are p apart, so Tb.N = 1/p, whatever the plate thickness. The plate-model
    value BV/TV / Tb.Th = (t/p)/t gives the same here, but the two differ for
    real bone; both are returned."""
    from trabecular.generator_comparison import measure
    vox = 10.0
    for t, p in ((4, 12), (6, 12), (4, 16)):
        m = np.zeros((48, 48, 48), dtype=bool)
        for x0 in range((p - t) // 2, 48, p):      # plates centred in each period
            m[:, :, x0:x0 + t] = True
        r = measure(m, vox, fe=False, r_max=8)
        expected = 1000.0 / (p * vox)
        assert abs(r["TbN_per_mm"] - expected) / expected < 0.1, (t, p, r["TbN_per_mm"], expected)
        assert "TbN_plate_per_mm" in r


class TestLocalThicknessBoneJAgreement:
    """Exact radii and BoneJ's surface clean-up (November 2026 fix)."""

    def test_sphere_reads_its_diameter(self):
        from trabecular.fe.measurements import local_thickness_map
        zz, yy, xx = np.mgrid[:31, :31, :31]
        ball = (zz - 15) ** 2 + (yy - 15) ** 2 + (xx - 15) ** 2 < 10 ** 2
        mean = local_thickness_map(ball)[ball].mean()
        assert 18.5 <= mean <= 20.5          # true diameter 20

    def test_cleanup_raises_curved_surfaces_only(self):
        from trabecular.fe.measurements import local_thickness_map
        plate = np.zeros((24, 40, 40), dtype=bool)
        plate[:, :, 15:21] = True
        assert np.allclose(local_thickness_map(plate, cleanup=False)[plate],
                           local_thickness_map(plate)[plate])
        _, yy, xx = np.mgrid[:24, :40, :40]
        rod = ((yy - 20) ** 2 + (xx - 20) ** 2) <= 5 ** 2
        raw = local_thickness_map(rod, cleanup=False)[rod].mean()
        assert local_thickness_map(rod)[rod].mean() >= raw

    def test_radii_are_not_rounded_down(self):
        # the core of this rod is sqrt(13) voxels from the background, a value
        # off the 0.25-voxel grid the old code rounded to (which gave 7.0)
        from trabecular.fe.measurements import local_thickness_map
        _, yy, xx = np.mgrid[:8, :21, :21]
        rod = ((yy - 10) ** 2 + (xx - 10) ** 2) <= 10
        lt = local_thickness_map(rod, cleanup=False)
        assert lt[4, 10, 10] == pytest.approx(2 * np.sqrt(13), rel=1e-6)


class TestEdgeCorrectedEuler:
    """Conn.D with BoneJ's edge correction (Odgaard and Gundersen, 1993)."""

    def test_closed_object_is_unchanged(self):
        from trabecular.fe.measurements import euler_delta
        m = np.zeros((20, 20, 20), bool)
        m[5:15, 5:15, 5:15] = True
        m[8:12, 8:12, 8:12] = False             # a cavity: chi = 2
        assert euler_delta(m) == pytest.approx(2.0)

    def test_rod_crossing_the_cube_contributes_nothing(self):
        # an infinite rod has chi 0 per unit length; a cut piece reads chi = 1
        from trabecular.fe.measurements import euler_delta
        m = np.zeros((20, 20, 20), bool)
        m[:, 8:12, 8:12] = True
        assert euler_delta(m) == pytest.approx(0.0)

    def test_plate_crossing_the_cube_contributes_nothing(self):
        from trabecular.fe.measurements import euler_delta
        m = np.zeros((20, 20, 20), bool)
        m[:, :, 8:12] = True
        assert euler_delta(m) == pytest.approx(0.0)

    def test_infinite_lattice_of_rods_has_negative_contribution(self):
        # three orthogonal rods through the cube meet at one node: as part of
        # an infinite cubic lattice each cell adds one handle (delta chi = -2
        # for three rods joined at one node spanning all faces)
        from trabecular.fe.measurements import euler_delta
        m = np.zeros((21, 21, 21), bool)
        m[:, 9:12, 9:12] = True
        m[9:12, :, 9:12] = True
        m[9:12, 9:12, :] = True
        assert euler_delta(m) == pytest.approx(-2.0)
