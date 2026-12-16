"""
Export test masks for a side-by-side check of Tb.Th against BoneJ.

    python validation/bonej_comparison/export_masks.py

Writes 8-bit TIFF stacks (bone = 255) with the voxel size stored in the file,
plus expected.csv with this repository's mean local thickness for each one.
Then follow README.md in this folder to measure the same files in BoneJ and
run compare.py.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "fe_coupling"))

from trabecular.fe.measurements import local_thickness_map          # noqa: E402
from step3_generator_fe_coupling import generate_bone_volume        # noqa: E402

VOXEL_UM = 39.0
N = 64


def plate(t):
    m = np.zeros((N, N, N), bool); a = (N - t) // 2; m[a:a + t] = True; return m


def rod(d):
    z, y, x = np.mgrid[:N, :N, :N]; c = (N - 1) / 2
    return ((y - c) ** 2 + (x - c) ** 2) <= (d / 2) ** 2


def sphere(d):
    z, y, x = np.mgrid[:N, :N, :N]; c = (N - 1) / 2
    return ((z - c) ** 2 + (y - c) ** 2 + (x - c) ** 2) <= (d / 2) ** 2


def main():
    import tifffile
    out = HERE / "masks"
    out.mkdir(exist_ok=True)
    cases = {
        "plate_4vox": (plate(4), 4), "plate_8vox": (plate(8), 8),
        "rod_8vox": (rod(8), 8), "rod_16vox": (rod(16), 16),
        "sphere_20vox": (sphere(20), 20),
    }
    for seed, bvtv in ((42, 0.33), (7, 0.20), (11, 0.25)):
        vol = generate_bone_volume(nx=96, ny=96, nz=48, target_bvtv=bvtv, seed=seed,
                                   close_iters=1, measure=False, verbose=False)
        cases[f"generated_seed{seed}_bvtv{int(bvtv * 100)}"] = (vol["bone_mask"].astype(bool), None)

    rows = []
    for name, (mask, nominal) in cases.items():
        tifffile.imwrite(out / f"{name}.tif", mask.astype(np.uint8) * 255, imagej=True,
                         resolution=(1.0 / VOXEL_UM, 1.0 / VOXEL_UM),
                         metadata={"spacing": VOXEL_UM, "unit": "micron", "axes": "ZYX"})
        lt = local_thickness_map(mask) * VOXEL_UM
        rows.append({"name": name,
                     "nominal_um": "" if nominal is None else nominal * VOXEL_UM,
                     "ours_tbth_mean_um": round(float(lt[mask].mean()), 1),
                     "bvtv": round(float(mask.mean()), 4)})
        print(f"{name:32s} ours Tb.Th mean = {rows[-1]['ours_tbth_mean_um']} µm")
    with (HERE / "expected.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"\nWrote {len(rows)} masks to {out} and expected.csv")


if __name__ == "__main__":
    main()
