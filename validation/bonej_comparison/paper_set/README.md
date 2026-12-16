# BoneJ cross-check for the paper

14 masks, all 96 × 96 × 96 voxels at 39 µm (0.039 mm), 8-bit, bone = 255:

| File | What it is |
|---|---|
| `real_specimen*_cube*.tif` (10) | real vertebral cubes from the benchmark, lowest and highest BV/TV of each specimen |
| `synthetic_perforated_cube*.tif` (2) | perforated-preset synthetic cubes matched to two of the real cubes |
| `phantom_plates_t6_p16.tif` | parallel plates, 6 voxels (234 µm) thick every 16 voxels: Tb.Th must be 234 µm, Tb.Sp 390 µm |
| `phantom_rods_r3_p16.tif` | square lattice of rods along X, radius 3 voxels |

The ten real cubes are not included, because they are cut from a published
dataset (Palanca, 2016, doi:10.6084/m9.figshare.4308926.v2). Download the scans,
run `scripts/compare_generators.py` and then `export_paper_set.py` to make them.
The values measured on all 14 masks are included: `bonej.csv` (BoneJ),
`expected.csv` (BRIDGE) and `agreement.csv` (comparison).

## In Fiji (with BoneJ installed: Help › Update › Manage update sites › BoneJ)

For each TIFF:

1. Open it and check Image › Properties shows voxel width, height and depth 0.039 mm. If not, set them.
2. Run the BoneJ commands below and copy the results into `bonej.csv` (start from `bonej_template.csv`).

| Column in bonej.csv | BoneJ command | Units to enter |
|---|---|---|
| `BVTV` | Fraction › Area/Volume fraction (BV/TV) | fraction (0–1) |
| `TbTh_um` | Thickness, trabecular thickness, mean | µm (BoneJ gives mm: × 1000) |
| `TbSp_um` | Thickness, trabecular spacing, mean | µm (× 1000) |
| `ConnD_per_mm3` | Connectivity (Conn.D) | mm⁻³ |
| `DA` | Anisotropy, DA | as given (0 isotropic, 1 anisotropic) |
| `SMI` | Structure Model Index | as given |

Leave a cell blank if a command fails (for example Connectivity on the phantoms, which are not one connected particle).

## Then

```
python validation/bonej_comparison/compare_paper_set.py --set validation/bonej_comparison/paper_set
```

This writes `agreement.csv` (bias, SD, 95% limits of agreement and mean relative difference per measure) and `fig_bonej_bland_altman.png`.

Expected differences: BoneJ's DA comes from an ellipsoid fitted to the mean intercept lengths, while BRIDGE uses the eigenvalues of the MIL fabric tensor, so DA may differ systematically even when both are correct. Tb.Th, Tb.Sp and BV/TV should agree closely.
