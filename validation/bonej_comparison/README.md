# Tb.Th: this repository against BoneJ

BoneJ runs inside Fiji, so part of this comparison is run by hand. The
comparison reported in the paper is in `paper_set/`.

1. `python validation/bonej_comparison/export_masks.py`
   Writes five phantoms (plates, rods, a sphere) and three generated volumes
   to `masks/` as 8-bit TIFF stacks at 39 µm, and our values to `expected.csv`.
2. In Fiji with BoneJ installed (Help › Update › Manage update sites › BoneJ),
   open each TIFF, check Image › Properties shows 39 µm voxels, then run
   Plugins › BoneJ › Thickness with "Trabecular thickness" selected. Note the
   Tb.Th Mean.
3. Create `bonej.csv` here:

   ```
   name,bonej_tbth_mean_um
   plate_4vox,...
   ```

4. `python validation/bonej_comparison/compare.py`

For reference, against an independent implementation (porespy) our means were
within 6% on generated bone, and exact on flat plates.
