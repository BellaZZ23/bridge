# BRIDGE: trabecular bone analysis tool

BRIDGE stands for Bone Reconstruction, Image Deformation, Generation and
Encoding. The Python package is still imported as `trabecular`.

A Streamlit app and Python package for generating synthetic trabecular bone,
running micro-finite-element (micro-FE) analysis on it, and comparing the
simulated strain fields with digital volume correlation (DVC) measurements.
It is the classical backbone of the Quantum Image Correlation (QIC) project
at the University of Greenwich.

What BRIDGE contributes, which published methods it re-implements, the
libraries it uses, the codes it is compared with and the datasets it was
tested on (none of them ours) are set out in [CREDITS.md](CREDITS.md).

## Run it

Python 3.11 or 3.12:

```
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell
source .venv/bin/activate          # macOS / Linux
pip install -r requirements.txt
streamlit run app.py
```

To use BRIDGE as a Python library in your own scripts, install it from the
clone in editable mode (the generator and FE solvers are loaded from the
`fe_coupling/` and `scripts/` folders of the clone, so a plain `pip install .`
is not supported yet):

```
pip install -r requirements.txt
pip install -e .
python -c "from trabecular.fe.coupling import generate_bone_volume; print(generate_bone_volume(nx=64, ny=64, nz=64, target_bvtv=0.3, verbose=False)['bone_mask'].mean())"
```

The app opens at http://localhost:8501. No data is needed: open
**Generator**, pick a preset and press **Generate**, then go to **FE solver**
and **3D viewer**. The home page has a five-step tour.

## Pages

`app.py` is a router. The app has a home page and these pages: Data loader,
ROI detection, Generator, FE solver, DVC, Pipeline (NCC), 3D viewer and
Dimension reduction.

## Uploading scans

The Data loader accepts TIFF stacks (files or ZIP), DICOM (one multi-frame
file, the slice files of a series, or a ZIP of the series; needs `pydicom`),
NIfTI and `.npy`. DICOM slices are ordered by their position in the header,
and the voxel size is read from the header unless it is the 1 mm placeholder
many micro-CT exports leave, in which case enter it in the sidebar.
Streamlit limits each upload to 200 MB by default.

Scans larger than 8 million voxels (200 x 200 x 200) are binned by a whole
number in each direction when they are loaded, and the voxel size is scaled
to match. The app says so when it happens. Change the limit with
`TRABECULAR_MAX_VOXELS`. The WebGL viewer is sent a smaller 8-bit copy
(128 voxels on the longest edge by default).

## Exporting results

Every page has an **Export results** panel in the sidebar. It lists what the
session holds (generated and real volumes, masks, morphometrics, FE results,
strain fields, batches of samples) and downloads the chosen items as one ZIP.
Volumes are written as NIfTI (voxel size in the header), TIFF (ImageJ spacing
tags) or NumPy (Z, Y, X). FE results come as `fe_summary.json` (with units),
`fe_elements.csv` (centroid and all strain components per element) and one
volume per strain component. Each ZIP has a `README.txt` and a
`manifest.json` describing every file. The code is in `trabecular/export.py`.

## Micro-FE notes

- Two solvers: TechMesh (tetrahedra, clamped ends) and a voxel solver
  (hexahedra, frictionless ends). They do not give the same apparent modulus
  for the same volume: the end conditions differ, and linear tetrahedra are
  stiffer than hexahedra on struts only a few voxels thick.
  `tests/test_fe_patch.py` checks both against cases with a known answer.
- The shared code is in `trabecular/fe/common.py`; `trabecular/fe/solver.py`
  is the only copy of the TechMesh solver (`fe_coupling/techmesh_solver.py`
  re-exports it).
- Strains: shear components are tensor shear in both solvers. The von Mises
  value is the standard equivalent strain, sqrt(2/3 e:e).
- With a grayscale volume, every element gets its own Young's modulus.
- Torque reports an apparent shear modulus from the reaction torque and the
  torsion constant of the bounding cross-section.
- Large systems are solved with preconditioned conjugate gradients to a
  relative residual of 1e-6 (set `TRABECULAR_FE_RTOL=1e-10` for a tighter
  solve; 1e-6 gives the apparent modulus to 7 significant figures and was
  1.4-1.9x faster on a 96 x 96 x 40 volume), small ones with a direct solver.
- Only bone joining the two loaded faces through shared voxel faces is
  meshed (`trabecular.fe.common.load_bearing_mask`); floating or
  corner-linked pieces carry no load. The result reports `removed_voxels`.
- The FE page keeps the last four results for the session, so re-running the
  same volume with the same settings is instant. Set `TRABECULAR_FE_SOLVER=direct` to force the
  direct solver. Above 400,000 unknowns the preconditioner is algebraic
  multigrid (pyamg), about 1.8x faster than the diagonal one at a million
  unknowns but using 1-2 GB more memory; set
  `TRABECULAR_FE_PRECONDITIONER=jacobi` to use less memory.
- Typical cost on a two-core machine for the default 128 x 128 x 40 volume
  (214,000 bone voxels) at full resolution: TechMesh about 90 s and 2 GB,
  voxel solver about 4 min and 2.5 GB.
- Subsampling is quick but changes the result (9% at BV/TV 0.33 and 24% at
  BV/TV 0.20 in tests on generated bone), so the FE page uses full resolution
  by default up to 300,000 bone voxels.

## DVC page

The **DVC** page measures displacement and strain between a reference and a
deformed scan. It has two modes:

- **Known deformation test.** The page deforms a volume (the generated
  volume, the loaded scan or a demo volume) by a field it knows exactly
  (rigid translation, uniform strain, smooth random field or a micro-FE
  solution), runs the DVC and reports the error. Use it to choose block
  settings and to see the accuracy to expect.
- **Two scans.** Reference and deformed scans from the session or uploaded
  (TIFF, DICOM, NIfTI, NumPy or ZIP). They must have the same size and be
  roughly aligned.

Results: displacement and strain maps, histograms, measured against imposed
displacement, and an export (`dvc_results/`: `dvc_summary.json`,
`dvc_blocks.csv`, dense displacement volumes, the imposed field and both
scans). Volumes larger than 160 voxels on a side are centre-cropped on this
page to keep it interactive; use `scripts/dvc_benchmark.py` for full scans.
The code is in `trabecular/dvc_workflow.py`. The method is local DVC (Bay et
al. 1999) with upsampled phase correlation (Guizar-Sicairos et al. 2008),
Gauss-Newton refinement and the normalised median test (Westerweel and
Scarano 2005); for higher-order shape functions or global DVC use spam
(Stamati et al. 2020).

## Dimension reduction (the quantum bridge)

A quantum circuit loads only a few numbers per sample (one angle per qubit,
or 2^n amplitudes on n qubits); a micro-CT cube or strain map has hundreds of
thousands of voxels. The **Dimension reduction** page bridges the two:

1. **Datasets.** Synthetic samples in one or more groups (each with its own
   BV/TV, Tb.Th, anisotropy and perforation ranges and number of samples;
   every sample has its own seed and is generated with Tb.Th matched to its
   target), cubes cut from the loaded scan, or cubes of an FE strain or DVC
   displacement map (treated like greyscale images). Synthetic sets download
   as one file per sample, one folder per group, with `dataset.csv` and
   `manifest.json`.
2. **Reduce.** Morphometric features (BV/TV, Tb.Th, Tb.Sp, Tb.N, BS/BV,
   Conn.D, SMI, DA, correlation lengths) or image features (each sample
   resampled to a small grid), standardised and reduced by PCA, UMAP or
   t-SNE. PCA shows the explained variance and loadings.
3. **Reduced, encoded export.** Angle encoding (one component per qubit, scaled
   to 0-π) or amplitude encoding (unit vector of length 2^n). The ZIP holds
   the features, components, encoded data, labels, a manifest with the
   standardisation, PCA components and encoding ranges (to transform new
   samples the same way) and loader examples for Qiskit and PennyLane.

A fourth tab summarises the published quantum-kernel result (preprint); set
`PREPRINT_URL` in `pages/5b_bridge.py` to link it. The code is in
`trabecular/bridge.py` and `trabecular/datasets.py`. For larger sets use the
command line, which writes straight to a folder and can be resumed:

```
python scripts/make_dataset.py --out datasets/bvtv_classes --shape 64 \
    --group low:100:0.20-0.28:140-180 --group high:100:0.36-0.45:190-230
```

## DVC notes

`trabecular.dvc.recover_displacement` is a reference block-matching DVC:
upsampled phase correlation for each block, then a few Gauss-Newton
(Lucas-Kanade) steps on a cubic-spline interpolation of the deformed scan to
remove the bias towards whole and half voxels. Outliers are found with the
normalised median test (Westerweel & Scarano 2005) and replaced by the
median of their neighbours. The dense field is interpolated linearly between
block centres. A pure translation is recovered to about 0.03 voxel.

`trabecular.validation.run_validation_loop` uses an FE displacement field as
the known deformation, extended into the marrow from the nearest bone node.
On the 128 x 128 x 40 test volume (2% strain, x5) the round-trip RMSE is
0.48-0.50 voxels on a field of about 3.3-3.5 voxels RMS.

## Benchmarking against other DVC codes

`scripts/dvc_benchmark.py` runs the DVC on a pair of scans (for example the
DVC Challenge foam and wood data), computes strains, and compares the
displacement and strain distributions with another code's results
(Wasserstein distance, Kolmogorov-Smirnov statistic, mean and spread) and
point by point where positions overlap. If the imposed deformation is known
(`--translation`, `--strain`), it also reports errors against it. Reads
TIFF stacks or folders of slices, raw, NumPy, NIfTI, MATLAB and HDF5.

```
python scripts/dvc_benchmark.py --ref ref.tif --def def.tif --voxel-um 20 \
    --block 32 --step 16 --compare other_code.csv --label "Other code" \
    --other-units um --out results/foam
```

Output: `summary.json`, `summary.csv`, `ours_points.csv` and
`distributions.png`.

## DVC accuracy on a real scan (imposed deformation)

With a single scan of a material, `scripts/dvc_known_deformation.py`
measures the DVC error on that material's texture: it deforms the scan by
known fields, adds independent noise to both copies and compares the
measured with the imposed field. Tests: sub-voxel shifts 0-0.5 voxel with and
without the Gauss-Newton refinement, a general translation, uniform
compression along Z (0.5, 1, 2%) and tension along X (1%), a smooth random
field, and block sizes 16, 24 and 32. Systematic error is the mean error
and random error its standard deviation, for displacement and strain.

```
python scripts/dvc_known_deformation.py \
    --scan dvc-data/tiff_files/Neutron_Concrete_bin8.tif --voxel-um 97 \
    --cylinder 80 16 --z 12:176 --out output/dvc_validation/concrete_bin8_noise2
```

`--cylinder R_OUT R_IN` and `--z` restrict the scoring to the material (here
the hollow concrete cylinder of the spam / DVC Challenge neutron dataset,
Yehya et al. 2018); `--noise` sets the added noise (default 2% of the grey
range); `--equalise` evens out brightness and contrast first. Output:
`results.json`, `results.csv`, `fig_dvc_validation.png`.

The imposed field is applied by backward warping, so the displacement the
DVC should find at a reference point is solved for exactly
(`dvc_workflow.reference_displacement`); a uniform strain e then reads as
e / (1 - e). Contrast that changes across a scan biases block matching
towards the brighter side: on the neutron concrete scan, whose contrast rises
towards the outer edge, in-plane strain was over-estimated by 3.5% without
equalisation and by under 0.5% with it. The DVC page has the same option
("Even out brightness", on by default).
About 20 minutes for the full set on a 200 x 200 x 188 volume.

## Comparing the generator with other methods

`scripts/compare_generators.py` scores the generator against blobs
(level-cut Gaussian field), spinodoid, gyroid and Voronoi rod and plate
structures, using real micro-CT as the reference. Every method is matched to
each real cube on BV/TV and mean Tb.Th and judged on everything else: Tb.Sp,
Tb.N, BS/BV, Conn.D, DA, two-point correlation and micro-FE apparent
modulus along two axes (nine measures). SMI is reported but not scored, because
it does not separate plates from rods in trabecular bone (Salmon et al. 2015). Real cubes from other specimens are the floor to
beat. Cubes containing solid or very bright regions (cortex, cement) are
screened out automatically.

```
python scripts/compare_generators.py cubes --scans data/real/VOI*/*/*Scan1.dcm --voxel-um 39
python scripts/compare_generators.py calibrate
python scripts/compare_generators.py run --workers 2 --worker 0 &
python scripts/compare_generators.py run --workers 2 --worker 1
python scripts/compare_generators.py report --publish
```

Reading DICOM needs `pydicom`. Each step can be resumed. With FE, a 96³ cube
takes about 40-110 s, so the full run (44 real cubes, 9 methods) is about four
hours on two cores; `--no-fe` skips the FE. Output in
`output/generator_comparison/`: `summary.json`, `metrics.csv` and five
figures, including `fig_overview.png`, a one-slide summary (example slices,
ranking, stiffness anisotropy). The real cubes are also kept bit-packed in
`real_cubes_packed.npz`, so `report` works without re-cutting the scans. `--publish` also copies the summary to
`assets/generator_benchmark.json`, which the generator page shows under
"How this generator compares with other methods".

`perforation` and `smoothing` (sidebar: "Perforation", "Surface smoothing")
punch holes in the walls with a second, coarser random field and round the
surfaces. On top of the vertebral settings, perforation 0.15 with smoothing
0.8 (method `ours_perf15`) came closest to the real cubes overall (mean
|SMD| 1.20 against 1.58 without perforation and 1.46 with perforation 0.3):
Conn.D 6.3 against 3.4 /mm³ (real 7.7), DA 0.47 (real 0.47), anisotropy
|SMD| 0.39. The cost is stiffness: axial apparent modulus 14% below real,
against 5% without perforation. The generator page has a preset for each
("Vertebral, matched" when stiffness matters most, "Vertebral, perforated"
for the closest architecture).

`scripts/generator_imaging_check.py` tests where the remaining BS/BV gap
comes from: it passes matched synthetic cubes through simulated micro-CT,
smoothing and re-segmentation, as the real cubes were. On 11 cubes this
brought BS/BV from 15.9 to 14.5 /mm (real 14.2), and Tb.Sp, Conn.D and SMI
close to real, while Tb.Th rose by about 10%: most of the surface gap is an
imaging effect rather than a fault of the generator. BS/BV stays about 13%
higher than real in every version: the real cubes were segmented from
smoothed greyscale scans and have smoother surfaces.

The benchmark method `ours_perf15_img` instead calibrates the generator on
Tb.Th measured after imaging. That made the match worse (mean |SMD| 2.83
against 1.20): the thinner structure breaks up under noise and Conn.D
doubles. The perforated preset stays the default.

The generator takes `aniso_ratio` (sidebar: "Anisotropy ratio (Z)"), which
stretches the Gaussian field along Z. Against the real vertebral cubes,
`aniso_ratio=2.0` with `close_iters=1` matched the degree of anisotropy and
the axial/transverse stiffness ratio; the "Vertebral, matched to real
micro-CT" preset on the generator page loads those settings.

## Analyses for the paper

These scripts reproduce the results in the paper. Each writes
`results.json` and a figure to the folder given by `--out`.

```
# DVC precision on repeated, unloaded scans (zero-strain test)
python scripts/dvc_zero_strain.py --pairs "data/real/VOI*/specimen0*/*Scan1.dcm" \
    --voxel-um 39 --blocks 16 24 32 48 --out output/dvc_zero_strain --resume

# End-to-end case study: DICOM -> segment -> morphometrics -> matched
# synthetic -> micro-FE -> FE deformation applied to the repeat scan -> DVC
# against FE -> reduced, encoded export, with the time of each step
python scripts/end_to_end_case.py --scan1 data/real/VOI4/specimen01/Specimen1_VOI4_Scan1.dcm \
    --scan2 data/real/VOI4/specimen01/Specimen1_VOI4_Scan2.dcm --voxel-um 39 \
    --region 192 96 96 --origin 96 28 28 --out output/case_study

# Dimension reduction at script scale (PCA against UMAP, strain maps, inverse)
python scripts/bridge_analysis.py --n 100 --out output/bridge_analysis

# Run time against volume size (add --no-fe for large volumes on a laptop)
python scripts/runtime_scaling.py --sides 64 96 128 --out output/runtime_scaling
```

Voxel micro-FE at 128^3 needs more than 6 GB of memory; on a laptop use
`--no-fe` for 128^3 and above, or run on a workstation or cluster.

## Self-check

The home page has "Check that this installation computes correctly": eight
known-answer cases (micro-FE on a solid block, two materials in series,
torsion and a tetrahedral column; DVC on a known shift and a known strain;
the thickness of a plate; the generator's BV/TV target) in a few seconds.
The code is `trabecular/selfcheck.py`; the full test suite has many more.

## Feedback

Every page has a "Send feedback" form in the sidebar (rating, task, comment,
optional e-mail with consent). Read it with
`python scripts/usage_tracking.py --days 30 --feedback`. Switch the form off
with `TRABECULAR_FEEDBACK=off`.

## Usage log

The app keeps an anonymous usage log in `data/usage/usage.db` (see
`PRIVACY.md`). Summary: `python scripts/usage_tracking.py --days 30`, or in
the app: set `TRABECULAR_ADMIN_PASSWORD` (or `admin_password` in
`.streamlit/secrets.toml`) and an owner-only **Usage summary** page appears
(visits per day, pages, actions, feedback with CSV download).
Switch it off with `TRABECULAR_TRACKING=off`.

## Access, landing page, large scans

- Set `TRABECULAR_PASSWORD` (or `password` in `.streamlit/secrets.toml`) to
  ask visitors for a shared password.
- For a server that several people share, set `TRABECULAR_FE_MAX_VOXELS`
  (for example `310000`) to refuse larger micro-FE models,
  `TRABECULAR_FE_ONE_AT_A_TIME=1` to run one model at a time, and
  `TRABECULAR_NOTICE` to show a message beside the uploads.
- `docs/index.html` is a landing page for GitHub Pages; set the app and
  repository links at the bottom of the file before publishing.
- `viewer_service/` is a separate service for full-size scans (chunked
  upload, multi-resolution OME-Zarr, Neuroglancer); see its README. Set
  `TRABECULAR_VIEWER_URL` to its public address (and `TRABECULAR_VIEWER_API`
  if the app reaches it at a different, internal address). The data loader
  then offers "Open at full resolution", which sends the scan as uploaded,
  and the 3D viewer links to the service.
- The in-app WebGL viewer goes up to 256 voxels a side (the Detail slider).
- `validation/bonej_comparison/` sets up a Tb.Th comparison with BoneJ.

## Docker

```
docker build -t trabecular-app .
docker run -d -p 8501:8501 -v trabecular-usage:/app/data/usage trabecular-app
```

## Tests

```
pip install pytest
pytest
```

The same tests run on every push through `.github/workflows/tests.yml`.
`tests/test_pages.py` loads every page headlessly.

## Data used in the paper

The segmented bone cubes and the saved results behind the paper are archived
separately on Zenodo; the DOI is given in the paper's Data availability
statement. The original scans are openly available from:

- Vertebral micro-CT with repeated scans (porcine, 39 µm): Palanca, Tozzi,
  Cristofolini and Dall'Ara (2016), figshare, doi:10.6084/m9.figshare.4308926.
  Put the DICOM files in `data/real/VOI1/specimen0N/` and `data/real/VOI4/specimen0N/`.
- Loaded porcine vertebrae with BoneDVC and micro-FE results: Dall'Ara and
  Palanca (2021), ORDA, doi:10.15131/shef.data.16732441. Put them in
  `data/porcine_vertebra/` and run `scripts/prepare_porcine.py`.
- Concrete neutron tomography: spam datasets (Yehya et al. 2018).
- D²IM porcine vertebra data (optional D²IM page, not used in the paper's analyses):
  Soar et al. (2024), figshare, doi:10.6084/m9.figshare.25404220.

## Layout

```
app.py              router (start here)
home_v1.py          home page
pages/              the individual pages (3b_dvc.py: DVC)
trabecular/         importable package (generator, FE, DVC, alignment)
fe_coupling/        generator and FE solvers used by the pages
scripts/            shared UI style, usage log, and the analysis scripts of the paper
validation/         BoneJ comparison (masks, values and scripts)
viewer_service/     optional service for full-size scans
assets/             WebGL volume renderer
tests/              pytest suite
```
