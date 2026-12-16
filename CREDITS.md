# What BRIDGE contributes and what it builds on

BRIDGE is the work of Isabella Florez, Ahmed Farhat, James Le Houx, Edoardo
Altamura and Gianluca Tozzi, led from the University of Greenwich. It is
released under the MIT licence (see `LICENSE`). The licence covers the code written for
BRIDGE. It does not cover the published methods the code implements, the
libraries it depends on, the external codes it is compared with, or the
datasets, which stay the work of their authors under their own terms.

This file separates the four. The references are listed at the end. If you
use BRIDGE, please cite the BRIDGE paper and also the original work behind
any method or dataset you rely on.

## 1 Written for BRIDGE

These parts are new and were designed and written for BRIDGE.

- **The calibrated synthetic bone generator** (`trabecular/generator.py`,
  `fe_coupling/step3_generator_fe_coupling.py`). It builds on level cuts of
  Gaussian random fields, a long-standing model of two-phase materials
  (Teubner, 1991; Torquato, 2002; He et al., 2024). What BRIDGE adds is
  calibration to a target BV/TV and mean trabecular thickness, axial
  anisotropy, perforation, and the two presets (the matched preset and the
  perforated preset).
- **The micro-FE workflows** (`trabecular/fe/`, `fe_coupling/techmesh_solver.py`,
  `fe_coupling/linear_solve.py`): voxel and tetrahedral meshing of the bone,
  boundary conditions, apparent stiffness, and displacement and strain fields.
  Finite-element assembly uses scikit-fem and the linear solver uses PyAMG
  (Section 3).
- **The local DVC** (`trabecular/dvc.py`, `trabecular/dvc_workflow.py`). The
  pipeline is ours. It combines published steps: upsampled phase correlation
  for the starting displacement (Guizar-Sicairos, Thurman and Fienup, 2008, as
  implemented in scikit-image), Gauss–Newton refinement of each sub-volume,
  and the normalised median test for outliers (Westerweel and Scarano, 2005).
- **The validation workflows**: imposed known deformations, deformations taken
  from micro-FE, the zero-strain test on repeated scans, the generator
  benchmark (`trabecular/generator_comparison.py`,
  `scripts/compare_generators.py`), the self-check (`trabecular/selfcheck.py`)
  and the test suite (`tests/`).
- **The quantum bridge** (`trabecular/bridge.py`, `trabecular/datasets.py`,
  `trabecular/export.py`): building labelled datasets from synthetic bone,
  scans and strain maps, reducing them, encoding them, the export with its
  manifest, and the reverse path from reduced data back to an image. The
  reduction and encoding methods themselves are standard and are not ours:
  PCA (Jolliffe and Cadima, 2016), UMAP (McInnes, Healy and Melville, 2018),
  t-SNE (van der Maaten and Hinton, 2008), angle encoding, and amplitude
  encoding with state preparation as in Möttönen et al. (2005).
- **The application**: the Streamlit pages, the 3D strain viewer, the usage
  log, the large-volume viewer service (`viewer_service/`), and the analysis
  and figure scripts of the paper (`scripts/`).

## 2 Published methods that BRIDGE re-implements

The code for these is ours, but the methods are not. Each follows the
published algorithm and, for the morphometrics, the definitions used in BoneJ
(Doube et al., 2010; Domander, Felder and Doube, 2021), against which it is
checked.

- Segmentation by Otsu's threshold (Otsu, 1979).
- Trabecular thickness and separation by local thickness (Hildebrand and
  Rüegsegger, 1997a), with the surface correction of Dougherty and Kunzelmann
  (2007).
- Connectivity density from the Euler characteristic, corrected for
  trabeculae cut by the region's faces (Odgaard and Gundersen, 1993).
- Degree of anisotropy from the mean-intercept-length fabric tensor (Harrigan
  and Mann, 1984; Moreno, Borga and Smedby, 2014).
- Structure model index (Hildebrand and Rüegsegger, 1997b). It is reported but
  not used to score generators, because it does not separate plates from rods
  in trabecular bone (Salmon et al., 2015).
- Bone surface on a marching-cubes surface (Lorensen and Cline, 1987).
- The comparison generators in the benchmark: the level-cut field "blobs" as
  in PoreSpy (Gostick et al., 2019), spinodoid structures (Kumar et al., 2020),
  gyroid lattices (Al-Ketan and Abu Al-Rub, 2019) and Voronoi rod and plate
  lattices (Gibson and Ashby, 1997).

## 3 Software that BRIDGE uses

BRIDGE depends on these open libraries and does not include their code:
Streamlit; NumPy; SciPy (Virtanen et al., 2020); scikit-image (van der Walt et
al., 2014); scikit-fem (Gustafsson and McBain, 2020); PyAMG (Bell et al., 2023);
scikit-learn; umap-learn; SimpleITK; pydicom; nibabel; tifffile; imageio;
Pillow; Plotly; Matplotlib; and psutil. The export includes loader examples
for Qiskit (Sahin et al., 2025) and PennyLane (Bergholm et al., 2018), which
are not dependencies. The large-volume viewer service opens scans in
Neuroglancer. The versions used are pinned in `requirements.txt`.

## 4 Codes and results BRIDGE is compared with

These are not part of BRIDGE. They were run, or their published results were
used, only to check BRIDGE.

- BoneJ and BoneJ2 in Fiji (Doube et al., 2010; Domander, Felder and Doube,
  2021; Schindelin et al., 2012), for the morphometrics.
- spam (Stamati et al., 2020), for DVC on the same scans.
- BoneDVC and micro-FE results for loaded porcine vertebrae published by
  Palanca, Oliviero and Dall'Ara (2022), from the dataset of Dall'Ara and
  Palanca (2021).

## 5 Datasets

None of the datasets is ours, and none is included in this repository; the
demo specimen of the app is generated synthetically. The scans used in the paper
can be downloaded from their sources (see "Data used in
the paper" in `README.md`).

- Porcine vertebrae scanned twice without load: Palanca et al. (2016),
  figshare, doi:10.6084/m9.figshare.4308926.
- Loaded porcine vertebrae with BoneDVC and micro-FE results: Dall'Ara and
  Palanca (2021), ORDA, doi:10.15131/shef.data.16732441.
- Concrete neutron tomography: the spam datasets of Yehya et al. (2018).
- Porcine vertebra data of the D²IM project: Soar et al. (2024), figshare,
  doi:10.6084/m9.figshare.25404220. Not distributed with BRIDGE; the optional
  D²IM page reads it from `data/strain/processed/` once downloaded.
- Trabecular bone micro-CT samples that the Data loader can fetch on request
  ("Zenodo Dataset" option): Kroker et al. (2024), Zenodo,
  doi:10.5281/zenodo.11061947, CC BY 4.0. Downloaded from Zenodo by the user
  when chosen; not used in the paper.

## References

Al-Ketan, O. and Abu Al-Rub, R.K. (2019) 'Multifunctional mechanical
metamaterials based on triply periodic minimal surface lattices', *Advanced
Engineering Materials*, 21(10), 1900524.

Bell, N. et al. (2023) 'PyAMG: algebraic multigrid solvers in Python', *Journal
of Open Source Software*.

Bergholm, V. et al. (2018) 'PennyLane: automatic differentiation of hybrid
quantum-classical computations', arXiv preprint.

Dall'Ara, E. and Palanca, M. (2021) Data for paper "MicroFE models of porcine
vertebrae with induced bone focal lesions". Dataset, The University of
Sheffield. doi:10.15131/shef.data.16732441.

Domander, R., Felder, A.A. and Doube, M. (2021) 'BoneJ2: refactoring
established research software', *Wellcome Open Research*.

Doube, M. et al. (2010) 'BoneJ: free and extensible bone image analysis in
ImageJ', *Bone*.

Dougherty, R. and Kunzelmann, K.-H. (2007) 'Computing local thickness of 3D
structures with ImageJ', *Microscopy and Microanalysis*.

Gibson, L.J. and Ashby, M.F. (1997) *Cellular solids: structure and
properties*. 2nd edn. Cambridge: Cambridge University Press.

Gostick, J.T. et al. (2019) 'PoreSpy: a Python toolkit for quantitative analysis
of porous media images', *Journal of Open Source Software*.

Guizar-Sicairos, M., Thurman, S.T. and Fienup, J.R. (2008) 'Efficient subpixel
image registration algorithms', *Optics Letters*, 33(2), pp. 156–158.

Gustafsson, T. and McBain, G.D. (2020) 'scikit-fem: a Python package for finite
element assembly', *Journal of Open Source Software*.

Harrigan, T. and Mann, R. (1984) 'Characterization of microstructural
anisotropy in orthotropic materials using a second rank tensor', *Journal of
Materials Science*.

He, L. et al. (2024) 'Gaussian random field-based characterization and
reconstruction of cancellous bone microstructure', *Journal of the Mechanical
Behavior of Biomedical Materials*, 152, 106443.

Hildebrand, T. and Rüegsegger, P. (1997a) 'A new method for the
model-independent assessment of thickness in three-dimensional images',
*Journal of Microscopy*.

Hildebrand, T. and Rüegsegger, P. (1997b) 'Quantification of bone
microarchitecture with the structure model index', *Computer Methods in
Biomechanics and Biomedical Engineering*.

Jolliffe, I.T. and Cadima, J. (2016) 'Principal component analysis: a review
and recent developments', *Philosophical Transactions of the Royal Society A*.

Kumar, S. et al. (2020) 'Inverse-designed spinodoid metamaterials', *npj
Computational Materials*.

Lorensen, W.E. and Cline, H.E. (1987) 'Marching cubes: a high resolution 3D
surface construction algorithm', *ACM SIGGRAPH Computer Graphics*.

McInnes, L., Healy, J. and Melville, J. (2018) 'UMAP: uniform manifold
approximation and projection for dimension reduction', arXiv preprint.

Moreno, R., Borga, M. and Smedby, Ö. (2014) 'Techniques for computing fabric
tensors: a review', in *Visualization and Processing of Tensors and Higher
Order Descriptors for Multi-Valued Data*. Berlin, Heidelberg: Springer,
pp. 271–292.

Möttönen, M. et al. (2005) 'Transformation of quantum states using uniformly
controlled rotations', *Quantum Information and Computation*, 5(6),
pp. 467–473.

Odgaard, A. and Gundersen, H. (1993) 'Quantification of connectivity in
cancellous bone, with special emphasis on 3-D reconstructions', *Bone*.

Otsu, N. (1979) 'A threshold selection method from gray-level histograms',
*IEEE Transactions on Systems, Man, and Cybernetics*.

Palanca, M. et al. (2016) 'Digital volume correlation can be used to estimate
local strains in natural and augmented vertebrae: an organ-level study',
*Journal of Biomechanics*, 49(16), pp. 3882–3890. Data: figshare,
doi:10.6084/m9.figshare.4308926.

Palanca, M., Oliviero, S. and Dall'Ara, E. (2022) 'MicroFE models of porcine
vertebrae with induced bone focal lesions: validation of predicted
displacements with digital volume correlation', *Journal of the Mechanical
Behavior of Biomedical Materials*.

Sahin, M.E. et al. (2025) 'Qiskit machine learning: an open-source library for
quantum machine learning tasks at scale', arXiv preprint.

Salmon, P.L. et al. (2015) 'Structure model index does not measure rods and
plates in trabecular bone', *Frontiers in Endocrinology*.

Schindelin, J. et al. (2012) 'Fiji: an open-source platform for
biological-image analysis', *Nature Methods*.

Soar, P. et al. (2024) 'Data-driven image mechanics (D2IM): a deep learning
approach to predict displacement and strain fields from undeformed X-ray
tomography images', *Extreme Mechanics Letters*.

Stamati, O. et al. (2020) 'spam: software for practical analysis of materials',
*Journal of Open Source Software*.

Teubner, M. (1991) 'Level surfaces of Gaussian random fields and
microemulsions', *Europhysics Letters*, 14(5), pp. 403–408.

Torquato, S. (2002) *Random heterogeneous materials: microstructure and
macroscopic properties*. New York: Springer.

van der Maaten, L. and Hinton, G. (2008) 'Visualizing data using t-SNE',
*Journal of Machine Learning Research*.

van der Walt, S. et al. (2014) 'scikit-image: image processing in Python',
*PeerJ*.

Virtanen, P. et al. (2020) 'SciPy 1.0: fundamental algorithms for scientific
computing in Python', *Nature Methods*.

Westerweel, J. and Scarano, F. (2005) 'Universal outlier detection for PIV
data', *Experiments in Fluids*, 39(6), pp. 1096–1100.

Yehya, M. et al. (2018) 'Fluid-flow measurements in low permeability media with
high pressure gradients using neutron imaging', *Nuclear Instruments and
Methods in Physics Research A*, 890, pp. 35–42.
