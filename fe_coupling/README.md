# FE Coupling Module

Mechanically-aware generator coupling with micro-FE solver.

## Scripts
- step3_generator_fe_coupling.py -- bone generator, calibration and voxel FE solver
- techmesh_solver.py -- re-exports the tetrahedral solver in trabecular/fe/solver.py
- linear_solve.py -- preconditioned solver for large systems
- bonej_measurements.py -- morphometrics following BoneJ's definitions

## Setup
python -m venv femenv
femenv\Scripts\activate
pip install scikit-fem numpy scipy matplotlib
