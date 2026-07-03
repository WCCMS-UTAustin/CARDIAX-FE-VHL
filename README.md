# CARDIAX-FE-VHL (Archival)

This repository contains the finite element inverse-solve code used to generate the traditional-FE VHL results in CARDIAX: A JAX-based platform for Rapid Cardiac Finite Element Simulations, preprinted [here](https://engrxiv.org/preprint/view/4923). These results were generated in Spring of 2025.

![alt text](img/VHL_beat.png)

## Status
Archival only — not maintained, not guaranteed to run. The primary focus has been on the capability of the CARDIAX platform for heart modeling and integration with machine learning. Thus, one can check the following repos for up-to-date examples of the code on a large range of problems.

Primary development, CARDIAX: https://github.com/WCCMS-UTAustin/CARDIAX

SciML capability integrated with CARDIAX, NNFE: https://github.com/BenThomas324/NNFE

## What's here
- `inv_prob.py` — inverse solve driver (fits TCa to match PV loop volume targets)
- `PV_setup.py` — VHL problem definition, material model, boundary conditions
- `utils.py` — mesh/surface processing, volume calculation, post-processing
- `slice_plot.py` — visualization of solution fields on LV slice
- `paths.py` — file path config
- `test.py` — Speed benchmark of CARDIAX
- Mesh files, input data, and resulting solution fields.

## Environment
No frozen environment/container exists for this run. Dependencies drifted over the ~1 year this sat pre-submission. Not reconstructable with confidence — treat this as a record of what was run, not a runnable package.