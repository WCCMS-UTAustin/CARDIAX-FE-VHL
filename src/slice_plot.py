
import numpy as np
import meshio
import pyvista as pv
import glob
from pathlib import Path
from PV_setup import VHL_PV_setup
from utils import *

pv.start_xvfb()
pv.OFF_SCREEN = True

problems = ["comp"]#, "api_comp"]
dirname = Path("../results/")
scalar = "J" # "T", "E"
frame_idx = 0

pl = pv.Plotter(shape=(1, len(problems)))
for i, prob in enumerate(problems):

    results_dir = dirname / prob / "PV_loop/*.vtu"
    fnames = sorted(glob.glob(str(results_dir.resolve())))
    mesh = meshio.read(fnames[frame_idx])
    pvmesh = pv.from_meshio(mesh)

    problem, internal_vars, internal_vars_surfaces, create_TCa_field = VHL_PV_setup(prob)
    if scalar == "J":
        field = post_process_J(problem, internal_vars[0], fnames[frame_idx])
    elif scalar == "T":
        field = post_process_Tf(problem, internal_vars[0], fnames[frame_idx])
    elif scalar == "E":
        field = post_process_Ef(problem, internal_vars[0], fnames[frame_idx])

    pvmesh.cell_data[scalar] = field
    plane = pv.Plane(center=(0.4, 0., 0), direction=(-1, 0, 0),
                     i_size=15, j_size=15)

    clipped = pvmesh.clip_surface(plane, invert=False)
    p95 = np.percentile(field, 95)
    p5 = np.percentile(field, 5)

    pl.subplot(0, i)
    pl.add_title(prob)
    pl.add_mesh(clipped, scalars=scalar, cmap="jet", clim=[p5, p95], show_scalar_bar=True)
    pl.camera_position = [1, 0, .1]
    pl.add_axes()
pl.screenshot(dirname / prob / f"figures/{scalar}_slice.png")