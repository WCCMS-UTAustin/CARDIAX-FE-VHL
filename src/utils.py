

import numpy as onp
import jax.numpy as np
import jax
import meshio
from paths import *
import pyvista as pv

from cardiax.fe import FiniteElement
from cardiax.post_process import get_F, get_E, get_T

### Precompute things needed for volume calcs

def fill_hole(surface, edge_mask):
    surrounding = surface.points[edge_mask]
    centroid = surrounding.mean(axis=0)
    surface.points = onp.append(surface.points, centroid[None, :], axis=0)
    X = surrounding - centroid
    U, S, Vh = onp.linalg.svd(X.T @ X, full_matrices=False)
    e1, e2, e3 = Vh[:, 0], Vh[:, 1], Vh[:, 2]
    # Get plane that is flattest to edge points
    plane2 = pv.Plane(center=centroid, direction=e3, i_size=15, j_size=15)
    # Determine angles that points have on the plane
    thetas = onp.arctan2(X @ e2, X @ e1)
    order = onp.argsort(thetas)
    # Create faces from centroid
    faces = onp.zeros((len(order), 4), dtype=onp.int32)
    faces[:, 0] = 3
    faces[:, 3] = len(surface.points) - 1
    faces[:, 1] = edge_mask[order]
    faces[:, 2] = onp.roll(edge_mask[order], -1)
    # Add faces to mesh
    surface.cells = onp.append(surface.cells, faces)

    for p in surface.point_data:
        if p == "vtkOriginalPointIds":
            surface.point_data[p] = onp.append(surface.point_data[p], len(surface.points) - 1)
        else:
            surface.point_data[p] = onp.append(surface.point_data[p], 0.)
    
    surface.cell_data["cell_ids"] = onp.arange(len(surface.cells.reshape(-1, 4)))

    num_cells = surface.cells.reshape(-1, 4).shape[0]
    celltypes = onp.append(surface.celltypes, 5*onp.ones((num_cells - len(surface.celltypes))))
    shell = pv.UnstructuredGrid(surface.cells, celltypes, surface.points)
    for p in surface.point_data:
        shell.point_data[p] = surface.point_data[p]
    for c in surface.cell_data:
        shell.cell_data[c] = surface.cell_data[c]

    return shell

def get_surface():

    # Read in tet4mesh
    mesh = meshio.read(tet4_mesh_path)
    # fe = FiniteElement(mesh, 3, 3, "tetra", 1)

    # Use pyvista to get surface and clip mesh
    pvmesh = pv.from_meshio(mesh)
    surface = pv.DataSetFilters.extract_surface(pvmesh)
    LV_points = surface.point_data["LVendo_nodes"].astype(bool)
    surface.remove_points(onp.logical_not(LV_points), mode="any", inplace=True)
    plane_origin = np.array([2.0158809596672365, 0.9968906688564043, -0.710392831076248])
    plane_normal = np.array([0.7900474377776858, 0.1800574835412315, 0.5860071234052645])
    plane = pv.Plane(center=plane_origin, direction=plane_normal,
                    i_size=15, j_size=15)
    surface = surface.clip_surface(plane, invert=True, crinkle=True)
    surface.point_data["vtkOriginalPointIds"] = onp.arange(len(surface.points))
    edges = pv.DataSetFilters.extract_feature_edges(surface,
                        non_manifold_edges=False,
                        feature_edges=False,
                        manifold_edges=False)
    conn = edges.connectivity() # Use cell data for regions

    # ring_mask = onp.argwhere(surface.point_data["LVedge1_nodes"].astype(bool))[:, 0]
    lines = conn.lines.reshape(-1, 3)[:, 1:]
    for i in range(conn["RegionId"].max() + 1):
        pt_set = lines[conn["RegionId"] == i]
        pt_mask = np.unique(pt_set)
        surface = fill_hole(surface, conn["vtkOriginalPointIds"][pt_mask])
        pt_data = onp.zeros_like(surface.point_data["vtkOriginalPointIds"])
        pt_data[pt_mask] = 1
        surface.point_data[f"Region{i}"] = pt_data

    normals = pv.PolyData(surface.points, surface.cells).compute_normals()
    surface.cell_data["normals"] = normals.cell_data["Normals"]

    return surface

def simplex_volume(nodes):

    anchor = nodes[-1]
    v1 = anchor - nodes[0]
    v2 = anchor - nodes[1]
    v3 = anchor - nodes[2]

    V = np.array([v1, v2, v3])

    return 1/6 * np.linalg.det(V)

def calc_volume(shell, sol):
    # Create averaged solution for two openings and append to
    # surface solutions
    new_val0 = sol[shell.point_data["Region0"][:len(sol)].astype(bool)].mean(axis=0)
    new_val1 = sol[shell.point_data["Region1"][:len(sol)].astype(bool)].mean(axis=0)
    new_sols = np.vstack((new_val0[None, :],
                         new_val1[None, :],
                         np.zeros((1, 3))))
    sol = np.append(sol, new_sols, axis=0)

    new_points = sol + np.append(shell.points, np.zeros((1, 3)), axis=0)

    # Create simplex from mesh
    cells = shell.cells.reshape(-1, 4)[:, 1:]
    anchors = len(shell.points) * np.ones((len(cells), 1))
    tetras = np.append(cells, anchors, axis=1)

    simplex_stack = np.take(new_points, tetras.astype(int), axis=0)
    # Add solution to specified points
    v_simplex_volume = jax.vmap(simplex_volume)
    volume = v_simplex_volume(simplex_stack).sum()
    return volume

def plot_shell(shell, sol, filename):
    sol = sol.reshape(-1, 3)
    new_val0 = sol[shell.point_data["Region0"][:len(sol)].astype(bool)].mean(axis=0)
    new_val1 = sol[shell.point_data["Region1"][:len(sol)].astype(bool)].mean(axis=0)
    new_sols = np.vstack((new_val0[None, :], new_val1[None, :]))
    sol = np.append(sol, new_sols, axis=0)
    new_points = sol + shell.points
    new_shell = meshio.Mesh(points=new_points, cells={"triangle": shell.cells.reshape(-1, 4)[:, 1:]})
    new_shell.write(filename)
    return

def save_problem(problem, sol, filename):
    # Create temporary mesh, calc stress and strains, and save
    ele_type = problem.fes[0].ele_type
    temp_mesh = meshio.Mesh(problem.mesh[0].points, cells= [(ele_type, problem.mesh[0].cells_dict[ele_type].astype(onp.int32))])
    temp_mesh.point_data["sol"] = onp.array(sol.reshape(-1, problem.dim[0]))
    temp_mesh.cell_data["fiber"] = onp.array(problem.mesh[0].cell_data["fiber"])
    temp_mesh.write(filename)
    return

def post_process_Ef(problem, sol, filename):
    # Compute E after sim
    mesh = meshio.read(filename)
    sol = mesh.point_data["sol"]
    fibers = mesh.cell_data["fiber"][0][:, 0, :]
    F = get_F(problem.fes[0], sol).mean(axis=1)
    E = get_E(problem.fes[0], sol).mean(axis=1)
    f = np.einsum('nij,nj->ni', F, fibers)
    vals = np.einsum('ni,nij,nj->n', f, E, f)
    return vals

def post_process_F(problem, sol, filename):
    # Compute F after sim
    mesh = meshio.read(filename)
    sol = mesh.point_data["sol"]
    F = get_F(problem.fes[0], sol)
    return F.mean(axis=1)

def post_process_J(problem, sol, filename):
    # Compute J after sim
    mesh = meshio.read(filename)
    sol = mesh.point_data["sol"]
    F = get_F(problem.fes[0], sol)
    J = np.linalg.det(F)
    return J.mean(axis=1)

def post_process_Tf(problem, sol, filename):
    # Compute T after sim
    mesh = meshio.read(filename)
    sol = mesh.point_data["sol"]
    fibers = mesh.cell_data["fiber"][0][:, 0, :]    
    F = get_F(problem.fes[0], sol).mean(axis=1)
    T = get_T(problem.fes[0], sol).mean(axis=1)
    f = np.einsum('nij,nj->ni', F, fibers)
    vals = np.einsum('ni,nij,nj->n', f, T, f)
    return vals
