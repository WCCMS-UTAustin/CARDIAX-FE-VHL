
import jax
import jax.numpy as np
import numpy as onp
import time
import os

from cardiax.generate_mesh import box_mesh
from cardiax.problem import Problem
from cardiax.fe import FiniteElement
from cardiax.solver import Newton_Solver

class Hyperelasticity(Problem):

    def get_tensor_map(self):

        def psi(F):
            E = 10.
            nu = 0.3
            mu = E / (2. * (1. + nu))
            kappa = E / (3. * (1. - 2. * nu))
            J = np.linalg.det(F)
            Jinv = 1/(np.cbrt(J**2))
            I1 = np.trace(F.T @ F)
            energy = (mu / 2.) * (Jinv * I1 - 3.) + (kappa / 2.) * (J - 1.)**2.
            return energy
        
        P_fn = jax.grad(psi)

        def first_PK_stress(u_grad):
            F = u_grad + np.eye(self.dim[0])
            P_psi = P_fn(F)
            return P_psi

        return first_PK_stress

    def get_surface_maps(self):

        def traction(u, u_grad, x, tract):
            return np.array([0, 0, tract[0]])

        return [traction]


inverse_problem = False

Lx, Ly, Lz = 1., 1., 1.
ele_type = 'hexahedron'

jit_times = []
run_times = []
inverse_jit = []
inverse_times = []
diffs = []
sizes = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]
dofs = []
for size in sizes:
    mesh = box_mesh(Nx=size, Ny=size, Nz=size, Lx=Lx, Ly=Ly, Lz=Lz,
                    data_dir="", ele_type=ele_type)

    fe = FiniteElement(mesh, vec = 3, dim = 3, ele_type = ele_type, gauss_order = 1)

    def bottom(point):
        return np.isclose(point[2], 0., atol=1e-5)

    def top(point):
        return np.isclose(point[2], Lz, atol=1e-5)

    def zero_bc(point):
        return 0.

    bc_left = [[bottom]*3, [0, 1, 2], [zero_bc]*3]
    dirichlet_bc_info = [[bc_left]]
    location_fns = [[top]]
        
    # Set true values for stiffness
    problem = Hyperelasticity(fe, dirichlet_bc_info=dirichlet_bc_info, location_fns=location_fns)

    top_normals = problem.fes[0].get_surface_normals(top)
    tracts = np.ones_like(top_normals)[:, :, :1]

    problem.internal_vars_surfaces = [[tracts]]

    # Determine the true displacement solution
    solver = Newton_Solver(problem, np.zeros((problem.num_total_dofs_all_vars)))
    traction = 2.e0
    steps = 10

    sol_zeros = np.zeros((problem.num_total_dofs_all_vars))
    solver.initial_guess = sol_zeros
    tract_val = traction
    problem.internal_vars_surfaces = [[[tract_val * np.ones_like(top_normals)[:, :, :1]]]]
    toc = time.time()
    sol_true, info = solver.solve(1e-6, 50)
    assert info[0]
    jitted_solve = time.time() - toc

    sol_zeros = np.zeros((problem.num_total_dofs_all_vars))
    solver.initial_guess = sol_zeros
    tract_val = traction
    problem.internal_vars_surfaces = [[[tract_val * np.ones_like(top_normals)[:, :, :1]]]]
    toc = time.time()
    sol_true, info = solver.solve(1e-6, 50)
    assert info[0]
    regular_solve = time.time() - toc

    if inverse_problem:
        # Wrap prediction to perform adjoint
        fwd_pred = solver.ad_wrapper()

        # Create error function for inverse problem
        def error(sol):
            return np.linalg.norm(sol - sol_true)

        def composed(E):
            sol = fwd_pred(E)
            return error(sol), sol

        val_grad = jax.value_and_grad(composed, has_aux=True)

        print("################")
        print("Starting inverse problem")
        print("################")
        toc = time.time()
        E_val = 60 # prediction of value
        E_guess = E_val * np.ones((len(problem.mesh[0].points), 1))

        toc = time.time()
        vals = val_grad(E_guess)
        adjoint_jitted = time.time() - toc

        toc = time.time()
        loss, tol = 1e3, 1e-2
        sol = np.zeros_like(problem.mesh[0].points)
        while loss > tol: # Inverse solve loop
            solver.initial_guess = sol
            E_guess = E_val * np.ones((len(problem.mesh[0].points), 1))
            vals = val_grad(E_guess)
            loss = vals[0][0]
            sol = vals[0][1]
            grad = vals[1].sum()
            print("################")
            print(f"Loss = {loss}")
            print(f"E: {E_val}")
            print("################")

            # Random guess of L for Newton
            E_val = E_val - loss/grad
            # Clip to speed up solve time without care for regularizing
            E_val = np.clip(E_val, 50, 100)

        inverse_time = time.time() - toc

    else:
        adjoint_jitted = 0.
        diff = 0.
        inverse_time = 0.

    inverse_times.append(inverse_time)
    dofs.append(problem.num_total_dofs_all_vars)
    jit_times.append(jitted_solve)
    run_times.append(regular_solve)
    inverse_jit.append(adjoint_jitted)
    diffs.append(diff)

# mat = np.array([sizes, dofs, jit_times, run_times, inverse_jit, inverse_times, diffs]).T
# onp.savetxt("results_cardiax.csv", mat, delimiter=",")

# print(mat[:, 2:4])