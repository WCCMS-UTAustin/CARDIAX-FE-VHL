
import numpy as onp
import jax
import jax.numpy as np
import time
import functools as fctls
from utils import *
from PV_setup import VHL_PV_setup
import os
from paths import *
import sys

import logging
from cardiax.solver import Newton_Solver
from cardiax.post_process import *
from cardiax import logger

problems=["comp"]

toc_full = time.time()
times = []
for name in problems:

    # Create directory for results
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(results_dir / name / "PV_loop", exist_ok=True)
    os.makedirs(results_dir / name / "shell", exist_ok=True)

    # Initialize inverse problem
    problem, internal_vars, internal_vars_surfaces, create_TCa_field = VHL_PV_setup(name)

    # Create solver and wrap prediction in ad_wrapper
    solver = Newton_Solver(problem, initial_guess=np.zeros((problem.num_total_dofs_all_vars)))
    fwd_pred = solver.ad_wrapper()

    # Create surface mesh to compute volume
    shell = get_surface()

    part_calc_volume = jax.jit(fctls.partial(calc_volume, shell))

    # Provide mask mask to map sol from tet10 -> tet4
    mask = []
    for p in shell.points:
        try:
            mask.append(onp.argwhere(onp.isclose(p, problem.mesh[0].points).all(axis=1))[0, 0])            
        except:
            pass # Should only pass on centroid added points
    mask = np.array(mask)
    assert len(mask) == shell.points.shape[0] - 2

    # Create error function for basis of inverse problem
    def error(sol, V_true):
        vol = part_calc_volume(sol.reshape(-1, 3)[mask])
        return np.abs(vol - V_true)

    def composed(T_Ca, pressures, V_true):
        sol = fwd_pred([T_Ca, pressures])
        return error(sol, V_true), sol

    val_grad = jax.value_and_grad(composed, has_aux=True)

    # Set tolerance for stopping iterations
    tol = 1e-1
    # Reads values of pressure/volume loop
    # And resets the volume accordingly, keeping volume trend
    pressures_list = onp.loadtxt(pressure_path)
    volumes_list = onp.loadtxt(volume_path)
    init_sol, info = solver.solve()
    vol = part_calc_volume(init_sol.reshape(-1, 3)[mask])
    print("###########################")
    print("Initial volume: ", vol)
    # Creates empty list for TCa values
    TCa_list = np.zeros_like(pressures_list)
    K_list = np.zeros_like(pressures_list)
    TCa = 0.
    TCa_full = create_TCa_field(TCa)
    i = 0
    sol = init_sol
    jit_finished = time.time()
    counter = 0.
    for p, v in zip(pressures_list, volumes_list):
        print("###########################")
        print("Iteration: ", i)
        pressures = [p * np.ones_like(internal_vars_surfaces[0][2][0]),
                    .2 * p * np.ones_like(internal_vars_surfaces[0][3][0])]
        loss = 1e3
        while loss > tol:
            solver.initial_guess = sol
            toc = time.time()
            vals = val_grad(TCa_full, pressures, v)
            loss = vals[0][0]
            sol = vals[0][1]
            dTCa = vals[1].sum() + 1e-12
            if loss < tol:
                break
            if np.isnan(loss) or np.isnan(dTCa):
                print("Have nan")
                exit()

            if np.abs(loss/dTCa) > 20:
                # Prevent overshooting
                TCa = np.copy(TCa - np.sign(loss/dTCa) * 20)
            else:
                TCa = np.copy(TCa - loss/dTCa)

            if TCa < 0.:
                TCa = 0.
            
            TCa_full = create_TCa_field(TCa)
            print("###########################")
            print("Loss: ", loss)
            print("###########################")
            print("TCa: ", TCa)
            print("K: ", problem.K - problem.gamma_comp * 1000/(100**2) * TCa)
            print("###########################")
            sys.stdout.flush()

        save_problem(problem, sol, results_dir / name / f"PV_loop/u_{i:03}.vtu")
        plot_shell(shell, sol.reshape(-1, 3)[mask], results_dir / name / f"shell/vol_{i:03}.vtu")
        TCa_list = TCa_list.at[i].set(TCa)
        K_list = K_list.at[i].set(problem.K - problem.gamma_comp * 1000/(100**2) * TCa)

        i += 1

    tic = time.time()
    onp.savetxt(results_dir / name / "T_Ca_vals.txt", TCa_list)

tic_full = time.time()

print("Total time: ", tic_full - toc_full)
print("Jit/compile time: ", jit_finished - toc_full)
print("List of problems: ", problems)