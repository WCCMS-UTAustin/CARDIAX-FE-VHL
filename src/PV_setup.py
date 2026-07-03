
import meshio
import jax.numpy as np
import jax
import numpy as onp
import functools as fctls
from paths import *

from cardiax.problem import Problem
from cardiax.fe import FiniteElement

class VHL_Hao(Problem):

    def get_tensor_map(self):
        def psi(F, f, s, n, TCa):
            f = f[:, None]
            s = s[:, None]
            n = n[:, None]
            J = np.linalg.det(F)
            C = F.T @ F * J**(-2/3)
            E_tilde = 1/2 * (C - np.eye(self.dim[0]))
            E11 = f.T @ E_tilde @ f
            E12 = f.T @ E_tilde @ s
            E13 = f.T @ E_tilde @ n
            E22 = s.T @ E_tilde @ s
            E23 = s.T @ E_tilde @ n
            E33 = n.T @ E_tilde @ n

            Q = self.A1 * E11**2 \
            + self.A2 * (E22**2 + E33**2 + 2*E23**2) \
            + self.A3 * (E12**2 + E13**2)
            
            psi_dev = self.c/2 * (np.exp(self.alpha * Q[0, 0]) - 1)
            K = self.K - self.gamma_comp * 1000/(100**2) * TCa
            psi_vol = K/2 * ( (J**2 - 1)/2 - np.log(J))
            return psi_dev + psi_vol[0]
        
        P_fn = jax.grad(psi)

        def S_act(F, f, TCa):
            f = f[:, None]
            lamb = np.sqrt(f.T @ F.T @ F @ f)
            S = 1000/(100**2) * TCa * (1 + self.beta * (lamb - 1))/(lamb ** 2) * f @ f.T
            return S

        def first_PK_stress(u_grad, f, s, n, TCa):
            F = u_grad + np.eye(self.dim[0])
            P_psi = P_fn(F, f, s, n, TCa)
            P_act = F @ S_act(F, f, TCa)
            return P_psi + P_act

        return first_PK_stress

    def get_surface_maps(self):

        def spring_epi(u, u_grad, x):
            return 3.e-1 * u
        
        def spring_top(u, u_grad, x):
            return 3.e0 * u

        def F_extLV(u, u_grad, x, pL, nL):
            F = u_grad + np.eye(self.dim[0])
            J = np.linalg.det(F)
            # F_inv = np.linalg.inv(F)
            F_inv = 1/J * np.array([[F[1, 1] * F[2, 2] - F[1, 2] * F[2, 1], F[0, 2] * F[2, 1] - F[0, 1] * F[2, 2], F[0, 1] * F[1, 2] - F[0, 2] * F[1, 1]],
                                    [F[1, 2] * F[2, 0] - F[1, 0] * F[2, 2], F[0, 0] * F[2, 2] - F[0, 2] * F[2, 0], F[0, 2] * F[1, 0] - F[0, 0] * F[1, 2]],
                                    [F[1, 0] * F[2, 1] - F[1, 1] * F[2, 0], F[0, 1] * F[2, 0] - F[0, 0] * F[2, 1], F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]]])
            val = 133.322/(100**2) * pL * J * F_inv.T @ nL.reshape(3, 1)
            return val.reshape(3)

        def F_extRV(u, u_grad, x, pR, nR):
            F = u_grad + np.eye(self.dim[0])
            J = np.linalg.det(F)
            F_inv = 1/J * np.array([[F[1, 1] * F[2, 2] - F[1, 2] * F[2, 1], F[0, 2] * F[2, 1] - F[0, 1] * F[2, 2], F[0, 1] * F[1, 2] - F[0, 2] * F[1, 1]],
                                    [F[1, 2] * F[2, 0] - F[1, 0] * F[2, 2], F[0, 0] * F[2, 2] - F[0, 2] * F[2, 0], F[0, 2] * F[1, 0] - F[0, 0] * F[1, 2]],
                                    [F[1, 0] * F[2, 1] - F[1, 1] * F[2, 0], F[0, 1] * F[2, 0] - F[0, 0] * F[2, 1], F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]]])
            val = 133.322/(100**2) * pR * J * F_inv.T @ nR.reshape(3, 1)
            return val.reshape(3)

        return [spring_epi, spring_top, F_extLV, F_extRV]

    def set_params(self, constants, normals, fibers, params): #TCa, pressures):

        self.A1 = constants["A1"]
        self.A2 = constants["A2"]
        self.A3 = constants["A3"]
        self.c = constants["c"] / (100**2) #Pa -> N/cm^2
        self.K = constants["K"] / (100**2) #Pa -> N/cm^2
        self.gamma_comp = constants["gamma"]
        self.alpha = constants["alpha"]
        self.beta = constants["beta"]

        self.internal_vars = [*fibers, params[0]]
        self.internal_vars_surfaces = [[[], [], [params[1][0], normals[0]], [params[1][1], normals[1]]]]
        
        return

def VHL_PV_setup(name):

    if name == "comp":
        apical = False
    elif name == "api_comp":
        apical = True
    else:
        raise ValueError("Invalid name")
    
    params = {}
    params["A1"] = 12.
    params["A2"] = 8.
    params["A3"] = 26.
    params["c"] = 1522.083
    params["K"] = 1.e7
    params["alpha"] = 2.125
    params["beta"] = 1.4
    params["gamma"] = 5.1e1

    print("Reading meshes")
    mesh = meshio.read(tet10_mesh_path)
    fiber_mesh = meshio.read(fiber_mesh_path)
    mesh.cell_data = fiber_mesh.cell_data
    ele_type = "tetra10"
    if ele_type == "tetra10":
        gauss_order = 2
    elif ele_type == "tetra":
        gauss_order = 1

    mesh.points = mesh.points.astype(np.float32)
    top_points = mesh.points[mesh.point_data["top_nodes"].astype(bool)]
    LV_points = mesh.points[mesh.point_data["LVendo_nodes"].astype(bool)]
    RV_points = mesh.points[mesh.point_data["RVendo_nodes"].astype(bool)]
    epi_points = mesh.points[mesh.point_data["THepi_nodes"].astype(bool)]

    def top(point):
        return np.isclose(point, top_points, atol=1e-6).all(axis=1).any()

    def LVendo(point):
        return np.isclose(point, LV_points, atol=1e-6).all(axis=1).any()

    def RVendo(point):
        return np.isclose(point, RV_points, atol=1e-6).all(axis=1).any()

    def epi(point):
        return np.isclose(point, epi_points, atol=1e-6).all(axis=1).any()

    location_fns = [[epi, top, LVendo, RVendo]]

    pLV = 16.004843
    TCa = 0.

    fibers_dir = fiber_mesh.cell_data["fiber"][0]
    sheets_dir  = fiber_mesh.cell_data["sheet"][0]
    normals_dir  = fiber_mesh.cell_data["normal"][0]

    print("initalize problem")
    fe = FiniteElement(mesh, vec=3, dim=3, ele_type=ele_type, gauss_order=gauss_order)

    problem = VHL_Hao(fe, location_fns=location_fns)

    LV_bdry = problem.fes[0].get_boundary_conditions_inds([LVendo])[0]
    LV_normals = problem.fes[0].get_surface_normals(LVendo)
    RV_normals = problem.fes[0].get_surface_normals(RVendo)
    pLV_vec = pLV * np.ones_like(LV_normals)[:, :, :1]
    pRV_vec = .2 * pLV * np.ones_like(RV_normals)[:, :, :1]

    print("Create internal variables")
    fibers_dir = onp.repeat(fibers_dir[:, None, :], problem.fes[0].num_quads, axis=1)
    sheets_dir = onp.repeat(sheets_dir[:, None, :], problem.fes[0].num_quads, axis=1)
    normals_dir = onp.repeat(normals_dir[:, None, :], problem.fes[0].num_quads, axis=1)
    TCa_vec = TCa * onp.ones_like(fibers_dir)[:, :, :1]

    problem.set_params = fctls.partial(problem.set_params, params, [LV_normals, RV_normals], [fibers_dir, sheets_dir, normals_dir])

    internal_vars = [fibers_dir, sheets_dir, normals_dir, TCa_vec]
    internal_vars_surfaces = [[[], [], [pLV_vec, LV_normals], [pRV_vec, RV_normals]]]
    pressures = [pLV_vec, pRV_vec]
    problem.set_params([TCa_vec, pressures])

    tags = np.zeros_like(internal_vars[-1]).astype(bool)
    if apical:
        infarct_mesh = meshio.read(infarct_mesh_path)
        tags = infarct_mesh.point_data["apex"].astype(bool)
        tags = problem.fes[0].convert_dof_to_quad(tags.reshape(-1, 1)).astype(bool)

    def create_TCa_field(TCa):
        TCa_field = onp.array(TCa) * onp.ones_like(internal_vars[-1])
        TCa_field[tags] = 0.
        return TCa_field

    print("Problem initialized")
    return problem, internal_vars, internal_vars_surfaces, create_TCa_field
