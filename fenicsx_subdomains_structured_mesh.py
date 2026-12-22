# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                          #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #

# -------------------------------------------------------------------- #
# Multi-material diffusion on a structured triangular mesh             #
# Cell-wise DG0 coefficients and geometrical subdomain identification  #
# Coefficient assignment comparison and PyVista visualization          #
# Adapted from J. S. Dokken, Defining subdomains for different materials
# https://jsdokken.com/dolfinx-tutorial/v0.10/chapter3/subdomains.html
# Source license: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
# Changes: equivalent weak form, naming, and screenshot settings.
# -------------------------------------------------------------------- #

from dolfinx import default_scalar_type
from dolfinx.fem import (
    Constant,
    Function,
    dirichletbc,
    functionspace,
    form,
    assemble_scalar,
    locate_dofs_geometrical,
    locate_dofs_topological, 
)
from dolfinx.fem.petsc import LinearProblem
from dolfinx.mesh import create_unit_square, locate_entities
from dolfinx.plot import vtk_mesh
from ufl import SpatialCoordinate, TrialFunction, TestFunction, dx, grad, inner
from mpi4py import MPI
import gmsh
import meshio
from dolfinx.io import XDMFFile, gmsh as gmshio
import numpy as np
import pyvista
pyvista.OFF_SCREEN = True

mesh = create_unit_square(MPI.COMM_WORLD, 10 , 10)
Q = functionspace(mesh, ('DG',0))

def Omega_0(x):
    return x[1]<=0.5

def Omega_1(x):
    return x[1]>=0.5

kappa = Function(Q)
cells_0 = locate_entities(mesh, mesh.topology.dim, Omega_0)
cells_1 = locate_entities(mesh, mesh.topology.dim, Omega_1)

kappa.x.array[cells_0] = np.full_like(cells_0, 1, dtype=default_scalar_type)
kappa.x.array[cells_1] = np.full_like(cells_1, 0.1, dtype=default_scalar_type)

V = functionspace(mesh, ("CG",1))
w = TestFunction(V)
u = TrialFunction(V)
a = inner(kappa*grad(w),grad(u)) * dx
L = w * Constant(mesh, default_scalar_type(1)) * dx

x = SpatialCoordinate(mesh)
dofs = locate_dofs_geometrical(V, lambda x: np.isclose(x[0] , 0))
bcs = [dirichletbc( default_scalar_type(1), dofs, V)]

problem = LinearProblem(
    a,
    L,
    bcs=bcs,
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
    petsc_options_prefix="subdomains_structured_",
)
uh = problem.solve()

# Filter out ghosted cells
tdim = mesh.topology.dim
num_cells_local = mesh.topology.index_map(tdim).size_local
marker = np.zeros(num_cells_local, dtype=np.int32)
cells_0 = cells_0[cells_0 < num_cells_local]
cells_1 = cells_1[cells_1 < num_cells_local]
marker[cells_0] = 1
marker[cells_1] = 2

mesh.topology.create_connectivity(tdim,tdim)
topology , cell_types , x = vtk_mesh(
    mesh, tdim, np.arange(num_cells_local ,dtype=np.int32)
)

p = pyvista.Plotter(window_size=[800, 800])
grid = pyvista.UnstructuredGrid(topology , cell_types , x)
grid.cell_data["Marker"] = marker
grid.set_active_scalars("Marker")
p.add_mesh(grid, show_edges=True)
p.show_axes()
if pyvista.OFF_SCREEN:
    figure_1 = p.screenshot('subdomains.png')
else:
    p.show()
    
p2 = pyvista.Plotter(window_size=[800, 800])
topology_uh , cell_types_uh , x_uh = vtk_mesh(V)
grid_uh = pyvista.UnstructuredGrid(topology_uh , cell_types_uh , x_uh)
grid_uh.point_data["u"] = uh.x.array.real
grid_uh.set_active_scalars("u")
p2.add_mesh(grid_uh, show_edges=True)
p2.show_axes()
if pyvista.OFF_SCREEN:
    figure_2 = p2.screenshot('uh.png')
else:
    p2.show()


def kappa_eval(x):
    values = np.zeros(x.shape[1] , dtype=default_scalar_type)
    top_coords = x[1] > 0.5
    bottom_coords = x[1] < 0.5
    values[top_coords] = np.full(sum(top_coords),0.1)
    values[bottom_coords] = np.full(sum(bottom_coords),1)
    return values

kappa2 = Function(Q)
kappa2.interpolate(kappa_eval)  

error = mesh.comm.allreduce(assemble_scalar(form((kappa - kappa2) ** 2 * dx)))
print(error)
