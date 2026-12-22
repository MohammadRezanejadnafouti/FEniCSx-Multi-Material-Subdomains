# FEniCSx-Multi-Material-Subdomains
Finite element analysis of multi-material diffusion problems using FEniCSx, including structured and unstructured meshes, Gmsh physical groups, cell-wise material coefficients, and subdomain visualization.

# FEniCSx Multi-Material Subdomains

## Overview

Finite element solution of a two-dimensional diffusion problem with spatially varying material properties using FEniCSx.

Two complementary approaches are adapted from the FEniCSx tutorial to demonstrate material subdomain identification using structured and unstructured meshes.

## Problem Definition

- Two-dimensional unit square domain
- Two material subdomains separated at y = 0.5
- Bottom subdomain coefficient: kappa = 1.0
- Top subdomain coefficient: kappa = 0.1
- Constant source term
- Dirichlet boundary condition on the left boundary
- Homogeneous natural boundary conditions elsewhere

## Method 1: Structured Mesh

File: `fenicsx_subdomains_structured_mesh.py`

- Built-in DOLFINx triangular mesh
- Geometrical identification of material subdomains
- Cell-wise constant material coefficients (DG0)
- Continuous first-order solution space
- Comparison of direct coefficient assignment and interpolation

## Method 2: Unstructured Gmsh Mesh

File: `fenicsx_subdomains_gmsh_mesh.py`

- Geometry and mesh generation using Gmsh
- Physical groups for material subdomains
- Cell and facet markers
- Mesh conversion using Meshio
- XDMF/HDF5 mesh import
- Topological boundary condition identification
- Cell-wise material coefficient assignment

## Numerical Implementation

- Galerkin finite element method
- Spatially varying diffusion coefficients
- UFL variational formulation
- PETSc linear solver with LU factorization
- PyVista visualization

## Dependencies

- FEniCSx (DOLFINx)
- Gmsh
- Meshio
- HDF5 support
- NumPy
- MPI4Py
- UFL
- PETSc
- PyVista

## Usage

### Structured Mesh

```bash
python fenicsx_subdomains_structured_mesh.py
```

### Unstructured Gmsh Mesh

```bash
python fenicsx_subdomains_gmsh_mesh.py
```

## Simulation Results

### Structured Mesh: Material Subdomains

![Structured Subdomains](subdomains.png)

### Structured Mesh: Numerical Solution

![Structured Solution](uh.png)

### Unstructured Mesh: Material Subdomains

![Unstructured Subdomains](subdomains_unstructured.png)

### Unstructured Mesh: Numerical Solution

![Unstructured Solution](unstructured_u.png)

## References

Dokken, J. S.
Defining Subdomains for Different Materials.
The FEniCSx Tutorial.

https://jsdokken.com/dolfinx-tutorial/v0.10/chapter3/subdomains.html

Original tutorial license: CC BY 4.0.

https://creativecommons.org/licenses/by/4.0/

## Adapted Implementation By

Mohammad Rezanejadnafouti  
Department of Civil Engineering  
Case Western Reserve University  
mxr861@case.edu
