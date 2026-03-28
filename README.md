# CFD Finite Volume Solver

A custom 3D potential flow solver built from scratch in Python. Takes a SolidWorks-designed geometry exported as an STL, meshes the surrounding volume using gmsh, and solves the Laplace equation (∇²φ = 0) over the domain using the Finite Volume Method. Outputs full velocity and pressure fields, surface force visualization, and aerodynamic force calculations — all computed and rendered in Python.

---

## Table of Contents
- [Overview](#overview)
- [Theory](#theory)
- [Pipeline](#pipeline)
- [Solver Architecture](#solver-architecture)
- [Dependencies](#dependencies)
- [Installation](#installation)
- [Usage](#usage)
- [Output Examples](#output-examples)
- [Models Included](#models-included)
- [Author](#author)

---

## Overview

This solver computes ideal (inviscid, irrotational, incompressible) flow around arbitrary 3D geometries by solving for the velocity potential φ. The flow velocity is recovered as **ū = ∇φ**, pressure is computed via Bernoulli's equation, and lift and drag are integrated from the surface pressure distribution.

**Key capabilities:**
- Accepts any watertight SolidWorks STL — no geometry restrictions
- Graded tetrahedral meshing via gmsh (fine near surface, coarse far field)
- Full FVM data structure built from scratch: centroids, face normals, face areas, volumes, neighbor connectivity, ghost cells
- Sparse linear system assembled and solved via PETSc (GMRES + hypre preconditioning)
- Velocity recovered per cell via least-squares gradient reconstruction
- No-penetration condition enforced on the airfoil surface via tangent projection
- Lift and drag integrated from surface pressure
- Five output plots: mesh slice, 2D velocity field, 2D pressure field, 3D surface velocity vectors, 3D surface pressure

---

## Theory

The solver is built on classical potential flow theory extended to 3D unstructured meshes via the Finite Volume Method.

### Governing Equation

For inviscid, irrotational, incompressible flow, the velocity potential φ satisfies Laplace's equation:

```
∇²φ = 0
```

The flow velocity at any point is recovered as the gradient of the potential:

```
ū = ∇φ
```

### Finite Volume Discretization

The domain is divided into tetrahedral control volumes. Integrating ∇²φ = 0 over each cell and applying the divergence theorem gives:

```
∑_f  (∇φ · n̂) · A_f  =  0
```

Where the sum runs over all faces of the cell, n̂ is the outward unit normal, and A_f is the face area. The normal gradient across each face is approximated as:

```
∇φ · n̂  ≈  (φ_neighbor - φ_cell) / d
```

Where d is the centroid-to-centroid distance. This produces a sparse linear system **Aφ = b** where each row encodes the diffusion stencil of one cell.

### Boundary Conditions

| Boundary | Condition | Type |
|---|---|---|
| Outer domain box | φ = U∞ · x (freestream potential) | Dirichlet |
| Airfoil surface | ∂φ/∂n = 0 (no flow through wall) | Neumann |

The Neumann condition is enforced automatically — surface faces are excluded from the stencil, meaning no flux crosses the wall.

### Velocity Recovery

With the converged φ field, velocity at each cell centroid is computed via least-squares gradient reconstruction across all real neighbors:

```
ū_i  =  argmin  ∑_j  |∇φ · (x_j - x_i) - (φ_j - φ_i)|²
```

Surface cells have their velocity projected onto the tangent plane to enforce the no-penetration condition:

```
ū_tangent  =  ū  -  (ū · n̂) n̂
```

### Pressure and Forces

Static pressure at each cell is computed from Bernoulli's equation:

```
P  =  ½ρ(U∞²  -  |ū_local|²)
```

Lift and drag are integrated by summing the pressure force over all surface faces:

```
F  =  -∑_faces  P_avg · A_f · n̂_surface

Lift  =  F · ẑ
Drag  =  F · x̂
```

---

## Pipeline

```
SolidWorks Model (.STEP)
        ↓
   STL Export
        ↓
  trimesh — load, center, orient, apply angle of attack rotation
        ↓
  gmsh — tetrahedral mesh generation
         (graded size field: fine near surface, coarse far field)
        ↓
  FVM cell data construction
  (centroids, face normals, face areas, volumes via scalar triple product,
   neighbor connectivity, ghost cells for boundary stencil)
        ↓
  Boundary conditions
  (Dirichlet: φ = U∞·x on outer box | Neumann: ∂φ/∂n = 0 on airfoil)
        ↓
  Initial field: φ = U∞ · x across all cells
  Pre-solve least-squares velocity pass + tangency enforcement
        ↓
  PETSc sparse linear solver
  (GMRES + hypre preconditioning | Aφ = b | rtol=1e-10, atol=1e-12)
        ↓
  Velocity recovery — least-squares ∇φ per cell
  No-penetration enforcement on airfoil surface (tangent projection)
        ↓
  Pressure: P = ½ρ(U∞² − |ū|²)  via Bernoulli
        ↓
  Lift & drag — pressure integration over surface faces
        ↓
  Visualization (5 plots via matplotlib)
```

---

## Solver Architecture

The solver is a single-file pipeline. Each section corresponds to a distinct phase:

| Section | What It Does |
|---|---|
| Geometry Setup | Load STL, center, orient, apply angle of attack, export airfoil + bounding box |
| Mesh Generation | gmsh tetrahedral meshing with graded size field around airfoil |
| Cell Data Construction | Build FVM data structure: centroids, normals, areas, volumes, neighbor links |
| Ghost Cells | Mirror boundary cells across each boundary face for gradient stencil |
| Boundary Conditions | Initialize φ = U∞·x, identify outer boundary cells, pre-solve velocity |
| Laplacian Solver | Assemble sparse Aφ = b, solve with PETSc GMRES + hypre |
| Velocity Recovery | Recompute ū = ∇φ via least-squares, enforce tangency at surface |
| Pressure & Forces | Bernoulli pressure, surface integration, lift and drag |
| Visualization | Five matplotlib plots covering mesh, velocity, pressure (2D and 3D) |

---

## Dependencies

| Package | Purpose |
|---|---|
| `numpy` | Array operations, linear algebra, least-squares |
| `trimesh` | STL loading, geometry manipulation |
| `gmsh` | Tetrahedral mesh generation and size field control |
| `petsc4py` | Sparse linear system solver (GMRES + hypre preconditioning) |
| `matplotlib` | All visualization and plotting |

---

## Installation

1. **Clone the repository**
```bash
git clone https://github.com/aaditrip1/cfd-finite-volume-solver.git
cd cfd-finite-volume-solver
```

2. **Install Python dependencies**
```bash
pip install numpy trimesh gmsh matplotlib
```

3. **Install PETSc**

PETSc requires a separate install. Follow the official [petsc4py installation guide](https://petsc.org/release/petsc4py/).

---

## Usage

**Step 1 — Set the STL path**

Update the file path to point to your geometry:
```python
stl_file_path = r"path/to/your/model.stl"
```

**Step 2 — Set angle of attack and freestream velocity**
```python
angle_of_attack_deg = -25.0
U_infinity = np.array([-300.0, 0.0, 0.0])  # mm/s, flowing in -X direction
```

**Step 3 — Adjust the bounding domain if needed**
```python
box_min = np.array([-100.0, -6.0, -40.0])
box_max = np.array([50.0, 6.0, 40.0])
```

**Step 4 — Run the solver**
```bash
python Finite_Volume_Analysis.py
```

The gmsh GUI opens briefly to confirm the geometry, then closes automatically. The solver prints convergence info to the terminal:

```
✅ STL file loaded successfully.
⏱ Starting structured mesh generation with gradual density...
✅ Structured meshing complete. Time elapsed: 38.21 seconds
🚀 Solving refined Laplacian (Aφ = b) — Stabilized Flow Convergence...
✅ Converged in 847 iterations | Residual: 3.21e-11
⬆️ Lift Force (Z): 0.000482 N
➡️ Drag Force (X): -0.000031 N
```

All five plots render automatically once the solver converges.

---

## Output Examples

All outputs below are from the NACA 0012 airfoil at −25° angle of attack, U∞ = 300 mm/s.

---

### Gmsh Geometry — Airfoil Inside Flow Domain

The airfoil loaded into gmsh with the surrounding bounding box. Surface face normal vectors are visible on the mesh.

![Gmsh geometry](projectpic1.png)

---

### Tetrahedral Mesh — XZ Slice

The graded tetrahedral mesh across the full domain. Density is highest near the airfoil and relaxes toward the far field boundaries.

![Mesh XZ slice full domain](projectpic2.png)

Zoomed to the leading edge — fine triangulation at the nose:

![Mesh leading edge zoom](projectpic3.png)

---

### Velocity Field — ‖ū = ∇φ‖

Full domain velocity vectors colored by magnitude (turbo colormap, 0–600 mm/s). Surface cells highlighted with black-outlined vectors.

![Velocity field full domain](projectpic4.png)

Leading edge zoom — stagnation point visible in blue, flow accelerating over the upper surface in orange/red:

![Velocity field leading edge](projectpic5.png)

Trailing edge zoom — velocity gradient and wake region at the tail:

![Velocity field trailing edge](projectpic6.png)

---

### Pressure Field — P = ½ρ(U∞² − |ū|²)

Full domain static pressure distribution (plasma colormap, ±0.04 Pa). Surface centroids highlighted:

![Pressure field full domain](projectpic7.png)

Leading edge zoom — high-pressure stagnation region:

![Pressure field leading edge zoom](projectpic8.png)

Mid-airfoil — pressure differential between upper and lower surface driving lift:

![Pressure field mid-airfoil](projectpic9.png)

---

### 3D Surface Velocity Vectors

Velocity vectors plotted directly on the airfoil surface, colored by magnitude:

![3D surface velocity vectors top view](projectpic10.png)

![3D surface velocity vectors leading edge view](projectpic11.png)

---

### 3D Surface Pressure Distribution

Surface centroids colored by static pressure. High pressure (yellow) at leading edge underside, low pressure (purple) across upper surface:

![3D surface pressure view 1](projectpic12.png)

![3D surface pressure view 2](projectpic13.png)

---

## Models Included

| File | Description |
|---|---|
| `NACA_0012_Airfoil_Inspired_Model_STEP.stl` | Symmetric airfoil, no camber |
| `NACA_2412_Airfoil_Inspired_Model_STEP.stl` | Cambered airfoil |
| `FVM_Model_1.stl` | General test geometry |
| `AirfoilTest.stl` | Additional test model |

---

## Author

**Aadi Tripathi**  
GitHub: [aaditrip1](https://github.com/aaditrip1)  
LinkedIn: [linkedin.com/in/aaditrip](https://linkedin.com/in/aaditrip)
