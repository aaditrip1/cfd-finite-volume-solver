# CFD Finite Volume Solver

A custom 3D potential flow solver built from scratch in Python. Takes a SolidWorks-designed geometry, meshes it using gmsh, and solves the Laplace equation (∇²φ = 0) over the volume using the Finite Volume Method. Outputs velocity fields, pressure distributions, and aerodynamic forces — all visualized in matplotlib.

---

## What It Does

This solver computes ideal (inviscid, irrotational) flow around complex 3D geometries by solving for the velocity potential φ, where the flow velocity is recovered as **ū = ∇φ**. It handles arbitrary geometries imported as STL files, allowing angle-of-attack sweeps and different airfoil profiles without modifying the mesh pipeline.

**Key outputs:**
- Full 3D tetrahedral mesh with graded density near the surface
- 2D XZ velocity vector field colored by magnitude
- 2D and 3D pressure distribution via Bernoulli's equation
- Lift and drag forces integrated from surface pressure

---

## Pipeline

```
SolidWorks Model (.STEP)
        ↓
   STL Export
        ↓
  trimesh — load, center, orient, apply angle of attack
        ↓
  gmsh — tetrahedral mesh generation
         (graded: fine near surface, coarse far field)
        ↓
  FVM cell data construction
  (centroids, face normals, face areas, volumes, neighbors, ghost cells)
        ↓
  Boundary conditions
  (Dirichlet on outer box: φ = U∞·x | Neumann on airfoil: ∂φ/∂n = 0)
        ↓
  PETSc sparse linear solver
  (GMRES + hypre preconditioning, Aφ = b)
        ↓
  Velocity recovery — least-squares ∇φ per cell
  No-penetration enforcement on airfoil surface (tangent projection)
        ↓
  Pressure via Bernoulli: P = ½ρ(U∞² − U_local²)
        ↓
  Lift & drag integration over surface faces
        ↓
  Visualization (matplotlib)
```

---

## Dependencies

| Package | Purpose |
|---|---|
| `numpy` | Array operations, linear algebra |
| `trimesh` | STL loading and geometry manipulation |
| `gmsh` | Tetrahedral mesh generation |
| `petsc4py` | Sparse linear system solver (GMRES + hypre) |
| `matplotlib` | All visualization and plotting |

Install with:

```bash
pip install numpy trimesh gmsh matplotlib
```

PETSc requires a separate install. Follow the [petsc4py installation guide](https://petsc.org/release/petsc4py/).

---

## How to Run

1. Export your geometry from SolidWorks as a `.stl` file
2. Update the path in the script:

```python
stl_file_path = r"path/to/your/model.stl"
```

3. Set your angle of attack and freestream velocity:

```python
angle_of_attack_deg = -25.0
U_infinity = np.array([-300.0, 0.0, 0.0])  # mm/s
```

4. Run:

```bash
python Finite_Volume_Analysis.py
```

The gmsh GUI will open briefly to confirm geometry, then the solver runs and all plots render automatically.

---

## Output Examples

All outputs below are from the NACA 0012 airfoil model at −25° angle of attack, U∞ = 300 mm/s.

---

### Gmsh Geometry — Airfoil Inside Bounding Domain

The airfoil STL loaded into gmsh with the surrounding flow domain. Face normal vectors are visible on the surface mesh.

![Gmsh geometry](projectpic1.png)

---

### Tetrahedral Mesh — XZ Slice

The graded mesh across the full domain. Density is highest near the airfoil surface and relaxes toward the far field.

![Mesh XZ slice full domain](projectpic2.png)

Zoomed to the leading edge — showing the fine triangulation at the nose:

![Mesh leading edge zoom](projectpic3.png)

---

### Velocity Field — ‖ū = ∇φ‖

Full domain velocity field colored by magnitude (turbo colormap, 0–600 mm/s). Surface cells are highlighted with black-outlined vectors.

![Velocity field full domain](projectpic4.png)

Leading edge zoom — stagnation point (blue) and flow acceleration over the upper surface (orange/red):

![Velocity field leading edge](projectpic5.png)

Trailing edge zoom — wake region and velocity gradient at the tail:

![Velocity field trailing edge](projectpic6.png)

---

### Pressure Field — P = ½ρ(U∞² − U_local²)

Full domain pressure distribution (plasma colormap, ±0.04 Pa). Surface centroids highlighted:

![Pressure field full domain](projectpic7.png)

Leading edge — high-pressure stagnation region clearly visible:

![Pressure field leading edge zoom](projectpic8.png)

Mid-airfoil — pressure differential between upper and lower surface driving lift:

![Pressure field mid-airfoil](projectpic9.png)

---

### 3D Surface Velocity Vectors

Velocity vectors plotted directly on the airfoil surface, colored by magnitude. Two viewing angles:

![3D surface velocity vectors top view](projectpic10.png)

![3D surface velocity vectors leading edge view](projectpic11.png)

---

### 3D Surface Pressure Distribution

Surface centroids colored by static pressure. High pressure (yellow) at the leading edge underside, low pressure (purple) across the upper surface:

![3D surface pressure view 1](projectpic12.png)

![3D surface pressure view 2](projectpic13.png)

---

## Models Included

| File | Description |
|---|---|
| `NACA_0012_Airfoil_Inspired_Model_STEP.stl` | Symmetric airfoil, no camber |
| `NACA_2412_Airfoil_Inspired_Model_STEP.stl` | Cambered airfoil |
| `FVM_Model_1.stl` | Test geometry |
| `AirfoilTest.stl` | Additional test model |

---

## Notes

- Geometry is designed in SolidWorks and exported as STL. The solver accepts any watertight surface mesh.
- The bounding box dimensions and mesh sizing parameters can be adjusted in the geometry setup section of the script.
- `rho = 1e-6 kg/mm³` (density of water in mm units) — scale accordingly for air if working in SI.
- The solver enforces a no-penetration (Neumann) condition on the airfoil surface and a Dirichlet freestream condition on the outer boundary.
