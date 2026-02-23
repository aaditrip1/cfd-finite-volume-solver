# 🧮 Laplacian Solver Module (PETSc | FVM | Modular)

This folder contains the modular PETSc-based linear system solver for computing velocity fields around a 3D geometry using the Finite Volume Method (FVM). It builds and solves a Laplacian system \( A\phi = b \), where:

- \( \phi \): Potential field (used to derive velocity via ∇φ)
- \( A \): Discretized Laplacian matrix using neighbor flux balances
- \( b \): Right-hand source vector defined via inflow conditions

The solution drives a potential-based flow model to calculate induced surface pressures and aerodynamic forces (lift/drag) on a geometry like an airfoil.

---

## 🗂 Module Overview

| File | Purpose |
|------|---------|
| `initialize_phi.py` | Initializes scalar potential \( \phi \) based on centroid shift and inflow vector |
| `setup_linear_system.py` | Builds PETSc matrix `A` and RHS vector `b` using flux balances and Dirichlet conditions |
| `solve_phi.py` | Solves \( A\phi = b \) using PETSc's KSP solvers |
| `update_phi.py` | Writes solved φ values back into the mesh |
| `compute_velocity_field.py` | Computes velocity vectors ∇φ from the φ field using least-squares |
| `compute_pressure_field.py` | Estimates pressure via Bernoulli’s equation |
| `compute_pressure_forces.py` | Integrates pressure over surface faces to compute net aerodynamic forces |

---

## ✅ Required Inputs

These modules operate on a shared `cells` structure containing mesh + topology data:

### 🔹 `cells`
List of tetrahedral cells. Each cell must include:
- `"centroid"`: `np.array([x, y, z])`
- `"phi"`: (initially zero, then solved)
- `"neighbors"`: list of dicts with:
  - `"neighbor_id"`: index in `cells`
  - `"neighbor_xyz"`: position vector
  - `"connected_face"`: face dict with `"area"`
  - `"distance"`: scalar distance to neighbor
- `"Face1"` to `"Face4"`: dicts containing keys:
  - `"is_surface"`: bool
  - `"normal_from_i"`: `np.array` normal vector

### 🔹 `U_infinity`
Inflow velocity vector: `np.array([Ux, Uy, Uz])`.  
Used to set inflow boundary potential via dot product with shifted centroids.

### 🔹 `box_max`
Bounding box max (`np.array([xmax, ymax, zmax])`), used to compute a left-shift for stable φ initialization.

---

## 🧾 Execution Pipeline

```python
# Step 1: Assign φ = U · (x - shift)
outer_boundary_cells, x_shift = initialize_phi(cells, box_max, U_infinity)

# Step 2: Assemble A and b
A, b = build_laplacian_matrix(cells, outer_boundary_cells, U_infinity, x_shift)

# Step 3: Solve Aφ = b using PETSc
phi_sol, ksp = solve_laplacian(A, b, cells)

# Step 4: Write back solved φ to cell dicts
update_phi_field(cells, phi_sol)

# Step 5: Compute ∇φ → velocity field
compute_velocity_from_phi(cells, U_infinity, outer_boundary_cells)

# Step 6: Compute pressure at each face/cell
compute_pressure_field(cells, U_infinity)

# Step 7: Integrate pressure over airfoil to compute lift/drag
compute_pressure_forces(cells)
```

---

## 📤 Outputs

| Output | Description |
|--------|-------------|
| `cell["phi"]` | Final solved potential |
| `cell["U"]` | Velocity vector after least-squares ∇φ |
| `cell["pressure"]` | Computed pressure from Bernoulli equation |
| Console Logs | PETSc convergence stats, velocity magnitude, surface forces |

---

## ⚠️ Notes

- PETSc convergence with **zero iterations** indicates incorrect φ initialization or A/b assembly.
- Velocity zeroing across all cells usually traces to incorrect φ propagation or a broken stencil.
- `outer_boundary_cells` are critical for applying Dirichlet conditions.
- Ensure **no malformed centroids** or degenerate neighbor structures.