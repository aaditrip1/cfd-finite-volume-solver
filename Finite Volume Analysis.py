import os
import time
import random
import tempfile
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import trimesh
import gmsh
from matplotlib import colormaps
from matplotlib.colors import Normalize

matplotlib.use("TkAgg")

# --------------------
# Load STL Model: choose STL like 0012, 2412, or test models
# --------------------
stl_file_path = r"/home/aadit/PycharmProjects/potentialflowcomplexgeometries/NACA 0012 Airfoil Inspired Model STEP.stl"

if not os.path.isfile(stl_file_path):
    raise FileNotFoundError(f"❌ STL file not found at: {stl_file_path}")

mesh = trimesh.load_mesh(stl_file_path, process=True)
vertices = mesh.vertices.copy()
faces = mesh.faces

print("✅ STL file loaded successfully.")

# --------------------
# Center and Orient Model
# --------------------
center = (np.max(vertices, axis=0) + np.min(vertices, axis=0)) / 2
vertices -= center

rotation_x = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
rotation_z = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]])
vertices = vertices @ rotation_x.T @ rotation_z.T

# --------------------
# Set Angle of Attack (degrees)
# --------------------
angle_of_attack_deg = -0.0
angle_rad = np.radians(angle_of_attack_deg)

rotation_pitch = np.array([
    [np.cos(angle_rad), 0, np.sin(angle_rad)],
    [0, 1, 0],
    [-np.sin(angle_rad), 0, np.cos(angle_rad)]
])

# ✅ Apply AoA rotation BEFORE creating mesh
vertices = vertices @ rotation_pitch.T

# --------------------
# Now create and export rotated STL
# --------------------
inner_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
inner_stl_path = tempfile.NamedTemporaryFile(delete=False, suffix="_airfoil_inner.stl").name
inner_mesh.export(inner_stl_path)

# --------------------
# Create Outer Box
# --------------------
box_min = np.array([-100.0, -6.0, -40.0])
box_max = np.array([50.0, 6.0, 40.0])
box_center = (box_min + box_max) / 2
box_size = box_max - box_min

box = trimesh.creation.box(
    extents=box_size,
    transform=trimesh.transformations.translation_matrix(box_center)
)

outer_stl_path = tempfile.NamedTemporaryFile(delete=False, suffix="_airfoil_outer.stl").name
box.export(outer_stl_path)

# --------------------
# Structured Mesh Generation with Gradual Density
# --------------------
print("⏱ Starting structured mesh generation with gradual density...")
start_time = time.time()

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
gmsh.model.add("airfoil_volume")

gmsh.merge(outer_stl_path)
gmsh.merge(inner_stl_path)

gmsh.model.mesh.classifySurfaces(1e-6, True, True, 256)
gmsh.model.mesh.createGeometry()
gmsh.model.geo.synchronize()
gmsh.fltk.run()
inner_surface_entities = []
surfaces = gmsh.model.getEntities(dim=2)

for s in surfaces:
    bbox = gmsh.model.getBoundingBox(s[0], s[1])
    diag = np.linalg.norm(np.array(bbox[3:]) - np.array(bbox[:3]))
    if diag < 50:
        inner_surface_entities.append(s[1])

field_dist = gmsh.model.mesh.field.add("Distance")
gmsh.model.mesh.field.setNumbers(field_dist, "FacesList", inner_surface_entities)

field_thresh = gmsh.model.mesh.field.add("Threshold")
gmsh.model.mesh.field.setNumber(field_thresh, "InField", field_dist)
gmsh.model.mesh.field.setNumber(field_thresh, "SizeMin", 0.5)
gmsh.model.mesh.field.setNumber(field_thresh, "SizeMax", 5.0)
gmsh.model.mesh.field.setNumber(field_thresh, "DistMin", 1.0)
gmsh.model.mesh.field.setNumber(field_thresh, "DistMax", 30.0)
gmsh.model.mesh.field.setAsBackgroundMesh(field_thresh)

loop = gmsh.model.geo.addSurfaceLoop([s[1] for s in surfaces])
gmsh.model.geo.addVolume([loop])
gmsh.model.geo.synchronize()

try:
    gmsh.model.mesh.generate(3)
except Exception as e:
    print(f"❌ Mesh generation failed: {e}")
    gmsh.finalize()
    raise

# Get node coordinates
node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
node_coords = node_coords.reshape(-1, 3)

# Get tetrahedral elements (type 4)
try:
    element_node_tags = gmsh.model.mesh.getElementsByType(4)[1].reshape(-1, 4)
    element_node_indices = element_node_tags - 1  # convert to zero-based indexing
except IndexError:
    print("⚠️ No tetrahedral elements found.")
    element_node_indices = np.zeros((0, 4), dtype=int)

# --------------------
# Airfoil Surface Faces Only
# --------------------
surface_faces_set = set()
all_surface_faces_set = set()

for surf in inner_surface_entities:
    types, _, node_tags = gmsh.model.mesh.getElements(2, surf)
    for etype, nodes in zip(types, node_tags):
        if etype == 2:
            tri_array = np.array(nodes).reshape(-1, 3) - 1
            for tri in tri_array:
                surface_faces_set.add(frozenset(tri))

# Grab ALL surface faces (airfoil + outer box)
for surf in surfaces:
    types, _, node_tags = gmsh.model.mesh.getElements(2, surf[1])
    for etype, nodes in zip(types, node_tags):
        if etype == 2:
            tri_array = np.array(nodes).reshape(-1, 3) - 1
            for tri in tri_array:
                all_surface_faces_set.add(frozenset(tri))

gmsh.finalize()
print(f"✅ Structured meshing complete. Time elapsed: {time.time() - start_time:.2f} seconds")

# --------------------
# Data Construction (Centroids, Faces, Normals, Areas)
# --------------------
cells = []
face_lookup = {}
edges_2d = []
red_face_midpoints = []
yellow_centroids = []

for cell_index, tet in enumerate(element_node_indices):
    p = node_coords[tet]
    centroid = np.mean(p, axis=0)

    face_defs = [
        [tet[0], tet[1], tet[2]],
        [tet[0], tet[1], tet[3]],
        [tet[0], tet[2], tet[3]],
        [tet[1], tet[2], tet[3]],
    ]

    face_refs = []
    for face_vertices in face_defs:
        key = frozenset(face_vertices)
        coords = node_coords[face_vertices]
        midpoint = np.mean(coords, axis=0)
        v1 = coords[1] - coords[0]
        v2 = coords[2] - coords[0]
        normal = np.cross(v1, v2)
        norm_length = np.linalg.norm(normal)
        normal = normal / norm_length if norm_length > 0 else np.zeros(3)
        area = 0.5 * np.linalg.norm(np.cross(v1, v2))
        to_mid = midpoint - centroid
        if np.dot(normal, to_mid) < 0:
            normal = -normal

        if key not in face_lookup:
            face_lookup[key] = {
                "midpoint": midpoint,
                "area": area,
                "is_surface": key in surface_faces_set,
                "cells": []
            }
            if face_lookup[key]["is_surface"]:
                face_lookup[key]["surface_normal"] = -normal
            elif key in all_surface_faces_set:
                face_lookup[key]["outsidesurfacenormals"] = []

        face_data = face_lookup[key]
        face_data[f"normal_from_{cell_index}"] = normal
        face_data["cells"].append(cell_index)
        if "outsidesurfacenormals" in face_data:
            face_data["outsidesurfacenormals"].append(normal)
        face_refs.append(face_data)

    # Initial velocity (to be projected later)
    U = np.array([0.0, 0.0, 0.0])
    for face in face_refs:
        if face.get("is_surface"):
            n = face[f"normal_from_{cell_index}"]
            U_normal_component = np.dot(U, n) * n
            U = U - U_normal_component

    # Volume via scalar triple product
    a, b, c, d = p
    v1 = b - a
    v2 = c - a
    v3 = d - a
    volume = abs(np.dot(v1, np.cross(v2, v3))) / 6.0

    cell = {
        "centroid": centroid,
        "xyz": centroid,
        "Face1": face_refs[0],
        "Face2": face_refs[1],
        "Face3": face_refs[2],
        "Face4": face_refs[3],
        "neighbors": [],
        "U": U,
        "volume": volume,
        "phi": 0.0
    }
    cells.append(cell)

    # Calculate surface normal velocity + fluxes
    face_keys = ["Face1", "Face2", "Face3", "Face4"]
    total_flux = 0.0
    for face_key in face_keys:
        face = cell[face_key]
        normal = face[f"normal_from_{cell_index}"]
        face["surfacenormalvelocity"] = np.dot(U, normal)
        shared_cells = face["cells"]
        if len(shared_cells) == 2:
            other_index = shared_cells[0] if shared_cells[1] == cell_index else shared_cells[1]
            neighbor = cells[other_index]
            d = np.linalg.norm(cell["centroid"] - neighbor["centroid"])
            dU = neighbor["U"] - cell["U"]
            flux = (np.dot(dU, normal) / d) * face["area"]
            total_flux += flux

        if face.get("is_surface"):
            red_face_midpoints.append(face["midpoint"])

    if abs(total_flux) > 1e-3:
        yellow_centroids.append(cell["centroid"])

    if not (np.all(p[:, 1] > 0) or np.all(p[:, 1] < 0)):
        edges_2d.extend([
            [[p[0][0], p[0][2]], [p[1][0], p[1][2]]],
            [[p[0][0], p[0][2]], [p[2][0], p[2][2]]],
            [[p[0][0], p[0][2]], [p[3][0], p[3][2]]],
            [[p[1][0], p[1][2]], [p[2][0], p[2][2]]],
            [[p[1][0], p[1][2]], [p[3][0], p[3][2]]],
            [[p[2][0], p[2][2]], [p[3][0], p[3][2]]]
        ])

# --------------------
# Neighbor Detection (with connected_face links)
# --------------------
for face in face_lookup.values():
    if len(face["cells"]) == 2:
        id1, id2 = face["cells"]
        c1 = cells[id1]
        c2 = cells[id2]

        vec12 = c2["centroid"] - c1["centroid"]
        dist12 = np.linalg.norm(vec12)
        dir12 = vec12 / dist12 if dist12 > 0 else np.zeros(3)

        vec21 = -vec12
        dist21 = dist12
        dir21 = -dir12

        c1["neighbors"].append({
            "neighbor_id": id2,
            "neighbor_xyz": c2["centroid"],
            "distance": dist12,
            "direction": dir12,
            "connected_face": face
        })

        c2["neighbors"].append({
            "neighbor_id": id1,
            "neighbor_xyz": c1["centroid"],
            "distance": dist21,
            "direction": dir21,
            "connected_face": face
        })

# --------------------
# Ghost Centroid Creation (linked to faces)
# --------------------
ghost_cells = []

for cell_index, cell in enumerate(cells):
    for face_key in ["Face1", "Face2", "Face3", "Face4"]:
        face = cell[face_key]
        if len(face["cells"]) == 1:  # Boundary face
            normal = face.get(f"normal_from_{cell_index}", np.zeros(3))
            midpoint = face["midpoint"]
            vec_to_mid = midpoint - cell["centroid"]
            mirror_vec = 2 * np.dot(vec_to_mid, normal) * normal
            ghost_centroid = cell["centroid"] + mirror_vec

            is_airfoil_face = face.get("is_surface", False)
            ghost_cell = {
                "centroid": ghost_centroid,
                "xyz": ghost_centroid,
                "phi": 0.0,
                "is_ghost": True,
                "surface_type": "airfoil" if is_airfoil_face else "outer",
                "connected_face": face,
                "real_neighbor_id": cell_index
            }
            ghost_cells.append(ghost_cell)

            # Add ghost as neighbor to real cell
            dist = np.linalg.norm(cell["centroid"] - ghost_centroid)
            dir_vec = (ghost_centroid - cell["centroid"]) / dist if dist > 0 else np.zeros(3)

            cell["neighbors"].append({
                "neighbor_id": f"ghost_{len(ghost_cells)-1}",
                "neighbor_xyz": ghost_centroid,
                "distance": dist,
                "direction": dir_vec,
                "connected_face": face
            })

# --------------------
# Total Volume Check
# --------------------
total_volume = sum(cell["volume"] for cell in cells)
print(f"🧊 Total volume of all tetrahedra (centroids): {total_volume:.6f} mm³")

# --------------------
# Step 6: Assign Initial φ = U · x (With Proper Shift to Orient Flow)
# --------------------
U_infinity = np.array([-300.0, 0.0, 0.0])  # Inflow direction
outer_boundary_cells = set()

# Shift the φ field so that φ = 0 begins at the inlet (left side of domain)
x_shift = -box_max[0]

for i, cell in enumerate(cells):
    shifted_centroid = cell["centroid"] + np.array([x_shift, 0.0, 0.0])
    cell["phi"] = np.dot(U_infinity, shifted_centroid)

    # Identify outer boundary cells (non-surface with outer normals)
    for face in [cell["Face1"], cell["Face2"], cell["Face3"], cell["Face4"]]:
        if not face.get("is_surface") and "outsidesurfacenormals" in face:
            outer_boundary_cells.add(i)
            break

# --------------------
# Compute Gradient ∇φ = ū with Tangency + Outer Boundary Enforcement
# --------------------
print("🔧 Computing gradients ∇φ and enforcing tight surface + boundary conditions...")

for i, cell in enumerate(cells):
    phi_G = cell["phi"]
    G_pos = cell["centroid"]

    # ✅ Enforce velocity explicitly at outer boundary
    if i in outer_boundary_cells:
        cell["U"] = U_infinity.copy()
        continue

    D = []
    dphi = []
    is_surface = False
    surface_normals = []

    # Check if cell touches airfoil surface
    for face in [cell["Face1"], cell["Face2"], cell["Face3"], cell["Face4"]]:
        if face.get("is_surface"):
            normal_key = f"normal_from_{i}"
            if normal_key in face:
                surface_normals.append(face[normal_key])
                is_surface = True

    # Build stencil from real neighbors
    for neighbor in cell["neighbors"]:
        neighbor_id = neighbor["neighbor_id"]
        if not isinstance(neighbor_id, int):
            continue
        phi_Nf = cells[neighbor_id]["phi"]
        Nf_pos = cells[neighbor_id]["centroid"]
        D.append(Nf_pos - G_pos)
        dphi.append(phi_Nf - phi_G)

    # Solve least-squares ∇φ
    D = np.array(D)
    dphi = np.array(dphi)
    grad_phi = np.zeros(3)
    if len(D) >= 3:
        grad_phi, _, _, _ = np.linalg.lstsq(D, dphi, rcond=None)

    # 🔁 Enforce tangency at airfoil surface
    if is_surface and surface_normals:
        avg_n = np.mean(surface_normals, axis=0)
        norm_len = np.linalg.norm(avg_n)
        if norm_len > 0:
            avg_n /= norm_len
            grad_phi -= np.dot(grad_phi, avg_n) * avg_n  # Project to tangent plane

            # Clamp and fix direction if needed
            grad_mag = np.linalg.norm(grad_phi)
            if grad_mag > 1.0:
                grad_phi = grad_phi / grad_mag
            if np.dot(grad_phi, avg_n) < -1e-5:
                print(f"⚠️ Surface centroid {i}: ∇φ pointed into surface. Flattening.")
                grad_phi -= np.dot(grad_phi, avg_n) * avg_n

    cell["U"] = grad_phi

# Detect stagnation points
stagnation_indices = set()
for i, cell in enumerate(cells):
    if np.linalg.norm(cell["U"]) < 1e-3:
        stagnation_indices.add(i)

# -------------------------------
# Solve Aφ = b using PETSc
# -------------------------------
from petsc4py import PETSc
print("\n🚀 Solving refined Laplacian (Aφ = b) — Stabilized Flow Convergence...")

N = len(cells)
comm = PETSc.COMM_WORLD
A = PETSc.Mat().createAIJ([N, N], nnz=10, comm=comm)
A.setUp()
b = PETSc.Vec().createSeq(N)
min_distance = 1e-3

# Assemble system
for i, cell in enumerate(cells):
    row = i
    if i in outer_boundary_cells:
        A.setValue(row, row, 1.0)
        shifted_centroid = cell["centroid"] + np.array([x_shift, 0.0, 0.0])
        b.setValue(row, np.dot(U_infinity, shifted_centroid))
        continue

    diag = 0.0
    for neighbor in cell["neighbors"]:
        nid = neighbor["neighbor_id"]
        if not isinstance(nid, int):
            continue
        face = neighbor["connected_face"]
        A_f = face["area"]
        d = max(neighbor["distance"], min_distance)
        weight = A_f / d
        diag += weight
        A.setValue(row, nid, -weight)
    A.setValue(row, row, diag)

A.assemble()
b.assemble()

# Solver configuration
ksp = PETSc.KSP().create()
ksp.setOperators(A)
ksp.setType('gmres')
ksp.getPC().setType('hypre')
ksp.setTolerances(rtol=1e-10, atol=1e-12, max_it=2000)
ksp.setFromOptions()

# Initialize φ vector
phi_sol = PETSc.Vec().createSeq(N)
for i, cell in enumerate(cells):
    phi_sol.setValue(i, cell["phi"])
phi_sol.assemble()

# Solve system
ksp.solve(b, phi_sol)

if not ksp.is_converged:
    print(f"⚠️ Solver did not converge — Iterations: {ksp.getIterationNumber()} | Residual: {ksp.getResidualNorm():.2e}")
else:
    print(f"✅ Converged in {ksp.getIterationNumber()} iterations | Residual: {ksp.getResidualNorm():.2e}")

# -------------------------------
# Store φ Back
# -------------------------------
phi_array = phi_sol.getArray()
for i in range(N):
    cells[i]["phi"] = phi_array[i]

print("🎯 φ updated — Flow potential converged.")

# -------------------------------
# Recompute ∇φ = ū via Least Squares
# -------------------------------
for i, cell in enumerate(cells):
    if i in outer_boundary_cells:
        cell["U"] = U_infinity.copy()
        continue

    D = []
    dphi = []
    for neighbor in cell["neighbors"]:
        nid = neighbor["neighbor_id"]
        if not isinstance(nid, int):
            continue
        dvec = neighbor["neighbor_xyz"] - cell["centroid"]
        delta_phi = cells[nid]["phi"] - cell["phi"]
        D.append(dvec)
        dphi.append(delta_phi)

    if len(D) >= 3:
        grad_phi, _, _, _ = np.linalg.lstsq(np.array(D), np.array(dphi), rcond=None)
    else:
        grad_phi = np.zeros(3)

    # Enforce tangency if on airfoil
    is_surface = any(face.get("is_surface") for face in [cell["Face1"], cell["Face2"], cell["Face3"], cell["Face4"]])
    if is_surface:
        normals = [face.get(f"normal_from_{i}") for face_key in ["Face1", "Face2", "Face3", "Face4"]
                   if (face := cell[face_key]).get("is_surface")]
        avg_n = np.mean(normals, axis=0)
        norm = np.linalg.norm(avg_n)
        avg_n = avg_n / norm if norm > 0 else avg_n
        grad_phi -= np.dot(grad_phi, avg_n) * avg_n

    cell["U"] = grad_phi

print("✅ Velocity field recomputed — Ready for Plot 2.")

# -------------------------------
# Step 8: Compute Pressure at Each Centroid
# -------------------------------
rho = 1e-6  # kg/mm³ (density of water)
U_inf_magnitude = 300.0  # mm/s

for cell in cells:
    U_local = np.linalg.norm(cell["U"])
    P_cell = 0.5 * rho * (U_inf_magnitude**2 - U_local**2)
    cell["P"] = P_cell

# -------------------------------
# Step 9: Compute Total Pressure Force on Airfoil Surface
# -------------------------------
print("\n🔎 Calculating total pressure force on the airfoil surface...")
F_pressure = np.zeros(3)
surface_face_count = 0

for face in face_lookup.values():
    if face.get("is_surface") and "surface_normal" in face:
        P_sum = sum(cells[cid]["P"] for cid in face["cells"])
        count = len(face["cells"])
        P_avg = P_sum / count if count > 0 else 0.0

        A = face["area"]
        n = face["surface_normal"]
        F_pressure -= P_avg * A * n  # inward pressure
        surface_face_count += 1

drag = np.dot(F_pressure, np.array([1.0, 0.0, 0.0]))
lift = np.dot(F_pressure, np.array([0.0, 0.0, 1.0]))

print(f"🧮 Total Pressure Force (X, Y, Z): {F_pressure}")
print(f"➡️ Drag Force (X): {drag:.6f} N")
print(f"⬆️ Lift Force (Z): {lift:.6f} N")
print(f"🧩 Surface faces processed: {surface_face_count}")


plt.style.use('dark_background')
# --------------------
# Plot 1: Just the Mesh (XZ Slice)
# --------------------
edges_2d_preview = []
for tet in element_node_indices:
    p = node_coords[tet]
    if not (np.all(p[:, 1] > 0) or np.all(p[:, 1] < 0)):
        edges_2d_preview.extend([
            [[p[0][0], p[0][2]], [p[1][0], p[1][2]]],
            [[p[0][0], p[0][2]], [p[2][0], p[2][2]]],
            [[p[0][0], p[0][2]], [p[3][0], p[3][2]]],
            [[p[1][0], p[1][2]], [p[2][0], p[2][2]]],
            [[p[1][0], p[1][2]], [p[3][0], p[3][2]]],
            [[p[2][0], p[2][2]], [p[3][0], p[3][2]]]
        ])

fig0, ax0 = plt.subplots(figsize=(10, 4), dpi=200)
for segment in np.array(edges_2d_preview):
    ax0.plot(*zip(*segment), color='white', linewidth=0.3, alpha=0.5)

ax0.set_aspect('equal')
ax0.set_xlim(box_max[0], box_min[0])
ax0.set_ylim(box_min[2], box_max[2])
ax0.set_xlabel("X (mm)", fontsize=6)
ax0.set_ylabel("Z (mm)", fontsize=6)
ax0.set_title("Initial Mesh Geometry (XZ Slice)", fontsize=8)
plt.tick_params(labelsize=6)
plt.tight_layout()

# --------------------
# Plot 2: Velocity Vectors Colored by Magnitude
# --------------------
fig4, ax4 = plt.subplots(figsize=(10, 4), dpi=200)

U_vectors = np.array([cell["U"] for cell in cells])
U_magnitudes = np.linalg.norm(U_vectors, axis=1)
real_centroids = np.array([cell["centroid"] for cell in cells])
x_real = real_centroids[:, 0]
z_real = real_centroids[:, 2]

norm = Normalize(vmin=0.0, vmax=600.0)
cmap = colormaps["turbo"]
U_xz = U_vectors[:, [0, 2]]
U_x, U_z = U_xz[:, 0], U_xz[:, 1]

# 🎯 All velocity vectors
ax4.quiver(
    x_real, z_real, U_x, U_z, U_magnitudes,
    cmap=cmap, norm=norm,
    angles='xy', scale_units='xy', scale=1000.0,
    width=0.002, zorder=2
)

# 🧵 Surface highlight
surface_centroids = {cid for face in face_lookup.values() if face.get("is_surface") for cid in face["cells"]}
if surface_centroids:
    surface_indices = sorted(surface_centroids)
    highlight_xyz = np.array([cells[i]["centroid"] for i in surface_indices])
    highlight_U = np.array([cells[i]["U"] for i in surface_indices])
    highlight_mags = np.linalg.norm(highlight_U, axis=1)
    highlight_x = highlight_xyz[:, 0]
    highlight_z = highlight_xyz[:, 2]
    highlight_Ux = highlight_U[:, 0]
    highlight_Uz = highlight_U[:, 2]

    ax4.quiver(
        highlight_x, highlight_z, highlight_Ux, highlight_Uz, highlight_mags,
        cmap=cmap, norm=norm,
        angles='xy', scale_units='xy', scale=1000.0,
        width=0.0035, edgecolor='black', linewidth=0.2, zorder=10
    )

# 🧩 Overlay mesh
for segment in np.array(edges_2d):
    ax4.plot(*zip(*segment), color='black', linewidth=0.3, alpha=0.5, zorder=1)

# 🎨 Colorbar
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax4)
cbar.set_label("‖ū‖ Velocity Magnitude", fontsize=6)

# 📏 Formatting
ax4.set_aspect('equal')
ax4.set_xlim(box_max[0], box_min[0])
ax4.set_ylim(box_min[2], box_max[2])
ax4.set_title("Velocity Field (‖ū = ∇φ‖) — Surface Vectors Highlighted", fontsize=8)
ax4.set_xlabel("X (mm)", fontsize=6)
ax4.set_ylabel("Z (mm)", fontsize=6)
plt.tick_params(labelsize=6)
plt.tight_layout()

# -------------------------------
# Plot 3: Pressure Field (Centroids Colored by Pressure)
# -------------------------------
fig5, ax5 = plt.subplots(figsize=(10, 4), dpi=200)

# Extract XZ centroid coordinates and pressures
centroids = np.array([cell["centroid"] for cell in cells])
x_centroids = centroids[:, 0]
z_centroids = centroids[:, 2]
pressures = np.array([cell["P"] for cell in cells])

# Colormap
norm_P = Normalize(vmin=-np.max(pressures), vmax=np.max(pressures))
pressure_cmap = colormaps["plasma"]

# 🎯 All centroids (background)
scatter = ax5.scatter(
    x_centroids, z_centroids, c=pressures,
    cmap=pressure_cmap, norm=norm_P,
    s=2.0, zorder=2
)

# 🧵 Highlight surface centroids
surface_centroids = {cid for face in face_lookup.values() if face.get("is_surface") for cid in face["cells"]}
if surface_centroids:
    surface_indices = sorted(surface_centroids)
    highlight_xyz = np.array([cells[i]["centroid"] for i in surface_indices])
    highlight_pressures = np.array([cells[i]["P"] for i in surface_indices])
    ax5.scatter(
        highlight_xyz[:, 0], highlight_xyz[:, 2],
        c=highlight_pressures, cmap=pressure_cmap, norm=norm_P,
        s=8.0, edgecolors='black', linewidths=0.3, zorder=10
    )

# 🧩 Mesh overlay
for segment in np.array(edges_2d):
    ax5.plot(*zip(*segment), color='black', linewidth=0.3, alpha=0.5, zorder=1)

# 🎨 Colorbar
sm_pressure = plt.cm.ScalarMappable(cmap=pressure_cmap, norm=norm_P)
sm_pressure.set_array([])
cbar_pressure = plt.colorbar(sm_pressure, ax=ax5)
cbar_pressure.set_label("Static Pressure (Pa)", fontsize=6)

# 📏 Formatting
ax5.set_aspect('equal')
ax5.set_xlim(box_max[0], box_min[0])
ax5.set_ylim(box_min[2], box_max[2])
ax5.set_title("Pressure Field — Surface Highlighted", fontsize=8)
ax5.set_xlabel("X (mm)", fontsize=6)
ax5.set_ylabel("Z (mm)", fontsize=6)
plt.tick_params(labelsize=6)

# ➕ Add Lift Arrow
surface_xyz = np.array([cells[i]["centroid"] for i in surface_indices])
center_x = np.mean(surface_xyz[:, 0])
center_z = np.mean(surface_xyz[:, 2])
arrow_scale = 100.0  # adjust for display

lift_vec = np.array([0.0, 0.0, lift]) * arrow_scale
ax5.arrow(center_x, center_z, lift_vec[0], lift_vec[2],
          head_width=0.8, head_length=1.5, fc='black', ec='black',
          linewidth=1.0, zorder=15)
ax5.text(center_x + lift_vec[0] * 1.2, center_z + lift_vec[2] * 1.2,
         'Lift', fontsize=6, color='black')

# 🧭 Final touches
ax5.legend(fontsize=5)
plt.tight_layout()

print("✅ Plot 3 done — Static pressure field colored on centroids.")

# -------------------------------
# Plot 4: 3D Surface Velocity Vectors (Colored by Magnitude)
# -------------------------------
from mpl_toolkits.mplot3d import Axes3D

fig6 = plt.figure(figsize=(10, 6), dpi=200)
ax6 = fig6.add_subplot(111, projection='3d')

# Extract surface centroids and velocity vectors
surface_xyz = np.array([cells[i]["centroid"] for i in surface_indices])
surface_U = np.array([cells[i]["U"] for i in surface_indices])
U_mags = np.linalg.norm(surface_U, axis=1)

# Normalize and extract components
x, y, z = surface_xyz[:, 0], surface_xyz[:, 1], surface_xyz[:, 2]
u, v, w = surface_U[:, 0], surface_U[:, 1], surface_U[:, 2]

# Colormap setup
norm3d = Normalize(vmin=0.0, vmax=600.0)
cmap3d = colormaps["turbo"]
colors = cmap3d(norm3d(U_mags))

# Plot each arrow individually with its color
for xi, yi, zi, ui, vi, wi, ci in zip(x, y, z, u, v, w, colors):
    ax6.quiver(xi, yi, zi, ui, vi, wi, length=2.5, normalize=True, color=ci, linewidth=0.6)

# 3D Colorbar using proxy scalar mappable
sm3d = plt.cm.ScalarMappable(cmap=cmap3d, norm=norm3d)
sm3d.set_array([])
cbar3d = fig6.colorbar(sm3d, ax=ax6, shrink=0.75)
cbar3d.set_label("‖ū‖ Velocity Magnitude", fontsize=6)

# Axis cleanup for Plot 4
ax6.xaxis.pane.fill = False
ax6.yaxis.pane.fill = False
ax6.zaxis.pane.fill = False

ax6.grid(False)
ax6.set_xticks([])
ax6.set_yticks([])
ax6.set_zticks([])

ax6.set_xlabel("")
ax6.set_ylabel("")
ax6.set_zlabel("")
ax6.set_title("3D Airfoil Surface Velocity Vectors", fontsize=10)

ax6.xaxis.line.set_linewidth(0.5)
ax6.yaxis.line.set_linewidth(0.5)
ax6.zaxis.line.set_linewidth(0.5)

ax6.view_init(elev=25, azim=135)
ax6.set_box_aspect([1, 0.4, 0.4])
plt.tight_layout()

print("🌈 Plot 4 rendered — 3D surface vectors scaled and color-mapped by velocity magnitude.")

print("🌀 Plot 4 done — 3D surface velocity vector field displayed.")

# -------------------------------
# Plot 4B: 3D Surface Centroids Colored by Pressure (Same as Plot 3)
# -------------------------------
fig6b = plt.figure(figsize=(10, 6), dpi=200)
ax6b = fig6b.add_subplot(111, projection='3d')

# Reuse from Plot 3:
# surface_indices, highlight_xyz, highlight_pressures, pressure_cmap, norm_P

# Extract XYZ coordinates from surface centroids
x, y, z = highlight_xyz[:, 0], highlight_xyz[:, 1], highlight_xyz[:, 2]

# Plot scatter of surface centroids colored by pressure
sc = ax6b.scatter(x, y, z, c=highlight_pressures, cmap=pressure_cmap, norm=norm_P, s=8)

# Colorbar
cbar6b = fig6b.colorbar(sc, ax=ax6b, shrink=0.75)
cbar6b.set_label("Surface Pressure", fontsize=6)

# Axis cleanup for Plot 4B
ax6b.xaxis.pane.fill = False
ax6b.yaxis.pane.fill = False
ax6b.zaxis.pane.fill = False

ax6b.grid(False)

ax6b.set_xticks([])
ax6b.set_yticks([])
ax6b.set_zticks([])

ax6b.set_xlabel("")
ax6b.set_ylabel("")
ax6b.set_zlabel("")
ax6b.set_title("3D Surface Centroids Colored by Pressure", fontsize=10)

ax6.xaxis.line.set_linewidth(0.5)
ax6.yaxis.line.set_linewidth(0.5)
ax6.zaxis.line.set_linewidth(0.5)

ax6b.view_init(elev=25, azim=135)
ax6b.set_box_aspect([1, 0.4, 0.4])
plt.tight_layout()

print("🎯 Plot 4B rendered — 3D surface centroids color-mapped by pressure.")
plt.show()
