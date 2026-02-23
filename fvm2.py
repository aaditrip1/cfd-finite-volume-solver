import trimesh
import numpy as np
import matplotlib.pyplot as plt
import gmsh
import tempfile
import os
import time
import random
from matplotlib import colormaps
from matplotlib.colors import Normalize
import matplotlib
matplotlib.use("TkAgg")
import open3d as o3d
import math
from petsc4py import PETSc
import pandas as pd
# --------------------
# Load STEP File
# --------------------
step_file_path = "/home/aadit/PycharmProjects/potentialflowcomplexgeometries/M2.STEP"
if not os.path.isfile(step_file_path):
    raise FileNotFoundError(f"❌ STEP file not found at: {step_file_path}")

print("📦 Loading STEP geometry into GMSH...")
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 1)  # print log to console
gmsh.open(step_file_path)  # ✅ direct STEP import — no mesh conversion needed

# --------------------
# Synchronize the geometry model
# --------------------
gmsh.model.geo.synchronize()

print("🛑 STEP file loaded. Opening GMSH GUI for inspection...")
#gmsh.fltk.run()  # 👈 opens the GMSH GUI — you can rotate, zoom, and inspect

# --------------------
# Center and Flip STEP Model (Safe method)
# --------------------
entities = gmsh.model.getEntities(3)  # 3 = volume
if not entities:
    raise RuntimeError("❌ No volume entities found in STEP model.")

# Step 1: Get bounding box and compute center
bbox = gmsh.model.getBoundingBox(entities[0][0], entities[0][1])
for dim, tag in entities[1:]:
    bb = gmsh.model.getBoundingBox(dim, tag)
    bbox = [
        min(bbox[0], bb[0]), min(bbox[1], bb[1]), min(bbox[2], bb[2]),
        max(bbox[3], bb[3]), max(bbox[4], bb[4]), max(bbox[5], bb[5])
    ]
center = [(bbox[0] + bbox[3]) / 2, (bbox[1] + bbox[4]) / 2, (bbox[2] + bbox[5]) / 2]

# Step 2: Translate model to origin
gmsh.model.occ.translate(entities, -center[0], -center[1], -center[2])

# Step 3: Rotate 180° around Z axis (flip X direction)
gmsh.model.occ.rotate(entities, 0, 0, 0, 0, 0, 1, math.pi)

gmsh.model.occ.synchronize()

print("🛑 Model paused for inspection post centering...")
#gmsh.fltk.run()  # 👈 Inspect orientation and placement in GMSH GUI

# --------------------
# Create Outer Box in GMSH
# --------------------
print("📦 Creating outer bounding box in GMSH...")

# Define box limits
box_min = np.array([-50.0, -20.0, -20.0])
box_max = np.array([ 50.0,  20.0,  20.0])

# Unpack limits for GMSH box creation
x_min, y_min, z_min = box_min
x_max, y_max, z_max = box_max

box_tag = gmsh.model.occ.addBox(
    x_min,
    y_min,
    z_min,
    x_max - x_min,
    y_max - y_min,
    z_max - z_min
)

gmsh.model.occ.synchronize()

print("🛑 Checking outer domain..")
#gmsh.fltk.run()  # 👈 Inspect orientation and placement in GMSH GUI

# --------------------
# Structured Mesh Generation Between STEP Model and Outer Box
# --------------------
print("⏱ Starting structured mesh generation with gradual density...")
start_time = time.time()

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 1)  # ✅ Print logs to screen
gmsh.model.occ.synchronize()

# --------------------
# STEP Surface Distance Field for Gradual Refinement
# --------------------

entities_2D = gmsh.model.getEntities(dim=2)
airfoil_surface_tags = []
for dim, tag in entities_2D:
    bbox = gmsh.model.getBoundingBox(dim, tag)
    diag = ((bbox[3] - bbox[0])**2 + (bbox[4] - bbox[1])**2 + (bbox[5] - bbox[2])**2)**0.5
    if diag < 50:  # Adjust threshold based on geometry scale
        airfoil_surface_tags.append(tag)
        print(f"Likely airfoil surface: tag={tag}, diag={diag:.2f}")

model_surfaces = []
box_surfaces = []

# Identify STEP model volume (not the outer box)
volumes = gmsh.model.getEntities(3)
model_volumes = [v for v in volumes if v[1] != box_tag]

# Get boundary faces of the model only
model_faces = gmsh.model.getBoundary(model_volumes, oriented=False, combined=False)
model_surfaces = [tag for (dim, tag) in model_faces if dim == 2]

# Get outer box faces (all other surfaces not in model_surfaces)
all_surfaces = [tag for (dim, tag) in gmsh.model.getEntities(2)]
box_surfaces = list(set(all_surfaces) - set(model_surfaces))

field_dist = gmsh.model.mesh.field.add("Distance")
gmsh.model.mesh.field.setNumbers(field_dist, "FacesList", model_surfaces)

field_size = gmsh.model.mesh.field.add("Threshold")
gmsh.model.mesh.field.setNumber(field_size, "InField", field_dist)
gmsh.model.mesh.field.setNumber(field_size, "SizeMin", 0.5)
gmsh.model.mesh.field.setNumber(field_size, "SizeMax", 8.0)
gmsh.model.mesh.field.setNumber(field_size, "DistMin", 1.0)
gmsh.model.mesh.field.setNumber(field_size, "DistMax", 30.0)
gmsh.model.mesh.field.setAsBackgroundMesh(field_size)


# --- 1) Build a map from face_tag → parent volume tag(s) ---
parent_map = {}
for dim, volTag in model_volumes:
    # get the faces on this volume
    for (fDim, fTag) in gmsh.model.getBoundary([(3, volTag)], oriented=False, combined=False):
        if fDim == 2:
            parent_map.setdefault(fTag, []).append(volTag)

# --- 2) Gather our rows ---
rows = []
for faceTag in model_surfaces:
    # look up which volume(s) this face belongs to
    parents = parent_map.get(faceTag, [])
    # grab its bounding box [xmin, ymin, zmin, xmax, ymax, zmax]
    bb = gmsh.model.getBoundingBox(2, faceTag)
    rows.append({
        "face_tag": faceTag,
        "parent_volume_tags": ";".join(map(str, parents)),
        "x_min": bb[0], "y_min": bb[1], "z_min": bb[2],
        "x_max": bb[3], "y_max": bb[4], "z_max": bb[5],
    })

# --- 3) Dump to CSV for inspection ---
df = pd.DataFrame(rows)
#df.to_csv("model_surface_faces.csv", index=False)
print("✅ Wrote model_surface_faces.csv with", len(rows), "rows")

# --------------------
# GMSH Mesh Settings
# --------------------
gmsh.option.setNumber("Mesh.Algorithm3D", 1)
gmsh.option.setNumber("Mesh.Smoothing", 0)
gmsh.option.setNumber("Mesh.Optimize", 0)
gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 8.0)
gmsh.option.setNumber("Mesh.OptimizeNetgen", 0)
gmsh.option.setNumber("Mesh.HighOrderOptimize", 0)
gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.5)
gmsh.option.setNumber("Mesh.CharacteristicLengthExtendFromBoundary", 0)
gmsh.option.setNumber("Mesh.CharacteristicLengthFromPoints", 0)
gmsh.option.setNumber("Mesh.CharacteristicLengthFromCurvature", 0)

# --------------------
# Build Volume Between Surfaces
# --------------------
surface_loop = gmsh.model.geo.addSurfaceLoop(model_surfaces + box_surfaces)
gmsh.model.geo.addVolume([surface_loop])
gmsh.model.geo.synchronize()

# --------------------
# Generate Mesh
# --------------------
try:
    gmsh.model.mesh.generate(3)
    #gmsh.fltk.run()
except Exception as e:
    print(f"❌ Mesh generation failed: {e}")
    gmsh.finalize()
    raise

# --------------------
# Extract Mesh Data
# --------------------
node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
node_coords = node_coords.reshape(-1, 3)

try:
    element_node_tags = gmsh.model.mesh.getElementsByType(4)[1].reshape(-1, 4)
    element_node_indices = element_node_tags - 1
except IndexError:
    print("⚠️ No tetrahedral elements found.")
    element_node_indices = np.zeros((0, 4), dtype=int)

print(f"✅ Structured meshing complete. Time elapsed: {time.time() - start_time:.2f} seconds")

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
    ax0.plot(*zip(*segment), color='black', linewidth=0.3, alpha=0.5)

ax0.set_aspect('equal')
ax0.set_xlim(box_max[0], box_min[0])
ax0.set_ylim(box_min[2], box_max[2])
ax0.set_xlabel("X (mm)", fontsize=6)
ax0.set_ylabel("Z (mm)", fontsize=6)
ax0.set_title("Initial Mesh Geometry (XZ Slice)", fontsize=8)
plt.tick_params(labelsize=6)
plt.tight_layout()

# --------------------
# Surface Face Detection (Model vs Outer Box)
# --------------------
surface_faces_set = set()  # Store surface faces for the model
all_surface_faces_set = set()  # Store all surface faces (model + box)

# Identify all volume regions (dim = 3)
volumes = gmsh.model.getEntities(3)
model_volumes = []
box_volumes = []

# Classify each volume based on bounding box size
for dim, tag in volumes:
    bbox = gmsh.model.getBoundingBox(dim, tag)
    diag = np.linalg.norm(np.array(bbox[3:]) - np.array(bbox[:3]))
    if diag < 100:  # 🔧 Adjust based on your STL scale
        model_volumes.append((dim, tag))  # Model volumes
    else:
        box_volumes.append((dim, tag))  # Outer box volumes

# Retrieve surface faces for model volumes
model_faces = gmsh.model.getBoundary(model_volumes, oriented=False, combined=False)
model_surface_faces = [tag for (dim, tag) in model_faces if dim == 2]

# Retrieve surface faces for box volumes
box_faces = gmsh.model.getBoundary(box_volumes, oriented=False, combined=False)
box_surface_faces = [tag for (dim, tag) in box_faces if dim == 2]

# Extract triangle connectivity for model surface and ensure proper normal direction
for tri_tag in model_surface_faces:
    try:
        elem_types, _, elem_nodes = gmsh.model.mesh.getElements(2, tri_tag)
        for etype, nodes in zip(elem_types, elem_nodes):
            if etype == 2:  # triangle
                tris = np.array(nodes).reshape(-1, 3)
                for tri in tris:
                    # Add the model surface faces to the set
                    surface_faces_set.add(frozenset(tri - 1))  # 0-based indexing

                    # Compute normals for model surfaces to ensure correct boundary conditions
                    coords = node_coords[tri]
                    v1 = coords[1] - coords[0]
                    v2 = coords[2] - coords[0]
                    normal = np.cross(v1, v2)
                    norm_length = np.linalg.norm(normal)
                    if norm_length > 0:
                        normal /= norm_length  # Normalize the normal

                    # Ensure the normal is pointing outward from the model
                    centroid = np.mean(coords, axis=0)
                    to_mid = centroid - node_coords.mean(axis=0)
                    if np.dot(normal, to_mid) < 0:
                        normal = -normal

                    # Store the computed normal for use later in the boundary conditions
                    all_surface_faces_set.add(frozenset(tri - 1))  # Add to all surface faces set
                    # Optionally, store the normal in a separate dictionary for later use

    except Exception as e:
        print(f"⚠️ Error processing surface face {tri_tag}: {e}")
        continue

# Extract triangle connectivity for outer box surface and ensure proper normal direction
for tri_tag in box_surface_faces:
    try:
        elem_types, _, elem_nodes = gmsh.model.mesh.getElements(2, tri_tag)
        for etype, nodes in zip(elem_types, elem_nodes):
            if etype == 2:  # triangle
                tris = np.array(nodes).reshape(-1, 3)
                for tri in tris:
                    # Add the box surface faces to the set
                    all_surface_faces_set.add(frozenset(tri - 1))  # 0-based indexing

                    # Compute normals for box surfaces
                    coords = node_coords[tri]
                    v1 = coords[1] - coords[0]
                    v2 = coords[2] - coords[0]
                    normal = np.cross(v1, v2)
                    norm_length = np.linalg.norm(normal)
                    if norm_length > 0:
                        normal /= norm_length  # Normalize the normal

                    # Ensure the normal is pointing outward for the outer box
                    centroid = np.mean(coords, axis=0)
                    to_mid = centroid - node_coords.mean(axis=0)
                    if np.dot(normal, to_mid) < 0:
                        normal = -normal

    except Exception as e:
        print(f"⚠️ Error processing surface face {tri_tag}: {e}")
        continue

# ✅ All surface faces are now classified and ready for boundary condition enforcement

# ✅ All surface sets are now ready for tagging
gmsh.finalize()

# --------------------
# Data Construction (Centroids, Faces, Normals, Areas)
# --------------------
cells = []
face_lookup = {}
edges_2d = []
red_face_midpoints = []
yellow_centroids = []

#CHECK
U_inf = 300.0                 # mm/s
U_inf_vec = np.array([U_inf, 0.0, 0.0])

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
            is_model_surface = key in surface_faces_set
            is_outer_only = key in all_surface_faces_set and not is_model_surface

            face_lookup[key] = {
                "midpoint": midpoint,
                "area": area,
                "is_surface": is_model_surface,
                "is_outer_boundary": is_outer_only,
                "cells": []
            }
            if is_model_surface:
                face_lookup[key]["surface_normal"] = -normal
            if is_outer_only:
                face_lookup[key]["outsidesurfacenormals"] = []

        face_data = face_lookup[key]
        face_data[f"normal_from_{cell_index}"] = normal
        face_data["cells"].append(cell_index)
        if "outsidesurfacenormals" in face_data:
            face_data["outsidesurfacenormals"].append(normal)

        face_refs.append(face_data)

    # Initial velocity: start at free‐stream
    U = U_inf_vec.copy()

    # Project U to be tangent to airfoil surface
    for face in face_refs:
        normal_key = f"normal_from_{cell_index}"
        if face.get("is_surface"):
            n = face[normal_key]
#            print(normal_key, "→", n, " (||n|| =", np.linalg.norm(n), ")")
            U_normal_component = np.dot(U, n) * n
            U = U - U_normal_component
#            print(f"[DEBUG] Cell {cell_index} initial U after projection: {U}, |U|={np.linalg.norm(U):.4f}")

    # ✅ Compute volume using scalar triple product
    a, b, c, d = p
    v1 = b - a
    v2 = c - a
    v3 = d - a
    volume = abs(np.dot(v1, np.cross(v2, v3))) / 6.0

    # Store all cell data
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
        "phi": 0.0  # ✅ Scalar potential
    }
    cells.append(cell)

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

import pprint
print("▶ cells[28] at before Neighborhood detection:")
pprint.pprint(cells[28]["U"])

print("▶ cells[27] at before Neighborhood detection:")
pprint.pprint(cells[27]["U"])

print("▶ cells[0] at before Neighborhood detection:")
pprint.pprint(cells[0]["U"])

# Optional helper: check if surface
def is_surface_cell(cell):
    for k in ["Face1", "Face2", "Face3", "Face4"]:
        face = cell.get(k)
        if face and face.get("is_surface"):
            return True
    return False

cell_records = []

for i, cell in enumerate(cells):
    centroid = cell["centroid"]
    phi_b = cell.get("phi", 0.0)
    U_b = np.array(cell.get("U", [0.0, 0.0, 0.0]))
    is_surf = is_surface_cell(cell)

    cell_records.append({
        "cell_id": i,
        "x": centroid[0],
        "y": centroid[1],
        "z": centroid[2],
        "phi_before": phi_b,
        "Ux_before": U_b[0],
        "Uy_before": U_b[1],
        "Uz_before": U_b[2],
        "U_mag_before": np.linalg.norm(U_b),
        "is_surface": is_surf
    })

cell_df = pd.DataFrame(cell_records)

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
            "connected_face": face   # ✅ key addition
        })

        c2["neighbors"].append({
            "neighbor_id": id1,
            "neighbor_xyz": c1["centroid"],
            "distance": dist21,
            "direction": dir21,
            "connected_face": face   # ✅ key addition
        })

# --------------------
# Outer Boundary Cell Tagging
# --------------------
outer_boundary_cells = set()
for i, cell in enumerate(cells):
    for face in [cell["Face1"], cell["Face2"], cell["Face3"], cell["Face4"]]:
        if face.get("is_outer_boundary"):
            outer_boundary_cells.add(i)
            break

# --------------------
# Ghost Centroid Creation (linked to faces)
# --------------------
# --------------------
# Ghost Centroid Creation (linked to faces)
# --------------------
ghost_cells = []

for cell_index, cell in enumerate(cells):
    face_keys = ["Face1", "Face2", "Face3", "Face4"]
    for face_key in face_keys:
        face = cell[face_key]

        if len(face["cells"]) == 1:  # Boundary face
            normal = face.get(f"normal_from_{cell_index}", np.zeros(3))
            midpoint = face["midpoint"]

            vec_to_mid = midpoint - cell["centroid"]
            mirror_vec = 2 * np.dot(vec_to_mid, normal) * normal
            ghost_centroid = cell["centroid"] + mirror_vec

            is_airfoil_face = face.get("is_surface", False)

            # 🔍 DEBUG: Print real cell and its ghost centroid
            if is_airfoil_face:
                # 🔍 DEBUG: Print real cell and its ghost centroid only for surface cells
                print(f"\n🔵 Real Cell {cell_index}")
                print(f"  Centroid: {cell['centroid']}")
                print(f"  Face Midpoint: {midpoint}")
                print(f"  Face Normal: {normal}")
                print(f"  ➤ Ghost Centroid: {ghost_centroid}")
                print(f"  Surface Type: airfoil")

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

            # Add ghost as neighbor
            dist = np.linalg.norm(cell["centroid"] - ghost_centroid)
            dir_vec = (ghost_centroid - cell["centroid"]) / dist if dist > 0 else np.zeros(3)

            # 🔍 DEBUG: Neighbor assignment trace
#            print(f"  ➕ Assigned Ghost as Neighbor {len(ghost_cells)-1}")
#            print(f"     Distance: {dist:.4f}")
#            print(f"     Direction: {dir_vec}")

            cell["neighbors"].append({
                "neighbor_id": f"ghost_{len(ghost_cells)-1}",
                "neighbor_xyz": ghost_centroid,
                "distance": dist,
                "direction": dir_vec,
                "connected_face": face
            })

            # ✅ DEBUG: After ghost is added, print all neighbor IDs for surface cells
            if is_airfoil_face:
                neighbor_ids = [n["neighbor_id"] for n in cell["neighbors"]]
                print(f"\n📌 Surface Cell {cell_index}")
#                print(f"  ➕ Added Ghost: {ghost_id}")
                print(f"  🧭 All Neighbors Now: {neighbor_ids}")

# --------------------
# Total Volume Check
# --------------------
total_volume = sum(cell["volume"] for cell in cells)
print(f"🧊 Total volume of all tetrahedra (centroids): {total_volume:.6f} mm³")



# --------------------
# Step 6: Assign Initial φ = U · x (With Proper Shift to Orient Flow)
# --------------------
U_infinity = np.array([-U_inf, 0.0, 0.0])  # Inflow direction
outer_boundary_cells = set()

# Shift the φ field so that φ = 0 begins at the inlet (left side of domain)
x_shift = -box_max[0]  # Ensure inlet φ starts at 0

for i, cell in enumerate(cells):
    # Apply spatial shift to center inlet at φ = 0
    shifted_centroid = cell["centroid"] + np.array([x_shift, 0.0, 0.0])
    cell["phi"] = np.dot(U_infinity, shifted_centroid)

    # Identify outer boundary cells (non-surface with outer normals)
    for face in [cell["Face1"], cell["Face2"], cell["Face3"], cell["Face4"]]:
        if not face.get("is_surface") and "outsidesurfacenormals" in face:
            outer_boundary_cells.add(i)
            break

import pprint
print("▶ cells[28] at before Gradient:")
pprint.pprint(cells[28]["U"])
print("▶ cells[27] at before Gradient:")
pprint.pprint(cells[27]["U"])
print("▶ cells[0] at before Gradient:")
pprint.pprint(cells[0]["U"])
print("▶ φ[28] before solve:", cells[28]["phi"])
print("▶ φ[27] before solve:", cells[28]["phi"])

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
            continue  # Only real cells

        phi_Nf = cells[neighbor_id]["phi"]
        Nf_pos = cells[neighbor_id]["centroid"]

        dvec = Nf_pos - G_pos
        delta_phi = phi_Nf - phi_G

        D.append(dvec)
        dphi.append(delta_phi)

    # Solve least-squares ∇φ
    D = np.array(D)
    dphi = np.array(dphi)

#    if len(D) < 3:
#        print(f"⚠️ Cell {i} has only {len(D)} usable neighbors.")

    if len(D) >= 3:
        grad_phi, _, _, _ = np.linalg.lstsq(D, dphi, rcond=None)
    else:
        grad_phi = np.zeros(3)

    # 🔁 Enforce tangency at airfoil surface
    if is_surface and surface_normals:
        avg_n = np.mean(surface_normals, axis=0)
        norm_len = np.linalg.norm(avg_n)
        if norm_len > 0:
            avg_n /= norm_len

            # Project ∇φ to tangent plane
            grad_phi -= np.dot(grad_phi, avg_n) * avg_n

            # Clamp if excessive
            grad_mag = np.linalg.norm(grad_phi)
            if grad_mag > 1.0:
                grad_phi = (grad_phi / grad_mag) * 1.0

            # Flatten back into surface if pointing wrong way
            if np.dot(grad_phi, avg_n) < -1e-5:
                print(f"⚠️ Surface centroid {i}: ∇φ pointed into surface. Flattening.")
                grad_phi -= np.dot(grad_phi, avg_n) * avg_n

#            print("\n▶ ∇φ samples for cell 27:")
#            for nb in cells[27]["neighbors"]:
#                nid = nb["neighbor_id"]
#                delta_phi = cells[nid]["phi"] - cells[27]["phi"]
#                print(f"    φ[{nid}] - φ[27] = {delta_phi:.6f}")                

    cell["U"] = grad_phi

stagnation_indices = set()
for i, cell in enumerate(cells):
    if np.linalg.norm(cell["U"]) < 1e-3:  # adjust threshold if needed
        stagnation_indices.add(i)


print("\n🚀 Solving refined Laplacian (Aφ = b) — Stabilized Flow Convergence...")

N = len(cells)
comm = PETSc.COMM_WORLD
A = PETSc.Mat().createAIJ([N, N], nnz=10, comm=comm)
A.setUp()

b = PETSc.Vec().createSeq(N)

min_distance = 1e-3

# -------------------------------
# Assemble Aφ = b
# -------------------------------
# -------------------------------
# Identify Surface & Outer‐Boundary Cells
# -------------------------------
surface_cells = {
    cid
    for face in face_lookup.values() if face.get("is_surface")
    for cid in face["cells"]
}

# Precompute φ targets
phi_surface = {
    i: float(np.dot(U_infinity, cells[i]["centroid"]))
    for i in surface_cells
}
phi_outer = {
    i: float(np.dot(U_infinity,
                    cells[i]["centroid"] + np.array([x_shift, 0, 0])))
    for i in outer_boundary_cells
}

# -------------------------------
# Assemble A φ = b with Dirichlet BCs
# -------------------------------
N = len(cells)
comm = PETSc.COMM_WORLD
A = PETSc.Mat().createAIJ([N, N], nnz=10, comm=comm)
A.setUp()
b = PETSc.Vec().createSeq(N)

min_dist = 1e-3

for i, cell in enumerate(cells):
    # 1) Airfoil surface Dirichlet
    if i in surface_cells:
        A.setValue(i, i, 1.0)
        b.setValue(i, phi_surface[i])
        continue

    # 2) Outer boundary Dirichlet
    if i in outer_boundary_cells:
        A.setValue(i, i, 1.0)
        b.setValue(i, phi_outer[i])
        continue

    # 3) Interior Laplacian‐type stencil
    diag = 0.0
    for nb in cell["neighbors"]:
        nid = nb["neighbor_id"]
        if not isinstance(nid, int):
            continue
        w = nb["connected_face"]["area"] / max(nb["distance"], min_dist)
        diag += w
        A.setValue(i, nid, -w)
    A.setValue(i, i, diag)

A.assemble()
b.assemble()

# -------------------------------
# Solve with PETSc
# -------------------------------
ksp = PETSc.KSP().create()
ksp.setOperators(A)
ksp.setType('gmres')
ksp.getPC().setType('jacobi')
ksp.setTolerances(rtol=1e-10, atol=1e-12, max_it=2000)
ksp.setFromOptions()

phi_sol = PETSc.Vec().createSeq(N)
for i, cell in enumerate(cells):
    phi_sol.setValue(i, cell["phi"])
phi_sol.assemble()

ksp.solve(b, phi_sol)
if not ksp.is_converged:
    print(f"⚠️ Solver did not converge — Iterations: {ksp.getIterationNumber()} | Residual: {ksp.getResidualNorm():.2e}")
else:
    print(f"✅ Converged in {ksp.getIterationNumber()} iterations | Residual: {ksp.getResidualNorm():.2e}")

print("▶ φ[28] after solve:", phi_sol.getValue(28))
print("▶ φ[27] after solve:", phi_sol.getValue(27))

import pprint
print("▶ cells[28] at after solve:")
pprint.pprint(cells[28]["U"])
print("▶ cells[27] at after solvet:")
pprint.pprint(cells[27]["U"])
print("▶ cells[0] at after solve:")
pprint.pprint(cells[0]["U"])

# Store new φ
phi_arr = phi_sol.getArray()
for i in range(N):
    cells[i]["phi"] = phi_arr[i]

# -------------------------------
# Recompute U = ∇φ via Least Squares + Tangency
# -------------------------------
print("🔧 Recomputing velocity U = ∇φ ...")
for i, cell in enumerate(cells):
    # Outer boundary: forced freestream
    if i in outer_boundary_cells:
        cell["U"] = U_infinity.copy()
        continue

    # Build neighbor stencil
    D, dphi = [], []
    for nb in cell["neighbors"]:
        nid = nb["neighbor_id"]
        if not isinstance(nid, int):
            continue
        D.append(nb["neighbor_xyz"] - cell["centroid"])
        dphi.append(cells[nid]["phi"] - cell["phi"])

    if len(D) >= 3:
        grad_phi, *_ = np.linalg.lstsq(np.array(D), np.array(dphi), rcond=None)
    else:
        grad_phi = np.zeros(3)

    # If surface, enforce tangency to averaged normal
    if i in surface_cells:
        normals = [
            face[f"normal_from_{i}"]
            for face in (cell["Face1"], cell["Face2"], cell["Face3"], cell["Face4"])
            if face.get("is_surface")
        ]
        avg_n = np.mean(normals, axis=0)
        nrm = np.linalg.norm(avg_n)
        if nrm > 0:
            avg_n /= nrm
            grad_phi -= np.dot(grad_phi, avg_n) * avg_n

    cell["U"] = grad_phi

print("✅ Velocity field recomputed — Ready to plot.")

print("✅ Quick‐fix applied: surface cells now carry tangential freestream U.")

print("✅ Velocity field recomputed — Ready for Plot 2.")

import pprint
print("▶ cells[28]["U"] at before STEP 8:")
pprint.pprint(cells[28]["U"])
print("▶ cells[27]["U"] at before STEP 8:")
pprint.pprint(cells[27]["U"])
print("▶ cells[0]["U"] at before STEP 8:")
pprint.pprint(cells[0]["U"])

# -------------------------------
# Step 8: Compute Pressure at Each Centroid (with debug + 8 surface samples)
# -------------------------------

# Constants
rho = 1e-6  # kg/mm³ (density of water)
U_inf_magnitude = U_inf  # mm/s (freestream velocity)

# Calculate pressure for all cells
for i, cell in enumerate(cells):
    U_local = np.linalg.norm(cell["U"])
    P_cell = 0.5 * rho * (U_inf_magnitude**2 - U_local**2)
    cell["P"] = P_cell

import pprint
print("▶ cells[28]["U"] at before STEP 9:")
pprint.pprint(cells[28]["U"])

# -------------------------------
# Step 9: Compute Total Pressure Force on Airfoil Surface
# -------------------------------

print("\n🔎 Calculating total pressure force on the airfoil surface...")

F_pressure = np.zeros(3)
surface_face_count = 0

for face in face_lookup.values():
    if face.get("is_surface") and "surface_normal" in face:
        # Average pressure from adjacent cells (usually 1 or 2)
        P_sum = 0.0
        count = 0
        for cid in face["cells"]:
            P_sum += cells[cid]["P"]
            count += 1
        P_avg = P_sum / count if count > 0 else 0.0

        A = face["area"]
        n = face["surface_normal"]

        F_pressure -= P_avg * A * n  # Pressure acts inward
        surface_face_count += 1

# Decompose force into drag (X) and lift (Z)
drag = np.dot(F_pressure, np.array([1.0, 0.0, 0.0]))
lift = np.dot(F_pressure, np.array([0.0, 0.0, 1.0]))

print(f"🧮 Total Pressure Force (X, Y, Z): {F_pressure}")
print(f"➡️  Drag Force (X): {drag:.6f} N")
print(f"⬆️  Lift Force (Z): {lift:.6f} N")
print(f"🧩 Surface faces processed: {surface_face_count}")

import pprint
print("▶ cells[28]["U"] at before face_lookup print time:")
pprint.pprint(cells[28]["U"])

rows = []
for face_key, face in face_lookup.items():
    is_surf    = face.get("is_surface", False)
    face_cells = face.get("cells", [])

    for cid in face_cells:
        cent = cells[cid]["centroid"]
        # pick the correct normal:
        # for true surface faces, we stored face["surface_normal"]
        # otherwise, use the per-cell normal key:
        normal = face.get("surface_normal",
                          face.get(f"normal_from_{cid}",
                                   [None, None, None]))

        rows.append({
            "face_key": face_key,
            "is_surface": is_surf,
            "cell_id": cid,
            "cell_centroid_x": cent[0],
            "cell_centroid_y": cent[1],
            "cell_centroid_z": cent[2],
            "normal_x": normal[0],
            "normal_y": normal[1],
            "normal_z": normal[2],
        })

#df = pd.DataFrame(rows)
#df.to_csv("face_lookup_dump.csv", index=False)
#print("✅ face_lookup_dump.csv written — normals will now appear")

# Create post-solve fields
cell_df["phi_after"] = [cell.get("phi", 0.0) for cell in cells]
cell_df["Ux_after"] = [cell.get("U", [0, 0, 0])[0] for cell in cells]
cell_df["Uy_after"] = [cell.get("U", [0, 0, 0])[1] for cell in cells]
cell_df["Uz_after"] = [cell.get("U", [0, 0, 0])[2] for cell in cells]
cell_df["U_mag_after"] = [np.linalg.norm(cell.get("U", [0, 0, 0])) for cell in cells]
cell_df["P"] = [cell.get("P", 0.0) for cell in cells]

# Save to file
#cell_df.to_csv("all_cells_diagnostics.csv", index=False)
#print("✅ all_cells_diagnostics.csv written.")

# --------------------
# Plot 2 Velocity Vectors Colored by Magnitude (Turbo) — Surface as Vectors
# --------------------

import pprint
print("▶ cells[28] at plot time:")
pprint.pprint(cells[28]["U"])
print("▶ cells[27] at plot time:")
pprint.pprint(cells[27]["U"])
print("▶ cells[0] at plot time:")
pprint.pprint(cells[0]["U"])


fig4, ax4 = plt.subplots(figsize=(10, 4), dpi=200)

# Compute velocity vectors and magnitudes
U_vectors = np.array([cell["U"] for cell in cells])
U_magnitudes = np.linalg.norm(U_vectors, axis=1)

print("▶ cells[28]['U'] =", cells[28]["U"])
print("▶ |U| =", U_magnitudes[28])

# Extract XZ positions of centroids
real_centroids = np.array([cell["centroid"] for cell in cells])
x_real = real_centroids[:, 0]
z_real = real_centroids[:, 2]

# Color settings
vmin = np.percentile(U_magnitudes, 5)
vmax = np.percentile(U_magnitudes, 95)
norm = Normalize(vmin=vmin, vmax=vmax)
print(f"⚙️ Adjusted color scale: vmin={vmin:.2f}, vmax={vmax:.2f}")
cmap = colormaps["turbo"]

# Velocity components (XZ slice only)
U_xz = U_vectors[:, [0, 2]]
U_x = U_xz[:, 0]
U_z = U_xz[:, 1]


# 🎯 Plot ALL centroids as vectors (interior + surface)
ax4.quiver(
    x_real, z_real, U_x, U_z, U_magnitudes,
    cmap=cmap, norm=norm,
    angles='xy', scale_units='xy',
    scale=1000.0, width=0.002, zorder=2
)

# 🧵 Overlay thicker vectors for surface centroids
surface_centroids = set()
for face in face_lookup.values():
    if face.get("is_surface"):
        for cid in face["cells"]:
            surface_centroids.add(cid)
#print(surface_centroids)
# --- 1) Ensure you always have surface_indices defined ---
if surface_centroids:
    surface_indices = sorted(surface_centroids)
else:
    surface_indices = []

print("▶ Plot section sees surface_indices:", surface_indices[:5])
print("▶ Plot section sample U:", [cells[i]["U"] for i in surface_indices[:5]])

# --- 2) Build arrays for surface points (or empty arrays) ---
highlight_xyz = np.array([cells[i]["centroid"] for i in surface_indices]) if surface_indices else np.empty((0,3))
# If your velocity is stored under a different key, change "U" accordingly
highlight_U   = np.array([cells[i]["U"]        for i in surface_indices]) if surface_indices else np.empty((0,3))

# For the CSV dump and nose/tail checks, reuse highlight_xyz as surf_xyz
surf_xyz      = highlight_xyz
surface_P     = np.array([cells[i]["P"]        for i in surface_indices]) if surface_indices else np.array([])

# --- 3) Quiver plot (only if you have points) ---
if surface_indices:
    highlight_mags = np.linalg.norm(highlight_U, axis=1)
    ax4.quiver(
        surf_xyz[:,0], surf_xyz[:,2],
        highlight_U[:,0], highlight_U[:,2],
        highlight_mags, cmap=cmap, norm=norm,
        angles='xy', scale_units='xy',
        scale=1000.0, width=0.0035, edgecolor='black',
        linewidth=0.2, zorder=10
    )

# --- 4) CSV dump for surface pressures ---
print(f"➡️ Surface cell count: {len(surface_indices)}")
if surface_indices:
    print("   surface P: min=", surface_P.min(),
          " max=", surface_P.max(),
          " mean=", surface_P.mean())


# 🧩 Mesh overlay
#for segment in np.array(edges_2d):
#    ax4.plot(*zip(*segment), color='black', linewidth=0.3, alpha=0.5, zorder=1)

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
# Plot 3 Pressure Field (Centroids Colored by Pressure) with Surface Highlighting
# -------------------------------

fig5, ax5 = plt.subplots(figsize=(10, 4), dpi=200)

# Extract all centroid positions (XZ slice)
centroids = np.array([cell["centroid"] for cell in cells])
x_centroids = centroids[:, 0]
z_centroids = centroids[:, 2]

# Extract pressure values
pressures = np.array([cell["P"] for cell in cells])

# Optional: dump to CSV

pd.DataFrame({
    "x": [c["centroid"][0] for c in cells],
    "y": [c["centroid"][1] for c in cells],
    "z": [c["centroid"][2] for c in cells],
    "P": pressures
}).to_csv("all_cells.csv", index=False)
print("✅ all_cells.csv written")

# Colormap and normalization
norm_P = Normalize(vmin=-np.max(pressures), vmax=np.max(pressures))
pressure_cmap = colormaps["plasma"]

# 🎯 Plot all centroids (background layer)
scatter = ax5.scatter(
    x_centroids, z_centroids,
    c=pressures,
    cmap=pressure_cmap,
    norm=norm_P,
    s=2.0,
    zorder=2,
)

# 🧵 Overlay surface centroids with outlines (top layer)
surface_centroids = set()
for face in face_lookup.values():
    if face.get("is_surface"):
        surface_centroids.update(face["cells"])

if surface_centroids:
    surface_indices = sorted(surface_centroids)
    highlight_xyz = np.array([cells[i]["centroid"] for i in surface_indices])
    highlight_pressures = np.array([cells[i]["P"] for i in surface_indices])

    ax5.scatter(
        highlight_xyz[:, 0], highlight_xyz[:, 2],
        c=highlight_pressures,
        cmap=pressure_cmap,
        norm=norm_P,
        s=8.0,
        edgecolors='black',
        linewidths=0.3,
        zorder=10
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

# ➕ Add lift and drag vectors (black arrows)
# Compute center of pressure for plotting reference
surface_xyz = np.array([cells[i]["centroid"] for i in surface_indices])
center_x = np.mean(surface_xyz[:, 0])
center_z = np.mean(surface_xyz[:, 2])

arrow_scale = 1000.0  # 🔧 adjust this number until arrows look clear (try 1000, 5000, 10000)

# Scale both vectors uniformly, preserving physical ratio
lift_vec = np.array([0.0, 0.0, lift]) * arrow_scale

# Plot arrows in black
ax5.arrow(center_x, center_z, lift_vec[0], lift_vec[2],
          head_width=0.8, head_length=1.5, fc='black', ec='black', linewidth=1.0, zorder=15)
ax5.text(center_x + lift_vec[0] * 1.2, center_z + lift_vec[2] * 1.2, 'Lift', fontsize=6, color='black')

# 🧭 Final legend and layout
ax5.legend(fontsize=5)
plt.tight_layout()

print("✅ Plots ready — Surface vectors now displayed properly. Centroids colored by static pressure.")
plt.show()
