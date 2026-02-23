import numpy as np
import pprint
import csv
import os
import gmsh
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib import colormaps
import random


def preview(preview_gui):
    # --- Optional: Inspect ---
    if preview_gui:
        print("Opening GMSH GUI for inspection...")
        gmsh.fltk.run()


# --- Print samples from surface tagging results
def print_face_samples(model_faces, box_faces, model_normals, max_samples=5):
    print("\n🔍 Sample from model_faces:")
    for i, face in enumerate(model_faces):
        print(f"  Face {i+1}: {sorted(list(face))}")
        if i >= max_samples - 1: break

    print("\n🔍 Sample from box_faces:")
    for i, face in enumerate(box_faces):
        print(f"  Face {i+1}: {sorted(list(face))}")
        if i >= max_samples - 1: break

    print("\n🔍 Sample normals from model_faces:")
    for i, (face, normal) in enumerate(model_normals.items()):
        print(f"  Normal {i+1} (face {sorted(list(face))}): {np.round(normal, 3)}")
        if i >= max_samples - 1: break

# --- Print Volume and check for mismatch
def check_volume_integrity(cells, node_coords, expected_total=None, tolerance=1e-6):
    total_volume = sum(cell["volume"] for cell in cells)
    print(f"🧊 Total volume of all tetrahedra (centroids): {total_volume:.6f} mm³")
    if expected_total is not None:
        if abs(total_volume - expected_total) > tolerance:
            print(f"⚠️ Volume mismatch: expected {expected_total:.6f}, got {total_volume:.6f}")
        else:
            print("✅ Volume check passed.")
    min_coords = node_coords.min(axis=0)
    max_coords = node_coords.max(axis=0)
    bbox_dims = max_coords - min_coords
    bbox_volume = np.prod(bbox_dims)

    print(f"📦 Bounding Box Dimensions: {bbox_dims} mm")
    print(f"📦 Approx. Bounding Box Volume: {bbox_volume:.2f} mm³")

# --- Print Mesh Summary
def print_mesh_summary(cells, ghost_cells):
    total_cells = len(cells)
    total_ghosts = len(ghost_cells)
    surface_cells = sum(
        any(cell.get(k, {}).get("is_surface", False) for k in ['Face1', 'Face2', 'Face3', 'Face4'])
        for cell in cells
    )

    print("\n📊 Mesh Summary:")
    print(f"🔹 Total Tetrahedral Cells     : {total_cells}")
    print(f"🫥 Total Ghost Cells           : {total_ghosts}")
    print(f"🌊 Total Surface-Adjacent Cells: {surface_cells}")


# --- Print an Individual Cell Stats
def print_cell_snapshot(cells, index=0):
    print(f"▶ cells[{index}] snapshot:")
    pprint.pprint(cells[index])


def qc_check_before_initialize_phi_cells(cells):
    report = {}

    malformed_centroids = 0
    duplicate_centroid_tuples = 0
    centroid_tuples = []

    x_vals, y_vals, z_vals = [], [], []

    for i, cell in enumerate(cells):
        centroid = cell.get("centroid", [])
        if not isinstance(centroid, (list, tuple, np.ndarray)) or len(centroid) != 3:
            malformed_centroids += 1
            continue
        try:
            x, y, z = float(centroid[0]), float(centroid[1]), float(centroid[2])
            x_vals.append(x)
            y_vals.append(y)
            z_vals.append(z)
            centroid_tuples.append((x, y, z))
        except Exception:
            malformed_centroids += 1

    report["Total Cells"] = len(cells)
    report["Malformed Centroids"] = malformed_centroids

    # Centroid stats
    def summarize(arr):
        return {
            "min": np.min(arr),
            "max": np.max(arr),
            "mean": np.mean(arr),
            "std": np.std(arr)
        }

    if x_vals and y_vals and z_vals:
        report["Centroid Stats"] = {
            "x": summarize(x_vals),
            "y": summarize(y_vals),
            "z": summarize(z_vals)
        }

    # Duplicates
    from collections import Counter
    ct_counts = Counter(centroid_tuples)
    duplicate_centroid_tuples = sum(1 for v in ct_counts.values() if v > 1)
    report["Duplicate Centroid Tuples"] = duplicate_centroid_tuples

    return report

def qc_check_neighbors(cells):
    bad = []
    zero_neighbors = []
    nan_neighbors = []
    
    for i, cell in enumerate(cells):
        neighbors = cell.get("neighbors", [])
        if not neighbors:
            zero_neighbors.append(i)
            continue

        for n in neighbors:
            nid = n.get("neighbor_id")
            if nid is None or not isinstance(nid, int):
                nan_neighbors.append(i)
                break
            if nid < 0 or nid >= len(cells):
                bad.append((i, nid))
    
    return {
        "Total Cells": len(cells),
        "Zero Neighbors": len(zero_neighbors),
        "Malformed Neighbor IDs": len(nan_neighbors),
        "Out-of-Bounds Neighbor IDs": len(bad)
    }

def qc_neighbor_distances(cells):
    too_small = 0
    too_large = 0
    missing = 0

    for cell in cells:
        for neighbor in cell.get("neighbors", []):
            d = neighbor.get("distance", None)
            if d is None:
                missing += 1
            elif d < 1e-6:
                too_small += 1
            elif d > 1e3:  # arbitrary sanity cap
                too_large += 1

    return {
        "Missing Distances": missing,
        "Very Small (<1e-6)": too_small,
        "Very Large (>1000)": too_large
    }


def velocity_field_csv(cells, filename="qc_velocity_field.csv"):
    """Export velocity vector and magnitude for each cell to CSV."""
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["CellID", "Ux", "Uy", "Uz", "Umag"])
        for i, cell in enumerate(cells):
            U = cell.get("U", np.zeros(3))
            writer.writerow([i, *U, np.linalg.norm(U)])

def check_velocity_tangency(cells, tolerance=1e-5):
    """Prints warning if surface cell velocity is not tangent to the surface."""
    for i, cell in enumerate(cells):
        surface_normals = []
        for face_key in ["Face1", "Face2", "Face3", "Face4"]:
            face = cell[face_key]
            if face.get("is_surface"):
                normal_key = f"normal_from_{i}"
                if normal_key in face:
                    surface_normals.append(face[normal_key])
        if surface_normals:
            avg_n = np.mean(surface_normals, axis=0)
            avg_n /= np.linalg.norm(avg_n) if np.linalg.norm(avg_n) > 0 else 1
            dot_product = np.dot(cell["U"], avg_n)
#            if abs(dot_product) > tolerance:
#                print(f"⚠️ Cell {i}: Velocity not tangent | n·U = {dot_product:.3e}")

def summarize_velocity_magnitude(cells):
    """Prints min, max, and mean velocity magnitudes."""
    magnitudes = [np.linalg.norm(cell["U"]) for cell in cells if "U" in cell]
    if magnitudes:
        print(f"🔍 Velocity Magnitude Summary:")
        print(f"   ▪ Min  : {np.min(magnitudes):.4f}")
        print(f"   ▪ Max  : {np.max(magnitudes):.4f}")
        print(f"   ▪ Mean : {np.mean(magnitudes):.4f}")
    else:
        print("⚠️ No velocity data found in cells.")

def check_velocity_integrity(cells):
    """Flags any cells with NaN or zero velocity vectors."""
    for i, cell in enumerate(cells):
        if "U" not in cell:
            print(f"⚠️ Cell {i} missing velocity 'U'")
            continue
        if np.any(np.isnan(cell["U"])):
            print(f"❌ Cell {i} has NaN velocity")
#        if np.linalg.norm(cell["U"]) < 1e-6:
#            print(f"🧊 Cell {i} has near-zero velocity")

def report_force_and_velocity(
    cells,
    F_pressure,
    drag,
    lift,
    surface_count,
    velocity_csv_file
):
    print("\n🔎 Calculating total pressure force on the airfoil surface...")
    print(f"🧮 Total Pressure Force (X, Y, Z): {F_pressure}")
    print(f"➡️  Drag Force (X): {drag:.6f} N")
    print(f"⬆️  Lift Force (Z): {lift:.6f} N")
    print(f"🧩 Surface faces processed: {surface_count}")

    # Velocity QC
    velocity_field_csv(cells, velocity_csv_file)
    summarize_velocity_magnitude(cells)
    check_velocity_integrity(cells)
    check_velocity_tangency(cells)



def write_all_data_csv(cells, filename):
    with open(filename, mode="w", newline="") as f:
        writer = csv.writer(f)

        # 🧾 Header
        header = [
            "CELL_ID", "Ux", "Uy", "Uz", "x", "y", "z",
            "initial_phi", "final_phi", "is_surface", "is_boundary"
        ]
        for i in range(1, 5):
            header.extend([
                f"N_{i}", f"N_{i}_Ux", f"N_{i}_Uy", f"N_{i}_Uz"
            ])
        writer.writerow(header)

        # 🧩 Rows
        for cell_id, cell in enumerate(cells):
            U = cell.get("U", [0.0, 0.0, 0.0])
            centroid = cell.get("centroid", [0.0, 0.0, 0.0])
            phi_initial = cell.get("phi_initial", 0.0)
            phi_final = cell.get("phi", 0.0)

            is_surface = any(cell.get(f"Face{i}", {}).get("is_surface", False) for i in range(1, 5))
            is_boundary = any(cell.get(f"Face{i}", {}).get("is_outer_boundary", False) for i in range(1, 5))

            row = [cell_id, *U, *centroid, phi_initial, phi_final, is_surface, is_boundary]

            neighbors = cell.get("neighbors", [])
            for i in range(4):
                if i < len(neighbors):
                    neighbor_id = neighbors[i].get("neighbor_id", -1)
                    if isinstance(neighbor_id, int) and 0 <= neighbor_id < len(cells):
                        neighbor = cells[neighbor_id]
                        neighbor_U = neighbor.get("U", [0.0, 0.0, 0.0])
                    else:
                        neighbor_id = -1
                        neighbor_U = [0.0, 0.0, 0.0]
                    row.extend([neighbor_id, *neighbor_U])
                else:
                    row.extend([-1, 0.0, 0.0, 0.0])

            writer.writerow(row)


def write_all_cells_sample_csv(cells, filename, sample_limit = 10000):
    sampled_cells = random.sample(cells, min(sample_limit, len(cells)))
    with open(filename, mode='w', newline='') as f:
        writer = csv.writer(f)

        # Define the header
        header = [
            "cell_id", "volume", "centroid_x", "centroid_y", "centroid_z",
            "phi", "phi_initial", "U_x", "U_y", "U_z", "P", "xyz_x", "xyz_y", "xyz_z"
        ]
        for i in range(1, 5):
            header.extend([
                f"face{i}_area", f"face{i}_is_surface", f"face{i}_is_outer_boundary",
                f"face{i}_mid_x", f"face{i}_mid_y", f"face{i}_mid_z"
            ])
        header.append("num_neighbors")

        # Up to 4 neighbors
        for i in range(4):
            header.extend([
                f"neighbor_{i}_id", f"neighbor_{i}_distance",
                f"neighbor_{i}_dir_x", f"neighbor_{i}_dir_y", f"neighbor_{i}_dir_z",
                f"neighbor_{i}_xyz_x", f"neighbor_{i}_xyz_y", f"neighbor_{i}_xyz_z"
            ])

        writer.writerow(header)

        for cell_id, cell in enumerate(sampled_cells):
            centroid = cell.get("centroid", [0.0, 0.0, 0.0])
            velocity = cell.get("U", [0.0, 0.0, 0.0])
            xyz = cell.get("xyz", [0.0, 0.0, 0.0])

            row = [
                cell_id,
                float(cell.get("volume", 0.0)),
                *centroid,
                float(cell.get("phi", 0.0)),
                float(cell.get("phi_initial", 0.0)),
                *velocity,
                float(cell.get("P", 0.0)),
                *xyz
            ]

            for i in range(1, 5):
                face = cell.get(f"Face{i}", {})
                midpoint = face.get("midpoint", [0.0, 0.0, 0.0])
                row.extend([
                    float(face.get("area", 0.0)),
                    face.get("is_surface", False),
                    face.get("is_outer_boundary", False),
                    *midpoint
                ])

            neighbors = cell.get("neighbors", [])
            row.append(len(neighbors))

            for i in range(4):
                if i < len(neighbors):
                    n = neighbors[i]
                    row.extend([
                        n.get("neighbor_id", -1),
                        float(n.get("distance", 0.0)),
                        *n.get("direction", [0.0, 0.0, 0.0]),
                        *n.get("neighbor_xyz", [0.0, 0.0, 0.0])
                    ])
                else:
                    row.extend([-1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

            writer.writerow(row)



def plot_velocity_focus_zone(cells, face_lookup, edges_2d, box_min, box_max, target_surface_id, save_path=None):
    fig, ax = plt.subplots(figsize=(10, 4), dpi=200)

    # --- Build index lookup ---
    cell_dict = {i: c for i, c in enumerate(cells)}
    
    # --- Step 1: Build set of cell indices to plot ---
    selected_ids = set()
    selected_ids.add(target_surface_id)

    # 1st degree neighbors
    for n1 in cell_dict[target_surface_id].get("neighbors", []):
        nid1 = n1.get("neighbor_id")
        if isinstance(nid1, int):
            selected_ids.add(nid1)

            # 2nd degree neighbors
            for n2 in cell_dict[nid1].get("neighbors", []):
                nid2 = n2.get("neighbor_id")
                if isinstance(nid2, int):
                    selected_ids.add(nid2)

    # --- Step 2: Subset velocity and positions ---
    selected_cells = [(i, cell_dict[i]) for i in selected_ids if i in cell_dict]
    if not selected_cells:
        print("⚠️ No valid cells to plot.")
        return

    indices, sub_cells = zip(*selected_cells)
    U_vectors = np.array([c["U"] for c in sub_cells])
    centroids = np.array([c["centroid"] for c in sub_cells])
    U_magnitudes = np.linalg.norm(U_vectors, axis=1)

    x_real = centroids[:, 0]
    z_real = centroids[:, 2]
    U_x, U_z = U_vectors[:, 0], U_vectors[:, 2]

    # --- Plot focused region ---
    norm = Normalize(vmin=0.0, vmax=600.0)
    cmap = colormaps["turbo"]
    ax.quiver(
        x_real, z_real, U_x, U_z, U_magnitudes,
        cmap=cmap, norm=norm,
        angles='xy', scale_units='xy',
        scale=1000.0, width=0.003, edgecolor='black', zorder=10
    )

    # --- Label each arrow with CellID ---
    for xi, zi, cid in zip(x_real, z_real, indices):
        ax.text(
            xi, zi, str(cid),
            fontsize=5, color='black',
            ha='center', va='center',
            bbox=dict(facecolor='white', edgecolor='none', pad=0.5, alpha=0.6),
            zorder=20
        )

    # --- Mesh overlay ---
    for segment in edges_2d:
        ax.plot(*zip(*segment), color='black', linewidth=0.3, alpha=0.4, zorder=1)

    # --- Formatting ---
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label("‖ū‖ Velocity Magnitude", fontsize=6)

    ax.set_aspect('equal')
    ax.set_xlim(box_max[0], box_min[0])
    ax.set_ylim(box_min[2], box_max[2])
    ax.set_title(f"Focused Velocity Field: Cell {target_surface_id} Influence Zone", fontsize=8)
    ax.set_xlabel("X (mm)", fontsize=6)
    ax.set_ylabel("Z (mm)", fontsize=6)
    plt.tick_params(labelsize=6)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
    else:
        plt.show()

"""
# ✅ Diagnostic: Check for surface-to-surface neighbor pairs
print("🔍 Checking surface-to-surface neighbor connectivity...")
surface_neighbor_pairs = []

for i, cell in enumerate(cells):
    if cell.get("is_surface", False) and not cell.get("is_ghost", False):
        for n in cell["neighbors"]:
            neighbor_id = n["neighbor_id"]
            if isinstance(neighbor_id, int):
                neighbor = cells[neighbor_id]
                if neighbor.get("is_surface", False):
                    surface_neighbor_pairs.append((i, neighbor_id))

print(f"⚠️ Found {len(surface_neighbor_pairs)} surface-to-surface neighbor pairs.")
if surface_neighbor_pairs:
    print("🔎 Sample:", surface_neighbor_pairs[:5])
else:
    print("✅ No surface-to-surface neighbor cells found.")

    

    # Step 1: Collect indices of surface cells
    surface_cell_indices = []
    for i, cell in enumerate(cells):
        is_surface = any(
            face.get("is_surface") 
            for face in [cell.get("Face1"), cell.get("Face2"), cell.get("Face3"), cell.get("Face4")]
        )
        if is_surface:
            surface_cell_indices.append(i)

    # Step 2: Inspect up to 3 surface cells
    print("\n🔎 Inspecting matrix rows for sample surface cells:")
    for sample_row in surface_cell_indices[:3]:
        row_vals = A.getValues(sample_row, range(N))
        nonzero_vals = [(j, v) for j, v in enumerate(row_vals) if abs(v) > 1e-10]
        print(f"\n🧾 Matrix Row[{sample_row}] Non-Zero Entries: {nonzero_vals}")
        print(f"➡️ b[{sample_row}] = {b.getValue(sample_row)}")
        centroid = cells[sample_row]["centroid"]
        phi_val = cells[sample_row].get("phi", "N/A")
        print(f"📍 Centroid: {centroid} | φ: {phi_val}")

"""


def plot_surface_focus_zone(cells, face_lookup, edges_2d, box_min, box_max, save_path=None):
    fig, ax = plt.subplots(figsize=(10, 4), dpi=200)

    cell_dict = {i: c for i, c in enumerate(cells)}

    surface_cell_ids = [
        i for i, c in enumerate(cells)
        if any(c.get(f"Face{j}", {}).get("is_surface", False) for j in range(1, 5))
    ]

    print(f"Total cells: {len(cells)}")
    print(f"✅ Surface cells found: {len(surface_cell_ids)}")

    # --- Step 2: Add neighbors (1st + 2nd degree) ---
    selected_ids = set(surface_cell_ids)
    for sid in surface_cell_ids:
        for n1 in cell_dict[sid].get("neighbors", []):
            nid1 = n1.get("neighbor_id")
            if isinstance(nid1, int):
                selected_ids.add(nid1)

                for n2 in cell_dict[nid1].get("neighbors", []):
                    nid2 = n2.get("neighbor_id")
                    if isinstance(nid2, int):
                        selected_ids.add(nid2)

                        for n3 in cell_dict[nid2].get("neighbors", []):
                            nid3 = n3.get("neighbor_id")
                            if isinstance(nid3, int):
                                selected_ids.add(nid3)

    # --- Step 3: Subset velocity and positions ---

    selected_cells = [(i, cell_dict[i]) for i in selected_ids if i in cell_dict]
    if not selected_cells:
        print("⚠️ No valid cells to plot.")
        return
    print(f"Total cells in the plot: {len(selected_cells)}")
    print(f"Unique selected cell IDs: {len(set(selected_ids))}")

    csv_path = "selected_cells_debug.csv"
    with open(csv_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["cell_id", "is_surface", "centroid_x", "centroid_y", "centroid_z", "U_x", "U_y", "U_z"])
        
        for i, cell in selected_cells:
            is_surface = any(cell.get(f"Face{j}", {}).get("is_surface", False) for j in range(1, 5))
            
            centroid = cell.get("centroid", [None, None, None])
            if isinstance(centroid, np.ndarray):
                centroid = centroid.tolist()
            
            U = cell.get("U", [None, None, None])
            if isinstance(U, np.ndarray):
                U = U.tolist()
                
            writer.writerow([i, is_surface] + centroid + U)
            
    print(f"✅ CSV saved at: {csv_path}")


    indices, sub_cells = zip(*selected_cells)
    U_vectors = np.array([c["U"] for c in sub_cells])
    centroids = np.array([c["centroid"] for c in sub_cells])
    U_magnitudes = np.linalg.norm(U_vectors, axis=1)

    x_real = centroids[:, 0]
    z_real = centroids[:, 2]
    U_x, U_z = U_vectors[:, 0], U_vectors[:, 2]

    # --- Plot focused region ---
    norm = Normalize(vmin=0.0, vmax=600.0)
    cmap = colormaps["turbo"]
    ax.quiver(
        x_real, z_real, U_x, U_z, U_magnitudes,
        cmap=cmap, norm=norm,
        angles='xy', scale_units='xy',
        scale=1000.0, width=0.003, edgecolor='black', zorder=10
    )
    """
    for xi, zi, cid in zip(x_real, z_real, indices):
        ax.text(
            xi, zi, str(cid),
            fontsize=5, color='black',
            ha='center', va='center',
            bbox=dict(facecolor='white', edgecolor='none', pad=0.5, alpha=0.6),
            zorder=20
        )
    """
    # --- Mesh overlay ---
    for segment in edges_2d:
        ax.plot(*zip(*segment), color='black', linewidth=0.3, alpha=0.4, zorder=1)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label("‖ū‖ Velocity Magnitude", fontsize=6)

    ax.set_aspect('equal')
    ax.set_xlim(box_max[0], box_min[0])
    ax.set_ylim(box_min[2], box_max[2])
    ax.set_title("Focused Velocity Field: Surface + Neighbor Cells", fontsize=8)
    ax.set_xlabel("X (mm)", fontsize=6)
    ax.set_ylabel("Z (mm)", fontsize=6)
    plt.tick_params(labelsize=6)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
    else:
        plt.show()


import plotly.graph_objects as go
import numpy as np

def plot_velocity_plotly(cells, max_vectors=1000):
    centroids, velocities = [], []

    for cell in cells:
        U = cell.get("U")
        centroid = cell.get("centroid")
        if isinstance(U, (list, np.ndarray)) and isinstance(centroid, (list, np.ndarray)):
            if np.linalg.norm(U) > 1e-6:
                centroids.append(centroid)
                velocities.append(U)

    centroids = np.array(centroids)
    velocities = np.array(velocities)

    if len(centroids) == 0:
        print("⚠️ No valid vectors to plot.")
        return

    if len(centroids) > max_vectors:
        idx = np.random.choice(len(centroids), size=max_vectors, replace=False)
        centroids = centroids[idx]
        velocities = velocities[idx]

    fig = go.Figure()

    for i in range(len(centroids)):
        x, y, z = centroids[i]
        u, v, w = velocities[i]
        fig.add_trace(go.Scatter3d(
            x=[x, x + u],
            y=[y, y + v],
            z=[z, z + w],
            mode='lines',
            line=dict(width=2, color='blue'),
            showlegend=False
        ))

    fig.update_layout(
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z"
        ),
        margin=dict(l=0, r=0, b=0, t=30),
        title="3D Velocity Vectors (Plotly)"
    )

    fig.show()