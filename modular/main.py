import gmsh
import numpy as np
from utils.load_geometry import load_geometry
from utils.compute_geometry import compute_geometry
from utils.center_and_create_bounding_box import center_and_create_bounding_box
from utils.compute_global_diag import compute_global_diag
from utils.setup_surface_refinement_field import setup_surface_refinement_field
from utils.volume_constructor import (
    apply_mesh_settings, 
    build_volume_from_surfaces, 
    generate_and_extract_mesh)
from utils.plot_one import plot_one
from utils.classify_surface_faces import classify_surface_faces
from utils.build_cells_and_faces import build_cells_and_faces
from utils.update_face_neighbors import update_face_neighbors
from utils.tag_outer_boundary_cells import tag_outer_boundary_cells
from utils.generate_ghost_cells import generate_ghost_cells
from solver.initialize_phi import initialize_phi
from solver.compute_velocity_from_phi import compute_initial_velocity_from_phi
from solver.compute_velocity_from_phi import recompute_velocity_after_solve_at
from solver.build_laplacian_matrix import build_laplacian_matrix_velocity_consistent
from solver.solve_laplacian import solve_laplacian
from solver.update_phi import update_phi_field
from solver.compute_pressure_field import compute_pressure_field
from solver.compute_pressure_forces import compute_pressure_forces
from utils.plot_two import plot_velocity_field_2D
from utils.plot_two import plot_xz_field_2D
from utils.plot_xy import plot_velocity_field_YZ_slice
from utils.qc import (
    preview,
    print_face_samples, 
    check_volume_integrity, 
    print_cell_snapshot, 
    print_mesh_summary, 
    write_all_data_csv,
    qc_check_before_initialize_phi_cells,
    qc_check_neighbors,
    qc_neighbor_distances,
    report_force_and_velocity,
    plot_velocity_focus_zone,
    plot_surface_focus_zone
)

geometry_tag = 3
box_padding=(50,20,20)
diag_threshold=100
U_infinity = np.array([-300.0, 0.0, 0.0]) 
preview_gui = False

# --- Setup ---
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 1)

# --- Load and preprocess geometry ---
file_path = "data/M2.STEP"
volumes, file_ext = load_geometry(file_path)
x_range, y_range, z_range = compute_geometry(volumes)

"""
box_padding = (
    round(x_range * 1.2),  # slightly ahead/behind
    round(y_range * 1.5),  # adequate wake spread
    round(z_range * 1.2),  # tighter spanwise
)
diag_threshold = x_range + 5  # e.g., 66 mm
"""

box_tag, box_min, box_max = center_and_create_bounding_box(geometry_tag, box_padding, file_ext)

print(box_min[0])
print(box_max[0])

#x_shift = -0.35 * (box_max[0] - box_min[0])

preview(preview_gui)

x_shift = -box_max[0]

# --- Apply settings and build base volume ---
apply_mesh_settings()

# Setup refinement field *before* any mesh generation
model_surfaces, box_surfaces = setup_surface_refinement_field(
    diag_threshold,
    box_tag,
    size_min=0.5,
    size_max=8.0,
    dist_min=1.0,
    dist_max=x_range / 2
)

preview(preview_gui)

# Build volume now that we have surface sets
build_volume_from_surfaces(model_surfaces, box_surfaces)

# Generate mesh once, respecting refinement field
node_coords, element_node_indices = generate_and_extract_mesh()


# --- PLOT ONE ---
#plot_one(nodes, elements, box_min, box_max)

# --- Surface Face Detection ---
face_data = classify_surface_faces(node_coords, diag_threshold)
surface_faces_set = face_data["model_faces"]
all_surface_faces_set = face_data["all_faces"]

print_face_samples(
    face_data["model_faces"],
    face_data["box_faces"],
    face_data["model_normals"]
)
# --- Clean Up ---
gmsh.finalize()

print(f"🧾 Raw model_faces count: {len(face_data['model_faces'])}")
print(f"🧾 Unique model_faces count: {len(set(tuple(sorted(f)) for f in face_data['model_faces']))}")
print(f"🧾 Raw all_faces count: {len(face_data['all_faces'])}")
print(f"🧾 Unique all_faces count: {len(set(tuple(sorted(f)) for f in face_data['all_faces']))}")

# --- Postprocessing: Build CFD Data Structures ---
cells, face_lookup, red_face_midpoints, yellow_centroids, edges_2d = build_cells_and_faces(
    node_coords,
    element_node_indices,
    surface_faces_set,
    all_surface_faces_set
)

update_face_neighbors(cells, face_lookup)

tag_outer_boundary_cells(cells)

ghost_cells = generate_ghost_cells(cells)

check_volume_integrity(cells, node_coords)
print_mesh_summary(cells, ghost_cells)


#qc_report = qc_check_before_initialize_phi_cells(cells)
#for key, value in qc_report.items():
#    print(f"{key}: {value}")

#distance_issues = qc_neighbor_distances(cells)
#for key, value in distance_issues.items():
#    print(f"• {key}: {value}")

#neighbor_issue = qc_check_neighbors(cells)
#for key, value in distance_issues.items():
#    print(f"• {key}: {value}")

#print_cell_snapshot(cells, index=20725)

# -- AADI'S SOLVER BROKEN INTO ITS COMPONETS

# Step 1: Assign φ = U · x (shifted)
outer_boundary_cells = initialize_phi(cells, U_infinity, x_shift)

# Step 2: ∇φ via initial least-squares
compute_initial_velocity_from_phi(cells, U_infinity, x_shift, outer_boundary_cells)
print(f"After initial velcocity")
print_cell_snapshot(cells, index=22712)

# Step 3: Build the Matrix and compute A,b
A, b = build_laplacian_matrix_velocity_consistent(cells, outer_boundary_cells, U_infinity)
print(f"After initial matrix")
print_cell_snapshot(cells, index=22712)

# Step 4: PETSc solve and update Phi
phi_vec, ksp = solve_laplacian(A, b, cells)
update_phi_field(cells, phi_vec)  # only update real cells
print(f"After PETSCi")
print_cell_snapshot(cells, index=22712)

#print_cell_snapshot(cells, index=20725)

# Step 5: Recompute ∇φ post-solution
recompute_velocity_after_solve_at(cells, U_infinity, outer_boundary_cells)
print(f"After Recompute")
print_cell_snapshot(cells, index=22712)

#print_cell_snapshot(cells, index=20725)

# Step 6: Compute Pressure
compute_pressure_field(cells)

# Step 7: Compute Pressure Force
F_pressure, drag, lift, surface_count = compute_pressure_forces(cells, face_lookup)


#report_force_and_velocity(cells, F_pressure, drag, lift, surface_count, "data/qc_velocity_data.csv")

#----SOLVER DONE

print(f"Before CSV")
print_cell_snapshot(cells, index=22712)

#write_all_data_csv(cells, "data/qc_all_cells.csv")

#plot_velocity_vectors_3d(cells)

plot_velocity_field_2D(cells, face_lookup, edges_2d, box_min, box_max)

#plot_surface_focus_zone(cells, face_lookup, edges_2d, box_min, box_max)

#plot_velocity_field_YZ_slice(cells, slice_x=-1.0, delta=1.0)

#12824
"""
for cid in {22712}:
    plot_velocity_focus_zone(
        cells,
        face_lookup,
        edges_2d,
        box_min,
        box_max,
        target_surface_id=cid
    )
"""
