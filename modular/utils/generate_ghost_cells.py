import numpy as np

def generate_ghost_cells(cells):
    ghost_cells = []
    for cell_index, cell in enumerate(cells):
        for face_key in ["Face1", "Face2", "Face3", "Face4"]:
            face = cell[face_key]
            if len(face["cells"]) == 1:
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
                dist = np.linalg.norm(cell["centroid"] - ghost_centroid)
                dir_vec = (ghost_centroid - cell["centroid"]) / dist if dist > 0 else np.zeros(3)
                cell["neighbors"].append({
                    "neighbor_id": f"ghost_{len(ghost_cells)-1}",
                    "neighbor_xyz": ghost_centroid,
                    "distance": dist,
                    "direction": dir_vec,
                    "connected_face": face
                })
    return ghost_cells
