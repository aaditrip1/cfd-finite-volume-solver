import numpy as np

def generate_ghost_cells(cells):
    ghost_cells = []

    for cell_index, cell in enumerate(cells):
        for face_key in ["Face1", "Face2", "Face3", "Face4"]:
            face = cell.get(face_key)
            if not face or len(face.get("cells", [])) != 1:
                continue  # Only surface faces with a single cell

            # Face normal pointing out of the cell
            normal = face.get(f"normal_from_{cell_index}", np.zeros(3))
            midpoint = np.array(face["midpoint"])
            centroid = np.array(cell["centroid"])

            # Reflect centroid across the face plane
            vec_to_mid = midpoint - centroid
            mirror_vec = 2 * np.dot(vec_to_mid, normal) * normal
            ghost_centroid = centroid + mirror_vec

            # Basic ghost cell properties
            is_airfoil_face = face.get("is_surface", False)
            ghost_index = len(ghost_cells)
            ghost_id = f"ghost_{ghost_index}"

            ghost_cell = {
                "centroid": ghost_centroid,
                "xyz": ghost_centroid,
                "phi": 0.0,
                "is_ghost": True,
                "surface_type": "airfoil" if is_airfoil_face else "outer",
                "connected_face": face,
                "ghost_id": ghost_id,
                "neighbors": [{
                    "neighbor_id": cell_index,
                    "distance": np.linalg.norm(ghost_centroid - centroid),
                    "direction": (centroid - ghost_centroid) / np.linalg.norm(centroid - ghost_centroid + 1e-12),
                    "connected_face": face
                }]
            }

            # Add ghost as neighbor to real cell
            dist = np.linalg.norm(centroid - ghost_centroid)
            dir_vec = (ghost_centroid - centroid) / (dist + 1e-12)
            cell.setdefault("neighbors", []).append({
                "neighbor_id": ghost_id,
                "neighbor_xyz": ghost_centroid,
                "distance": dist,
                "direction": dir_vec,
                "connected_face": face
            })

            ghost_cells.append(ghost_cell)

    return ghost_cells