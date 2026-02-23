import numpy as np

def update_face_neighbors(cells, face_lookup):
    for face in face_lookup.values():
        if len(face["cells"]) == 2:
            id1, id2 = face["cells"]
            c1 = cells[id1]
            c2 = cells[id2]
            vec12 = c2["centroid"] - c1["centroid"]
            dist12 = np.linalg.norm(vec12)
            dir12 = vec12 / dist12 if dist12 > 0 else np.zeros(3)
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
                "distance": dist12,
                "direction": dir21,
                "connected_face": face
            })
