import gmsh
import numpy as np

def compute_global_diag():
    # Get all nodes (dim = 0), or just use model-level bounding box (dim=3)
    entities = gmsh.model.getEntities(3)
    global_min = [float('inf')] * 3
    global_max = [float('-inf')] * 3

    for dim, tag in entities:
        bb = gmsh.model.getBoundingBox(dim, tag)
        for i in range(3):
            global_min[i] = min(global_min[i], bb[i])
            global_max[i] = max(global_max[i], bb[i + 3])

    global_diag = np.linalg.norm(np.array(global_max) - np.array(global_min))
    return global_diag