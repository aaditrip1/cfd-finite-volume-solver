import numpy as np
import gmsh

def classify_surface_faces(node_coords, diag_threshold):
    """
    Classifies model and box surfaces and computes outward-pointing normals.

    Parameters:
        node_coords (np.ndarray): Nx3 array of node coordinates
        diag_threshold (float): Bounding box diagonal threshold to separate model and box

    Returns:
        dict: {
            "model_faces": set of frozenset(triangle nodes),
            "box_faces": set of frozenset(triangle nodes),
            "all_faces": set of all triangle faces,
            "model_normals": {frozenset: normal_vector},
            "box_normals": {frozenset: normal_vector}
        }
    """

    volumes = gmsh.model.getEntities(3)
    
    print(f"🧱 Found {len(volumes)} volume(s)")

    for dim, tag in volumes:
        bbox = gmsh.model.getBoundingBox(dim, tag)
        diag = np.linalg.norm(np.array(bbox[3:]) - np.array(bbox[:3]))
        print(f"   • Volume tag {tag}: Diagonal = {diag:.3f} mm")
    
    model_volumes, box_volumes = [], []

    for dim, tag in volumes:
        bbox = gmsh.model.getBoundingBox(dim, tag)
        diag = np.linalg.norm(np.array(bbox[3:]) - np.array(bbox[:3]))
        (model_volumes if diag < diag_threshold else box_volumes).append((dim, tag))

    model_surface_faces = [
        tag for (d, tag) in gmsh.model.getBoundary(model_volumes, oriented=False, combined=False)
        if d == 2
    ]
    box_surface_faces = [
        tag for (d, tag) in gmsh.model.getBoundary(box_volumes, oriented=False, combined=False)
        if d == 2
    ]

    def process_faces(face_tags, normal_dict):
        face_set = set()
        for tri_tag in face_tags:
            try:
                elem_types, _, elem_nodes = gmsh.model.mesh.getElements(2, tri_tag)
                for etype, nodes in zip(elem_types, elem_nodes):
                    if etype == 2:
                        tris = np.array(nodes).reshape(-1, 3)
                        for tri in tris:
                            tri_key = frozenset(tri - 1)
                            face_set.add(tri_key)
                            coords = node_coords[tri]
                            v1, v2 = coords[1] - coords[0], coords[2] - coords[0]
                            normal = np.cross(v1, v2)
                            if np.linalg.norm(normal) > 0:
                                normal /= np.linalg.norm(normal)
                            centroid = np.mean(coords, axis=0)
                            to_mid = centroid - node_coords.mean(axis=0)
                            if np.dot(normal, to_mid) < 0:
                                normal = -normal
                            normal_dict[tri_key] = normal
            except Exception as e:
                print(f"⚠️ Error processing face {tri_tag}: {e}")
        return face_set

    model_normals, box_normals = {}, {}
    model_faces = process_faces(model_surface_faces, model_normals)
    box_faces = process_faces(box_surface_faces, box_normals)
    

    return {
        "model_faces": model_faces,
        "box_faces": box_faces,
        "all_faces": model_faces.union(box_faces),
        "model_normals": model_normals,
        "box_normals": box_normals
    }
#nigga