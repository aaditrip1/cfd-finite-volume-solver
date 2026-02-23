import numpy as np
from typing import Tuple, List, Dict

def build_cells_and_faces(
    node_coords: np.ndarray,
    element_node_indices: np.ndarray,
    surface_faces_set: set,
    all_surface_faces_set: set
) -> Tuple[List[Dict], Dict, List[np.ndarray], List[np.ndarray], List[List[List[float]]]]:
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
            area = 0.5 * norm_length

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
                if key in all_surface_faces_set: #if is_outer_only:
                    face_lookup[key]["outsidesurfacenormals"] = []

            face_data = face_lookup[key]
            face_data[f"normal_from_{cell_index}"] = normal
            face_data["cells"].append(cell_index)
            if "outsidesurfacenormals" in face_data:
                face_data["outsidesurfacenormals"].append(normal)

            face_refs.append(face_data)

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
            "U": None,          # Placeholder, will be computed post-solver
            "volume": volume,
            "phi": 0.0          # Placeholder, will be computed later
        }
        cells.append(cell)

        if not (np.all(p[:, 1] > 0) or np.all(p[:, 1] < 0)):
            edges_2d.extend([
                [[p[0][0], p[0][2]], [p[1][0], p[1][2]]],
                [[p[0][0], p[0][2]], [p[2][0], p[2][2]]],
                [[p[0][0], p[0][2]], [p[3][0], p[3][2]]],
                [[p[1][0], p[1][2]], [p[2][0], p[2][2]]],
                [[p[1][0], p[1][2]], [p[3][0], p[3][2]]],
                [[p[2][0], p[2][2]], [p[3][0], p[3][2]]]
            ])

    return cells, face_lookup, red_face_midpoints, yellow_centroids, edges_2d

