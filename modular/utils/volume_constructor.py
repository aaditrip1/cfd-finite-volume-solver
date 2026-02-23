#gmsh.option.setNumber("Mesh.ElementOrder", 1)  # Ensure linear (first-order) tets
#gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)  # Versioned output if saving to .msh

import gmsh
import numpy as np
import time

def apply_mesh_settings():
    gmsh.option.setNumber("Mesh.Algorithm3D", 1)
    gmsh.option.setNumber("Mesh.Smoothing", 0)
    gmsh.option.setNumber("Mesh.Optimize", 0)
    gmsh.option.setNumber("Mesh.OptimizeNetgen", 0)
    gmsh.option.setNumber("Mesh.HighOrderOptimize", 0)

    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.5)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 8.0)

    gmsh.option.setNumber("Mesh.CharacteristicLengthFromPoints", 0)
    gmsh.option.setNumber("Mesh.CharacteristicLengthFromCurvature", 0)
    gmsh.option.setNumber("Mesh.CharacteristicLengthExtendFromBoundary", 0)

def build_volume_from_surfaces(model_surfaces, box_surfaces):
    surface_loop = gmsh.model.geo.addSurfaceLoop(model_surfaces + box_surfaces)
    gmsh.model.geo.addVolume([surface_loop])
    gmsh.model.geo.synchronize()

def generate_and_extract_mesh():
    start_time = time.time()

    try:
        gmsh.model.mesh.generate(3)
    except Exception as e:
        print(f"Mesh generation failed: {e}")
        gmsh.finalize()
        raise

    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    node_coords = node_coords.reshape(-1, 3)

    try:
        _, element_node_tags = gmsh.model.mesh.getElementsByType(4)
        element_node_indices = np.array(element_node_tags).reshape(-1, 4) - 1  # Convert to 0-based indexing
    except ValueError:
        print("No tetrahedral elements found.")
        element_node_indices = np.zeros((0, 4), dtype=int)

    print(f"Structured meshing complete. Time elapsed: {time.time() - start_time:.2f} seconds")
    return node_coords, element_node_indices