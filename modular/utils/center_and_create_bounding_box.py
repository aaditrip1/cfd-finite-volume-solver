import numpy as np
import math
import gmsh

def center_and_create_bounding_box(geometry_tag, box_padding, file_ext):

    print("📐 Centering geometry and creating bounding box...")

    # Get all entities of specified type
    entities = gmsh.model.getEntities(geometry_tag)

    # STL: create volume from surface loop
    if file_ext == ".stl" and geometry_tag == 3:
        print("🔧 Creating volume from STL surface mesh...")
        surface_tags = [s[1] for s in gmsh.model.getEntities(2)]
        surface_loop = gmsh.model.occ.addSurfaceLoop(surface_tags)
        volume_tag = gmsh.model.occ.addVolume([surface_loop])
        entities = [(3, volume_tag)]
        gmsh.model.occ.synchronize()

    if not entities:
        raise RuntimeError("❌ No valid volume entities to box.")

    # Bounding box
    bbox = gmsh.model.getBoundingBox(*entities[0])
    for ent in entities[1:]:
        bb = gmsh.model.getBoundingBox(*ent)
        bbox = [
            min(bbox[0], bb[0]), min(bbox[1], bb[1]), min(bbox[2], bb[2]),
            max(bbox[3], bb[3]), max(bbox[4], bb[4]), max(bbox[5], bb[5])
        ]
    center = [(bbox[0] + bbox[3]) / 2, (bbox[1] + bbox[4]) / 2, (bbox[2] + bbox[5]) / 2]

    gmsh.model.occ.translate(entities, -center[0], -center[1], -center[2])
    gmsh.model.occ.rotate(entities, 0, 0, 0, 0, 0, 1, math.pi)
    gmsh.model.occ.synchronize()

    print("📏 Geometry centered and flipped.")

    px, py, pz = box_padding
    box_min = np.array([-px, -py, -pz])
    box_max = np.array([ px,  py,  pz])

    box_tag = gmsh.model.occ.addBox(
        box_min[0], box_min[1], box_min[2],
        box_max[0] - box_min[0],
        box_max[1] - box_min[1],
        box_max[2] - box_min[2]
    )

    gmsh.model.occ.synchronize()
    print("✅ Bounding box created.")

    return box_tag, box_min, box_max



def center_and_create_bounding_box_r(geometry_tag, box_padding, file_ext):
    print("📐 Centering geometry and creating bounding box...")

    # --- Step 1: Get original solid entities ---
    solid_entities = gmsh.model.getEntities(geometry_tag)  # Typically (3, tag) for volumes

    # STL: create a volume from surface loop if STL input
    if file_ext == ".stl" and geometry_tag == 3:
        print("🔧 Creating volume from STL surface mesh...")
        surface_tags = [s[1] for s in gmsh.model.getEntities(2)]
        surface_loop = gmsh.model.occ.addSurfaceLoop(surface_tags)
        volume_tag = gmsh.model.occ.addVolume([surface_loop])
        solid_entities = [(3, volume_tag)]
        gmsh.model.occ.synchronize()

    if not solid_entities:
        raise RuntimeError("❌ No valid volume entities to box.")

    # --- Step 2: Center and flip geometry ---
    bbox = gmsh.model.getBoundingBox(*solid_entities[0])
    for ent in solid_entities[1:]:
        bb = gmsh.model.getBoundingBox(*ent)
        bbox = [
            min(bbox[0], bb[0]), min(bbox[1], bb[1]), min(bbox[2], bb[2]),
            max(bbox[3], bb[3]), max(bbox[4], bb[4]), max(bbox[5], bb[5])
        ]
    center = [(bbox[0] + bbox[3]) / 2, (bbox[1] + bbox[4]) / 2, (bbox[2] + bbox[5]) / 2]

    gmsh.model.occ.translate(solid_entities, -center[0], -center[1], -center[2])
    gmsh.model.occ.rotate(solid_entities, 0, 0, 0, 0, 0, 1, math.pi)
    gmsh.model.occ.synchronize()
    print("📏 Geometry centered and flipped.")

    # --- Step 3: Create the fluid bounding box ---
    px, py, pz = box_padding
    box_min = np.array([-px, -py, -pz])
    box_max = np.array([ px,  py,  pz])

    box_tag = gmsh.model.occ.addBox(
        box_min[0], box_min[1], box_min[2],
        box_max[0] - box_min[0],
        box_max[1] - box_min[1],
        box_max[2] - box_min[2]
    )
    gmsh.model.occ.synchronize()
    print("✅ Bounding box created.")

    # --- Step 4: Subtract solid geometry from fluid box ---
    print("✂️  Subtracting geometry from fluid box...")
    cut_result = gmsh.model.occ.cut([(3, box_tag)], solid_entities, removeObject=False)
    fluid_entities = cut_result[0]  # Define before using
    gmsh.model.occ.synchronize()

    # Now safely compute solid entities
    all_vols_after_cut = gmsh.model.getEntities(3)
    fluid_tags = set(tag for (dim, tag) in fluid_entities)
    solid_entities = [(3, tag) for (dim, tag) in all_vols_after_cut if tag not in fluid_tags]

    print(f"All volume entities: {all_vols_after_cut}")
    print(f"Fluid entities: {fluid_entities}")
    print(f"Solid entities: {solid_entities}")

    return fluid_entities, box_min, box_max, solid_entities