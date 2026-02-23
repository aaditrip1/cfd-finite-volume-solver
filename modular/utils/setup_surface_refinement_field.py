import gmsh

def setup_surface_refinement_field(diag_threshold, box_tag, size_min, size_max, dist_min, dist_max):
    """
    Sets up a GMSH distance-based field for mesh refinement near STEP model surfaces.
    Excludes the outer bounding box.
    """
    # --- Identify candidate airfoil surfaces ---
    entities_2D = gmsh.model.getEntities(dim=2)
    airfoil_surface_tags = []

    threshold = diag_threshold

    for dim, tag in entities_2D:
        bbox = gmsh.model.getBoundingBox(dim, tag)
        diag = ((bbox[3] - bbox[0])**2 + (bbox[4] - bbox[1])**2 + (bbox[5] - bbox[2])**2)**0.5
        if diag < threshold:  # heuristic
            airfoil_surface_tags.append(tag)
            #print(f"🌀 Likely airfoil surface: tag={tag}, diag={diag:.2f}")

    # --- Get model and box surfaces ---
    volumes = gmsh.model.getEntities(3)
    model_volumes = [v for v in volumes if v[1] != box_tag]

    model_faces = gmsh.model.getBoundary(model_volumes, oriented=False, combined=False)
    model_surfaces = [tag for (dim, tag) in model_faces if dim == 2]

    all_surfaces = [tag for (dim, tag) in gmsh.model.getEntities(2)]
    box_surfaces = list(set(all_surfaces) - set(model_surfaces))

    # --- Distance field ---
    field_dist = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(field_dist, "FacesList", model_surfaces)

    field_size = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(field_size, "InField", field_dist)
    gmsh.model.mesh.field.setNumber(field_size, "SizeMin", size_min)
    gmsh.model.mesh.field.setNumber(field_size, "SizeMax", size_max)
    gmsh.model.mesh.field.setNumber(field_size, "DistMin", dist_min)
    gmsh.model.mesh.field.setNumber(field_size, "DistMax", dist_max)
    gmsh.model.mesh.field.setAsBackgroundMesh(field_size)

    # --- Build face_tag → parent volume(s) map ---
    parent_map = {}
    for dim, volTag in model_volumes:
        for (fDim, fTag) in gmsh.model.getBoundary([(3, volTag)], oriented=False, combined=False):
            if fDim == 2:
                parent_map.setdefault(fTag, []).append(volTag)

    # --- Optionally return metadata (useful for DB or debugging) ---
    surface_metadata = []
    for faceTag in model_surfaces:
        bb = gmsh.model.getBoundingBox(2, faceTag)
        surface_metadata.append({
            "face_tag": faceTag,
            "parent_volume_tags": ";".join(map(str, parent_map.get(faceTag, []))),
            "x_min": bb[0], "y_min": bb[1], "z_min": bb[2],
            "x_max": bb[3], "y_max": bb[4], "z_max": bb[5],
        })

    return model_surfaces, box_surfaces



def setup_surface_refinement_field_r(
    solid_entities, box_tag, size_min, size_max, dist_min, dist_max
):
    """
    Sets up a GMSH distance-based field for mesh refinement near solid surfaces.
    Excludes the outer bounding box.
    """
    print("🎯 Setting up surface refinement field...")

    # Use passed-in solid entities directly
    model_volumes = solid_entities

    # Get faces of the solid objects
    model_faces = gmsh.model.getBoundary(model_volumes, oriented=False, combined=False)
    model_surfaces = [tag for (dim, tag) in model_faces if dim == 2]

    # Exclude box surfaces from global surface list
    all_surfaces = [tag for (dim, tag) in gmsh.model.getEntities(2)]
    box_surfaces = list(set(all_surfaces) - set(model_surfaces))

    # Create distance field based on solid surfaces
    field_dist = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(field_dist, "FacesList", model_surfaces)

    field_size = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(field_size, "InField", field_dist)
    gmsh.model.mesh.field.setNumber(field_size, "SizeMin", size_min)
    gmsh.model.mesh.field.setNumber(field_size, "SizeMax", size_max)
    gmsh.model.mesh.field.setNumber(field_size, "DistMin", dist_min)
    gmsh.model.mesh.field.setNumber(field_size, "DistMax", dist_max)
    gmsh.model.mesh.field.setAsBackgroundMesh(field_size)

    # Optional: build face → parent volume mapping
    parent_map = {}
    for dim, volTag in model_volumes:
        for (fDim, fTag) in gmsh.model.getBoundary([(3, volTag)], oriented=False, combined=False):
            if fDim == 2:
                parent_map.setdefault(fTag, []).append(volTag)

    # Optional: return surface metadata for debugging
    surface_metadata = []
    for faceTag in model_surfaces:
        bb = gmsh.model.getBoundingBox(2, faceTag)
        surface_metadata.append({
            "face_tag": faceTag,
            "parent_volume_tags": ";".join(map(str, parent_map.get(faceTag, []))),
            "x_min": bb[0], "y_min": bb[1], "z_min": bb[2],
            "x_max": bb[3], "y_max": bb[4], "z_max": bb[5],
        })

    print(f"✅ Applied refinement to {len(model_surfaces)} surfaces.")
    return model_surfaces, box_surfaces