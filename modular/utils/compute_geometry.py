import gmsh

def compute_geometry(volumes):
    bbox = gmsh.model.getBoundingBox(*volumes[0])
    for v in volumes[1:]:
        bb = gmsh.model.getBoundingBox(*v)
        bbox = [
            min(bbox[0], bb[0]), min(bbox[1], bb[1]), min(bbox[2], bb[2]),
            max(bbox[3], bb[3]), max(bbox[4], bb[4]), max(bbox[5], bb[5])
        ]

    x_range = bbox[3] - bbox[0]
    y_range = bbox[4] - bbox[1]
    z_range = bbox[5] - bbox[2]

    print(f"📏 Airfoil geometry size (before centering):")
    print(f"   ▸ X Range: {x_range:.2f} mm")
    print(f"   ▸ Y Range: {y_range:.2f} mm")
    print(f"   ▸ Z Range: {z_range:.2f} mm")

    return x_range, y_range, z_range