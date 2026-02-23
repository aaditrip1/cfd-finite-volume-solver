import gmsh
import os

def load_geometry(file_path: str):
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"❌ Geometry file not found: {file_path}")

    ext = os.path.splitext(file_path)[-1].lower()
    if ext not in [".step", ".stp", ".stl"]:
        raise ValueError("❌ Unsupported file type. Use STEP (.step/.stp) or STL (.stl)")

    print(f"📦 Loading {ext.upper()} geometry into GMSH...")

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 1.0)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 5.0)

    if ext == ".stl":
        gmsh.model.add("model_from_stl")
        gmsh.merge(file_path)
    else:
        gmsh.open(file_path)

    gmsh.model.occ.synchronize()

    volumes = gmsh.model.getEntities(dim=3)
    return volumes, ext