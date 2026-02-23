import numpy as np

def initialize_phi(cells, U_infinity, x_shift):
    """
    Initializes φ (potential) for all cells using φ = U∞ · (centroid + x_shift),
    and identifies outer boundary cells based on face metadata.

    Returns:
        outer_boundary_cells: set of cell indices
        x_shift: float applied to all centroids to shift φ = 0 at inlet
    """
    outer_boundary_cells = set()

    for i, cell in enumerate(cells):
        centroid = np.array(cell["centroid"], dtype=float).flatten()
        if centroid.shape != (3,):
            print(f"⚠️ Skipping malformed centroid at cell {i}: {cell.get('centroid')}")
            cell["phi"] = 0.0
        else:
            shifted_centroid = centroid + np.array([x_shift, 0.0, 0.0])
            cell["phi"] = np.dot(U_infinity, shifted_centroid)

        # Identify outer boundary cells: non-surface faces with outer normals
        for face_key in ["Face1", "Face2", "Face3", "Face4"]:
            face = cell.get(face_key, {})
            if not face.get("is_surface") and "outsidesurfacenormals" in face:
                outer_boundary_cells.add(i)
                break
    # Assign velocity explicitly to outer boundary cells
    for i in outer_boundary_cells:
        cells[i]["U"] = U_infinity.copy()

    return outer_boundary_cells




def initialize_phi_n(cells, U_infinity, x_shift):
    """
    Assigns Dirichlet BC only to outer boundary cells using:
    φ = U∞ · (centroid + x_shift), only where face normal exits domain.

    All other cells (interior/surface) have φ = None, to be solved later.
    """
    outer_boundary_cells = set()

    for i, cell in enumerate(cells):
        centroid = np.array(cell["centroid"], dtype=float).flatten()

        if centroid.shape != (3,):
            print(f"⚠️ Skipping malformed centroid at cell {i}: {cell.get('centroid')}")
            cell["phi"] = 0
            continue

        is_outer = False
        for face_key in ["Face1", "Face2", "Face3", "Face4"]:
            face = cell.get(face_key)
            if not face or face.get("is_surface"):
                continue
            if "outsidesurfacenormals" in face:
                is_outer = True
                break

        if is_outer:
            shifted_centroid = centroid + np.array([x_shift, 0.0, 0.0])
            cell["phi"] = np.dot(U_infinity, shifted_centroid)
            outer_boundary_cells.add(i)
        else:
            for face_key in ["Face1", "Face2", "Face3", "Face4"]:
                if "outsidesurfacenormals" in face:
                    shifted_centroid = centroid + np.array([x_shift, 0.0, 0.0])
                    cell["phi"] = np.dot(U_infinity, shifted_centroid)                    
                else:
                    cell["phi"] = 0

    return outer_boundary_cells
