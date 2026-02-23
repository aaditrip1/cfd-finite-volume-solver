import numpy as np

def compute_pressure_forces(cells, face_lookup):
    """
    Computes total pressure force on the airfoil surface using face normals and pressure values.

    Parameters:
        cells (list): List of cell dictionaries, each with 'P'.
        face_lookup (dict): Face ID to face data dictionary, including area and normal.

    Returns:
        F_pressure (np.array): Total force vector [Fx, Fy, Fz].
        drag (float): X-component of pressure force.
        lift (float): Z-component of pressure force.
        surface_face_count (int): Number of surface faces processed.
    """
    F_pressure = np.zeros(3)
    surface_face_count = 0

    for face in face_lookup.values():
        if face.get("is_surface") and "surface_normal" in face:
            # Average pressure from adjacent cells
            P_sum = 0.0
            count = 0
            for cid in face["cells"]:
                P_sum += cells[cid]["P"]
                count += 1
            P_avg = P_sum / count if count > 0 else 0.0

            A = face["area"]
            n = face["surface_normal"]

            F_pressure -= P_avg * A * n  # Pressure acts inward
            surface_face_count += 1

    drag = np.dot(F_pressure, np.array([1.0, 0.0, 0.0]))
    lift = np.dot(F_pressure, np.array([0.0, 0.0, 1.0]))

    return F_pressure, drag, lift, surface_face_count