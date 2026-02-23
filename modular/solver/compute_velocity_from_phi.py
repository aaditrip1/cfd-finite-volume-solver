import numpy as np

def compute_initial_velocity_from_phi(cells, U_infinity, x_shift, outer_boundary_cells=None):
    """
    Computes velocity U = -∇φ for all cells based on potential field φ.
    
    Parameters:
        cells: list of cell dictionaries, each with centroid, neighbors, and faces
        U_infinity: numpy array (3,) specifying free-stream velocity
        x_shift: float, inlet shift to ensure φ = 0 starts at inlet
        outer_boundary_cells: set of cell indices with known Dirichlet velocity BC
    """
    if outer_boundary_cells is None:
        outer_boundary_cells = set()

    # Step 1: Estimate ∇φ and derive velocity field
    for i, cell in enumerate(cells):
        if i in outer_boundary_cells:
            cell["U"] = U_infinity.copy()
            continue

        phi_G = cell["phi"]
        G_pos = np.array(cell["centroid"])

        D = []
        dphi = []

    # Step 2: Build stencil using neighbor centroids
        for neighbor in cell.get("neighbors", []):
            nid = neighbor.get("neighbor_id")
            if not isinstance(nid, int):
                continue

            Nf_pos = np.array(cells[nid]["centroid"])
            phi_Nf = cells[nid]["phi"]

            dvec = Nf_pos - G_pos
            delta_phi = phi_Nf - phi_G

            D.append(dvec)
            dphi.append(delta_phi)

    # Step 3: Least squares fit for ∇φ
        if len(D) >= 3:
            grad_phi, *_ = np.linalg.lstsq(np.array(D), np.array(dphi), rcond=None)
        else:
            grad_phi = np.zeros(3)

    #Step 4: Tangency enforcement if touching surface
        is_surface = any(face.get("is_surface") for face in [cell["Face1"], cell["Face2"], cell["Face3"], cell["Face4"]])
        if is_surface:
            normals = []
            for face_key in ["Face1", "Face2", "Face3", "Face4"]:
                face = cell[face_key]
                if face.get("is_surface"):
                    normal = face.get(f"normal_from_{i}")
                    if normal is not None:
                        normals.append(np.array(normal))

            if normals:
                avg_n = np.mean(normals, axis=0)
                norm_len = np.linalg.norm(avg_n)
                if norm_len > 0:
                    avg_n /= norm_len

                    # Project ∇φ to tangent plane
                    grad_phi -= np.dot(grad_phi, avg_n) * avg_n

                    if i == 22712:
                        print(f"[{i}] Projected ∇φ after tangency (before flattening): {grad_phi}")

                    # Clamp magnitude
#                    grad_mag = np.linalg.norm(grad_phi)
#                    if grad_mag > 1.0:
#                        grad_phi = (grad_phi / grad_mag) * 1.0

                    # If pointing into surface, flatten
                    if np.dot(grad_phi, avg_n) < -1e-5:
                        print(f"⚠️ Surface centroid {i}: ∇φ pointed into surface. Flattening.")
                        grad_phi -= np.dot(grad_phi, avg_n) * avg_n

        cell["U"] = grad_phi

    # Step 5: Report stagnation zones
    stagnant = [i for i, cell in enumerate(cells) if np.linalg.norm(cell["U"]) < 1e-6]
    print(f"🧊 {len(stagnant)} cells have near-zero velocity.")
    print("✅ Velocity field updated using current φ.")




def recompute_velocity_after_solve(cells, U_infinity, outer_boundary_cells=None):
    """
    Recomputes velocity U = -∇φ for all cells after Laplace solve, using existing φ values.

    Parameters:
        cells: list of cell dictionaries, each with centroid, neighbors, and faces
        U_infinity: numpy array (3,) specifying free-stream velocity
        outer_boundary_cells: set of cell indices with known Dirichlet velocity BC
    """
    if outer_boundary_cells is None:
        outer_boundary_cells = set()

    for i, cell in enumerate(cells):
        if i in outer_boundary_cells:
            cell["U"] = U_infinity.copy()
            continue

        D = []
        dphi = []

        for neighbor in cell.get("neighbors", []):
            nid = neighbor.get("neighbor_id")
            if not isinstance(nid, int):
                continue

            dvec = np.array(neighbor["neighbor_xyz"]) - np.array(cell["centroid"])
            delta_phi = cells[nid]["phi"] - cell["phi"]

            D.append(dvec)
            dphi.append(delta_phi)

        if len(D) >= 3:
            grad_phi, *_ = np.linalg.lstsq(np.array(D), np.array(dphi), rcond=None)
        else:
            grad_phi = np.zeros(3)

        # Enforce tangency if surface
        is_surface = any(face.get("is_surface") for face in [cell["Face1"], cell["Face2"], cell["Face3"], cell["Face4"]])
        if is_surface:
            normals = []
            for face_key in ["Face1", "Face2", "Face3", "Face4"]:
                face = cell[face_key]
                if face.get("is_surface"):
                    n = face.get(f"normal_from_{i}")
                    if n is not None:
                        normals.append(np.array(n))

            if normals:
                avg_n = np.mean(normals, axis=0)
                norm_len = np.linalg.norm(avg_n)
                if norm_len > 0:
                    avg_n /= norm_len
                    grad_phi -= np.dot(grad_phi, avg_n) * avg_n

        cell["U"] = grad_phi

    # Stagnation reporting (optional)
    stagnant = [i for i, cell in enumerate(cells) if np.linalg.norm(cell["U"]) < 1e-6]
    print(f"🧊 {len(stagnant)} cells have near-zero velocity.")
    print("🔁 Velocity field recomputed from φ post-solve.")






def compute_initial_velocity_from_phi_rev(cells, U_infinity, outer_boundary_cells=None):
    if outer_boundary_cells is None:
        outer_boundary_cells = set()

    # Step 1: Estimate ∇φ and derive velocity field
    for i, cell in enumerate(cells):
        if i in outer_boundary_cells:
            cell["U"] = U_infinity.copy()
            continue

        phi_G = cell["phi"]
        G_pos = np.array(cell["centroid"])

        D = []
        dphi = []

    #Step 2: Tangency enforcement if touching surface
        is_surface = any(face.get("is_surface") for face in [cell["Face1"], cell["Face2"], cell["Face3"], cell["Face4"]])
        if is_surface:
            normals = []
            for face_key in ["Face1", "Face2", "Face3", "Face4"]:
                face = cell[face_key]
                if face.get("is_surface"):
                    normal = face.get(f"normal_from_{i}")
                    if normal is not None:
                        normals.append(np.array(normal))

            if normals:
                avg_n = np.mean(normals, axis=0)
                norm_len = np.linalg.norm(avg_n)
                if norm_len > 0:
                    avg_n /= norm_len

                    # Project ∇φ to tangent plane
                    grad_phi -= np.dot(grad_phi, avg_n) * avg_n

                    # Clamp magnitude
                    grad_mag = np.linalg.norm(grad_phi)
                    if grad_mag > 1.0:
                        grad_phi = (grad_phi / grad_mag) * 1.0

                    # If pointing into surface, flatten
                    if np.dot(grad_phi, avg_n) < -1e-5:
                        print(f"⚠️ Surface centroid {i}: ∇φ pointed into surface. Flattening.")
                        grad_phi -= np.dot(grad_phi, avg_n) * avg_n

    # Step 3: Build stencil using LSTQ on surface centroids only as b is ZERO for all others
        is_surface = any(face.get("is_surface") for face in [cell["Face1"], cell["Face2"], cell["Face3"], cell["Face4"]])
        if is_surface:
            for neighbor in cell.get("neighbors", []):
                nid = neighbor.get("neighbor_id")
                if not isinstance(nid, int):
                    continue

                Nf_pos = np.array(cells[nid]["centroid"])
                phi_Nf = cells[nid]["phi"]

                dvec = Nf_pos - G_pos
                delta_phi = phi_Nf - phi_G

                D.append(dvec)
                dphi.append(delta_phi)

        # Step 4: Least squares fit for ∇φ
            if len(D) >= 3:
                grad_phi, *_ = np.linalg.lstsq(np.array(D), np.array(dphi), rcond=None)
            else:
                grad_phi = np.zeros(3)



    # Step 5: Report stagnation zones
    stagnant = [i for i, cell in enumerate(cells) if np.linalg.norm(cell["U"]) < 1e-6]
    print(f"🧊 {len(stagnant)} cells have near-zero velocity.")
    print("✅ Velocity field updated using current φ.")


def compute_initial_velocity_from_phi_at(cells, U_infinity, x_shift, outer_boundary_cells=None):
    """
    Computes velocity U = -∇φ for all cells based on potential field φ.
    
    Parameters:
        cells: list of cell dictionaries, each with centroid, neighbors, and faces
        U_infinity: numpy array (3,) specifying free-stream velocity
        x_shift: float, inlet shift to ensure φ = 0 starts at inlet
        outer_boundary_cells: set of cell indices with known Dirichlet velocity BC
    """
    if outer_boundary_cells is None:
        outer_boundary_cells = set()

    # Step 1: Estimate ∇φ and derive velocity field
    for i, cell in enumerate(cells):
        if i in outer_boundary_cells:
            cell["U"] = U_infinity.copy()
            continue

        phi_G = cell["phi"]
        G_pos = np.array(cell["centroid"])

        D = []
        dphi = []

    # Step 2: Build stencil using neighbor centroids
        for neighbor in cell.get("neighbors", []):
            nid = neighbor.get("neighbor_id")
            if not isinstance(nid, int):
                continue

            Nf_pos = np.array(cells[nid]["centroid"])
            phi_Nf = cells[nid]["phi"]

            dvec = Nf_pos - G_pos
            delta_phi = phi_Nf - phi_G

            D.append(dvec)
            dphi.append(delta_phi)

    # Step 3: Least squares fit for ∇φ
        if len(D) >= 3:
            grad_phi, *_ = np.linalg.lstsq(np.array(D), np.array(dphi), rcond=None)
        else:
            grad_phi = np.zeros(3)

    #Step 4: Tangency enforcement if touching surface
        is_surface = any(face.get("is_surface") for face in [cell["Face1"], cell["Face2"], cell["Face3"], cell["Face4"]])
        if is_surface:
            normals = []
            for face_key in ["Face1", "Face2", "Face3", "Face4"]:
                face = cell[face_key]
                if face.get("is_surface"):
                    normal = face.get(f"normal_from_{i}")
                    if normal is not None:
                        normals.append(np.array(normal))

            if normals:
                avg_n = np.mean(normals, axis=0)
                norm_len = np.linalg.norm(avg_n)
                if norm_len > 0:
                    avg_n /= norm_len

                    # Project ∇φ to tangent plane
                    grad_phi -= np.dot(grad_phi, avg_n) * avg_n

                    if i == 22712:
                        print(f"[{i}] Projected ∇φ after tangency (before flattening): {grad_phi}")

                    # Clamp magnitude
#                    grad_mag = np.linalg.norm(grad_phi)
#                    if grad_mag > 1.0:
#                        grad_phi = (grad_phi / grad_mag) * 1.0


                    # If pointing into surface, flatten
                    if np.dot(grad_phi, avg_n) < -1e-5:
                        print(f"⚠️ Surface centroid {i}: ∇φ pointed into surface. Flattening.")
                        grad_phi -= np.dot(grad_phi, avg_n) * avg_n

        # Always set velocity
        cell["U"] = grad_phi

    # Step 5: Report stagnation zones
    stagnant = [i for i, cell in enumerate(cells) if np.linalg.norm(cell["U"]) < 1e-6]
    print(f"🧊 {len(stagnant)} cells have near-zero velocity.")
    print("✅ Velocity field updated using current φ.")

    # Step 6: Recompute φ from ∇φ and shifted centroid
    for i, cell in enumerate(cells):
        is_surface = any(face.get("is_surface") for face in [cell["Face1"], cell["Face2"], cell["Face3"], cell["Face4"]])
        if is_surface:
            relative_centroid = np.array(cell["centroid"]) + np.array([x_shift, 0.0, 0.0])
            phi_from_grad = np.dot(cell["U"], relative_centroid)
            cell["phi"] = phi_from_grad


def recompute_velocity_after_solve_at(
    cells,
    U_infinity,
    outer_boundary_cells=None,
    min_distance=1e-6
):
    """
    Recompute U = -∇φ for all cells based on the potential field φ.
    Matches behavior of initialization: fixes U to U_infinity for outer boundary cells.
    Applies tangency enforcement on surface cells.
    """
    if outer_boundary_cells is None:
        outer_boundary_cells = set()
    else:
        outer_boundary_cells = set(outer_boundary_cells)

    stagnant = 0

    for i, cell in enumerate(cells):
        # Fix velocity to U_infinity for known boundary cells
       # if i in outer_boundary_cells:
            #cell["U"] = U_infinity.copy()
           # continue

        phi_G = cell["phi"]
        G_pos = np.array(cell["centroid"])

        D = []
        dphi = []

        for neighbor in cell.get("neighbors", []):
            nid = neighbor.get("neighbor_id")
            if not isinstance(nid, int):
                continue

            Nf_pos = np.array(cells[nid]["centroid"])
            phi_Nf = cells[nid]["phi"]

            dvec = Nf_pos - G_pos
            delta_phi = phi_Nf - phi_G

            D.append(dvec)
            dphi.append(delta_phi)

        if len(D) >= 3:
            grad_phi, *_ = np.linalg.lstsq(np.array(D), np.array(dphi), rcond=None)
        else:
            grad_phi = np.zeros(3)

        # Tangency enforcement on surfaces
        is_surface = any((cell.get(face, {}) or {}).get("is_surface")
                         for face in ["Face1", "Face2", "Face3", "Face4"])
        if is_surface:
            normals = []
            for face_key in ["Face1", "Face2", "Face3", "Face4"]:
                face = cell.get(face_key, {})
                if face.get("is_surface"):
                    normal = face.get(f"normal_from_{i}")
                    if normal is not None:
                        normals.append(np.array(normal))

            if normals:
                avg_n = np.mean(normals, axis=0)
                norm_len = np.linalg.norm(avg_n)
                if norm_len > 0:
                    avg_n /= norm_len

                    # Project ∇φ onto tangent plane
                    grad_phi -= np.dot(grad_phi, avg_n) * avg_n

                    if np.dot(grad_phi, avg_n) < -1e-5:
                        print(f"⚠️ Surface centroid {i}: ∇φ pointed into surface. Flattening.")
                        grad_phi -= np.dot(grad_phi, avg_n) * avg_n

        cell["U"] = grad_phi

    stagnant = [i for i, cell in enumerate(cells) if np.linalg.norm(cell["U"]) < 1e-6]
    print(f"🧊 {len(stagnant)} cells have near-zero velocity.")
    print("✅ Velocity field updated using current φ.")







def recompute_velocity_after_solve_w(cells, U_infinity, outer_boundary_cells=None):
    """
    Recomputes velocity U = -∇φ for all cells after Laplace solve, using existing φ values.

    Parameters:
        cells: list of cell dictionaries, each with centroid, neighbors, and faces
        U_infinity: numpy array (3,) specifying free-stream velocity
        outer_boundary_cells: set of cell indices with known Dirichlet velocity BC
    """
    if outer_boundary_cells is None:
        outer_boundary_cells = set()

    for i, cell in enumerate(cells):
        if i in outer_boundary_cells:
            cell["U"] = U_infinity.copy()
            continue

        D, dphi, W = [], [], []

        G_pos = np.array(cell["centroid"])
        phi_G = cell["phi"]

        for neighbor in cell.get("neighbors", []):
            nid = neighbor.get("neighbor_id")
            if not isinstance(nid, int) or nid == i:
                continue

            N_pos = np.array(cells[nid]["centroid"])
            phi_N = cells[nid]["phi"]

            dvec = N_pos - G_pos
            dist = np.linalg.norm(dvec)
            if dist < 1e-6:
                continue

            delta_phi = phi_N - phi_G

            weight = 1.0 / dist  # Inverse distance weighting
            D.append(dvec * weight)
            dphi.append(delta_phi * weight)

        if len(D) >= 3:
            grad_phi, *_ = np.linalg.lstsq(np.array(D), np.array(dphi), rcond=None)
        else:
            grad_phi = np.zeros(3)

        # Enforce tangency if surface
        is_surface = any(face.get("is_surface") for face in [cell["Face1"], cell["Face2"], cell["Face3"], cell["Face4"]])
        if is_surface:
            normals = []
            for face_key in ["Face1", "Face2", "Face3", "Face4"]:
                face = cell[face_key]
                if face.get("is_surface"):
                    n = face.get(f"normal_from_{i}")
                    if n is not None:
                        normals.append(np.array(n))

            if normals:
                avg_n = np.mean(normals, axis=0)
                norm_len = np.linalg.norm(avg_n)
                if norm_len > 0:
                    avg_n /= norm_len
                    grad_phi -= np.dot(grad_phi, avg_n) * avg_n

        cell["U"] = grad_phi

    # Stagnation reporting (optional)
    stagnant = [i for i, cell in enumerate(cells) if np.linalg.norm(cell["U"]) < 1e-6]
    print(f"🧊 {len(stagnant)} cells have near-zero velocity.")
    print("🔁 Velocity field recomputed from φ post-solve.")

