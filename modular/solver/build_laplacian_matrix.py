from petsc4py import PETSc
import numpy as np


def build_laplacian_matrix(cells, outer_boundary_cells):
    from petsc4py import PETSc
    import numpy as np

    N = len(cells)
    A = PETSc.Mat().createAIJ([N, N], nnz=10)
    A.setUp()
    b = PETSc.Vec().createSeq(N)

    min_distance = 1e-3
    outer_set = set(outer_boundary_cells)

    def is_surface_cell(cell):
        return any(face.get("is_surface") for face in [cell.get("Face1"), cell.get("Face2"),
                                                       cell.get("Face3"), cell.get("Face4")])

    for i, cell in enumerate(cells):
        if i in outer_set or is_surface_cell(cell):
            A.setValue(i, i, 1.0)
            b.setValue(i, cell.get("phi", 0.0))
            continue

        diag = 0.0
        for neighbor in cell["neighbors"]:
            nid = neighbor["neighbor_id"]
            if not isinstance(nid, int):
                try:
                    nid = int(nid)
                except (ValueError, TypeError):
                #    print(f"⚠️ Skipping invalid neighbor_id at cell {i}: {nid}")
                    continue
            face = neighbor["connected_face"]    
            A_f = face["area"] if face else 0.0
            d = max(neighbor["distance"], min_distance)
            w = A_f / d
            A.setValue(i, nid, -w)  # Off-diagonal
            diag += w

        A.setValue(i, i, diag)  # Diagonal

    A.assemble()
    b.assemble()

    return A, b

def build_laplacian_matrix_original(cells, outer_boundary_cells, U_infinity, x_shift):
    N = len(cells)
    A = PETSc.Mat().createAIJ([N, N], nnz=10)
    A.setUp()
    b = PETSc.Vec().createSeq(N)

    min_distance = 1e-3

    print(f"🔧 Total cells: {N}")
    print(f"📌 Outer boundary cells provided: {len(outer_boundary_cells)}")
    print(f"📌 U_infinity: {U_infinity}")
    print(f"📌 x_shift: {x_shift}")

    outer_set = set(outer_boundary_cells)
    boundary_phi_vals = []

    for i, cell in enumerate(cells):
        if i in outer_set:
            A.setValue(i, i, 1.0)
            try:
                centroid = np.array(cell["centroid"], dtype=float).flatten()
                if centroid.shape != (3,):
                    raise ValueError
                shifted_centroid = centroid + np.array([x_shift, 0.0, 0.0])
                phi_bc = np.dot(U_infinity, shifted_centroid)
                b.setValue(i, phi_bc)
                boundary_phi_vals.append(phi_bc)
                if len(boundary_phi_vals) <= 5:  # Print first few for inspection
                    print(f"🟢 Boundary cell {i} φ = {phi_bc:.2f}")
            except Exception:
                print(f"⚠️ Skipping malformed centroid at cell {i}: {cell.get('centroid')}")
                b.setValue(i, 0.0)
            continue

        diag = 0.0
        neighbor_count = 0
        for neighbor in cell.get("neighbors", []):
            nid = neighbor.get("neighbor_id")
            if not isinstance(nid, int):
                continue
            face = neighbor.get("connected_face")
            A_f = face.get("area", 0.0) if face else 0.0
            d = max(neighbor.get("distance", 1e-6), min_distance)
            w = A_f / d if d > 0 else 0.0
            diag += w
            A.setValue(i, nid, -w)
            neighbor_count += 1

        if neighbor_count == 0:
            print(f"⚠️ Cell {i} has no valid neighbors.")

        A.setValue(i, i, diag)

    A.assemble()
    b.assemble()

    return A, b


def build_laplacian_matrix_robin(cells, outer_boundary_cells, U_infinity, x_shift):
    N = len(cells)
    A = PETSc.Mat().createAIJ([N, N], nnz=10)
    A.setUp()
    b = PETSc.Vec().createSeq(N)

    min_distance = 1e-3
    outer_set = set(outer_boundary_cells)

    print(f"🔧 Total cells: {N}")
    print(f"📌 Outer boundary cells provided: {len(outer_boundary_cells)}")
    print(f"📌 U_infinity: {U_infinity}")
    print(f"📌 x_shift: {x_shift}")

    surface_neighbor_count = 0
    surface_weight_sum = 0.0

    for i, cell in enumerate(cells):
        if i in outer_set:
            A.setValue(i, i, 1.0)
            try:
                centroid = np.array(cell["centroid"], dtype=float).flatten()
                shifted = centroid + np.array([x_shift, 0.0, 0.0])
                phi_bc = np.dot(U_infinity, shifted)
                b.setValue(i, phi_bc)
                #print(f"🟢 Boundary cell {i} φ = {phi_bc:.2f}")
            except Exception:
                print(f"⚠️ Malformed centroid at {i}: {cell.get('centroid')}")
                b.setValue(i, 0.0)
            continue

        # Dirichlet BC for surface cells (e.g., walls)
        is_surface = any(
            face.get("is_surface")
            for face in [cell.get("Face1"), cell.get("Face2"), cell.get("Face3"), cell.get("Face4")]
        )
        if is_surface:
            A.setValue(i, i, 1.0)
            try:
                centroid = np.array(cell["centroid"], dtype=float).flatten()
                shifted = centroid + np.array([x_shift, 0.0, 0.0])
                phi_sf = np.dot(U_infinity, shifted)
                b.setValue(i, phi_sf)
            except Exception:
                print(f"⚠️ Surface centroid error at {i}: {cell.get('centroid')}")
                b.setValue(i, 0.0)
            continue

        # Internal cell: apply Laplacian
        diag = 0.0
        for neighbor in cell.get("neighbors", []):
            nid = neighbor.get("neighbor_id")
            if not isinstance(nid, int) or nid < 0 or nid >= N:
                continue

            neighbor_cell = cells[nid]
            face = neighbor.get("connected_face")
            A_f = face.get("area", 0.0) if face else 0.0
            d = max(neighbor.get("distance", 1e-6), min_distance)
            w = A_f / d if d > 0 else 0.0

            is_surface_neighbor = any(
                f.get("is_surface")
                for f in [
                    neighbor_cell.get("Face1"),
                    neighbor_cell.get("Face2"),
                    neighbor_cell.get("Face3"),
                    neighbor_cell.get("Face4")
                ]
            )

            if is_surface_neighbor:
                #print(f"✅ Surface neighbor at {nid}, applying Robin φ")
                # Robin-like: use known φ of surface neighbor
                try:
                    centroid = np.array(neighbor_cell["centroid"], dtype=float).flatten()
                    shifted = centroid + np.array([x_shift, 0.0, 0.0])
                    phi_sf = np.dot(U_infinity, shifted)

                    # 🔍 Log only for cell 9 or 397
                    contribution = w * phi_sf
                    if i in {9, 397}:
                        print(f"\n✅ Robin contribution to cell {i} from surface neighbor {nid}")
                        print(f"   🟢 φ_sf: {phi_sf:.4f}, w: {w:.4f}, w*φ_sf: {contribution:.4f}")
                        print(f"   🔢 b[{i}] before: {b.getValue(i):.4f}")
                        print(f"   🔢 Adding: {contribution:.4f}")

                    b.setValue(i, b.getValue(i) + w * phi_sf)
                    diag += w
                    surface_neighbor_count += 1
                    surface_weight_sum += w
                except Exception:
                    print(f"⚠️ Bad centroid at surface neighbor {nid}")
            else:
                A.setValue(i, nid, -w)
                diag += w

        A.setValue(i, i, diag)  # ✅ safe; use the `diag` you’re already summing

    A.assemble()
    b.assemble()

    print(f"🔄 {surface_neighbor_count} surface neighbors processed with total influence weight: {surface_weight_sum:.2f}")

    # Optional: inspect matrix rows for sample surface cells
    surface_cell_indices = [
        i for i, cell in enumerate(cells)
        if any(face.get("is_surface") for face in [
            cell.get("Face1"), cell.get("Face2"),
            cell.get("Face3"), cell.get("Face4")
        ])
    ]

    print("\n🔎 Inspecting matrix rows for sample surface cells:")
    for sample_row in surface_cell_indices[:3]:
        row_vals = A.getValues(sample_row, range(N))
        nonzero_vals = [(j, v) for j, v in enumerate(row_vals) if abs(v) > 1e-10]
        print(f"\n🧾 Matrix Row[{sample_row}] Non-Zero Entries: {nonzero_vals}")
        print(f"➡️ b[{sample_row}] = {b.getValue(sample_row):.4f}")
        print(f"📍 Centroid: {cells[sample_row].get('centroid')}")

    b_array = b.getArray()
    print(f"\n📊 b Stats → min: {np.min(b_array):.2f}, max: {np.max(b_array):.2f}, mean: {np.mean(b_array):.2f}")

    return A, b



def build_laplacian_matrix_robin_full(cells, outer_boundary_cells, U_infinity, x_shift=0.0, alpha=0.1):
    """
    Constructs the Laplacian matrix A and RHS vector b for potential flow with:
    - Dirichlet outer boundary conditions (based on U_infinity · (x + x_shift))
    - Robin boundary condition for surface cells with tangency enforcement

    Args:
        cells: list of cell dicts
        outer_boundary_cells: set of indices
        U_infinity: np.array of shape (3,)
        x_shift: float to offset inlet/outlet positions
        alpha: Robin penalty coefficient
    Returns:
        A: PETSc.Mat
        b: PETSc.Vec
    """
    N = len(cells)
    A = PETSc.Mat().createAIJ([N, N], nnz=10)
    A.setUp()
    b = PETSc.Vec().createSeq(N)

    min_distance = 1e-3
    outer_set = set(outer_boundary_cells)

    for i, cell in enumerate(cells):
        centroid = np.array(cell["centroid"])
        shifted_centroid = centroid + np.array([x_shift, 0.0, 0.0])

        if i in outer_set:
            # Dirichlet BC
            phi_bc = np.dot(U_infinity, shifted_centroid)
            A.setValue(i, i, 1.0)
            b.setValue(i, phi_bc)
            continue

        diag = 0.0

        # Interior stencil
        for neighbor in cell.get("neighbors", []):
            nid = neighbor.get("neighbor_id")
            if not isinstance(nid, int) or nid < 0 or nid >= N:
                continue

            face = neighbor.get("connected_face")
            A_f = face.get("area", 0.0) if face else 0.0
            d = max(neighbor.get("distance", 1e-6), min_distance)
            w = A_f / d if d > 0 else 0.0

            A.setValue(i, nid, -w)
            diag += w

        # Robin condition for surface cells
        is_surface = any(
            face.get("is_surface")
            for face in [cell.get("Face1"), cell.get("Face2"), cell.get("Face3"), cell.get("Face4")]
        )

        if is_surface:
            # Compute projected φ along tangential direction
            normals = []
            for face_key in ["Face1", "Face2", "Face3", "Face4"]:
                face = cell.get(face_key)
                if face and face.get("is_surface"):
                    n = face.get(f"normal_from_{i}")
                    if n is not None:
                        normals.append(np.array(n))

            if normals:
                avg_n = np.mean(normals, axis=0)
                norm = np.linalg.norm(avg_n)
                if norm > 0:
                    avg_n /= norm
                    # Project U∞ to tangent plane
                    U_tangent = U_infinity - np.dot(U_infinity, avg_n) * avg_n
                else:
                    U_tangent = U_infinity.copy()
            else:
                U_tangent = U_infinity.copy()

            phi_sf = np.dot(U_tangent, shifted_centroid)
            diag += alpha
            b.setValue(i, b.getValue(i) + alpha * phi_sf)

        A.setValue(i, i, diag)

    A.assemble()
    b.assemble()
    return A, b


def build_laplacian_matrix_with_ghost(cells, ghost_cells, outer_boundary_cells, U_infinity, x_shift):
    # Step 1: Combine cells + ghost cells and assign indices
    all_cells = cells + ghost_cells
    N = len(all_cells)
    ghost_offset = len(cells)
    cell_id_to_index = {}

    for idx, cell in enumerate(all_cells):
        if cell.get("is_ghost"):
            cell_id = f"ghost_{idx - ghost_offset}"
        else:
            cell_id = idx
        cell["petsc_index"] = idx
        cell_id_to_index[cell_id] = idx

    A = PETSc.Mat().createAIJ([N, N], nnz=10)
    A.setUp()
    b = PETSc.Vec().createSeq(N)

    min_distance = 1e-3
    outer_set = set(outer_boundary_cells)
    boundary_phi_vals = []

    print(f"🔧 Total cells: {len(cells)} + {len(ghost_cells)} ghost cells = {N}")
    print(f"📌 Outer boundary cells: {len(outer_boundary_cells)}")
    print(f"📌 U_infinity: {U_infinity}")
    print(f"📌 x_shift: {x_shift}")

    for i, cell in enumerate(all_cells):
        # Step 2: Dirichlet BC for outer boundary
        if i in outer_set:
            A.setValue(i, i, 1.0)
            try:
                centroid = np.array(cell["centroid"], dtype=float).flatten()
                shifted_centroid = centroid + np.array([x_shift, 0.0, 0.0])
                phi_bc = np.dot(U_infinity, shifted_centroid)
                b.setValue(i, phi_bc)
                boundary_phi_vals.append(phi_bc)
                if len(boundary_phi_vals) <= 5:
                    print(f"🟢 Boundary cell {i} φ = {phi_bc:.2f}")
            except Exception:
                print(f"⚠️ Bad centroid at {i}: {cell.get('centroid')}")
                b.setValue(i, 0.0)
            continue

        # Step 3: Neumann BC for surface cells (weighted ghost gradient)
        is_surface = any(
            face.get("is_surface")
            for face in [cell.get("Face1"), cell.get("Face2"), cell.get("Face3"), cell.get("Face4")]
            if face
        )

        if is_surface:
            ghost_neighbor = next(
                (nbr for nbr in cell.get("neighbors", []) if isinstance(nbr["neighbor_id"], str) and nbr["neighbor_id"].startswith("ghost_")),
                None
            )
            if ghost_neighbor:
                ghost_id = ghost_neighbor["neighbor_id"]
                ghost_idx = cell_id_to_index.get(ghost_id)
                if ghost_idx is not None:
                    # Compute ghost φ from shifted centroid
                    ghost_cell = ghost_cells[ghost_idx - ghost_offset]
                    ghost_centroid = np.array(ghost_cell["centroid"], dtype=float).flatten()
                    shifted_ghost = ghost_centroid + np.array([x_shift, 0.0, 0.0])
                    ghost_phi = np.dot(U_infinity, shifted_ghost)
                    ghost_cell["phi"] = ghost_phi  # Optional

                    # Weight based on flux stencil
                    face = ghost_neighbor.get("connected_face", {})
                    face_area = face.get("area", 1.0)
                    distance = max(ghost_neighbor.get("distance", 1.0), min_distance)
                    weight = face_area / distance

                    A.setValue(i, i, weight)
                    A.setValue(i, ghost_idx, -weight)
                    b.setValue(i, 0.0)
                    print(f"🟠 Neumann: surface {i} ↔ ghost {ghost_id} | φ_ghost = {ghost_phi:.2f}")
                    continue
                else:
                    print(f"❌ Ghost ID not found for surface cell {i}")
            else:
                print(f"⚠️ Surface cell {i} has no ghost — fallback to internal")

        # Step 4: Internal stencil
        diag = 0.0
        neighbor_count = 0
        for neighbor in cell.get("neighbors", []):
            nid = neighbor.get("neighbor_id")
            j = cell_id_to_index.get(nid)
            if j is None or not isinstance(j, int):
                continue
            face = neighbor.get("connected_face")
            A_f = face.get("area", 0.0) if face else 0.0
            d = max(neighbor.get("distance", 1e-6), min_distance)
            w = A_f / d if d > 0 else 0.0
            diag += w
            A.setValue(i, j, -w)
            neighbor_count += 1

        if neighbor_count == 0:
            print(f"⚠️ Cell {i} has no valid neighbors.")

        A.setValue(i, i, diag)

    A.assemble()
    b.assemble()

    # Step 5: Inspect surface cell matrix structure
    print("\n🔎 Inspecting matrix rows for 3 surface cells:")
    checked = 0
    for i, cell in enumerate(cells):
        is_surface = any(
            face.get("is_surface")
            for face in [cell.get("Face1"), cell.get("Face2"), cell.get("Face3"), cell.get("Face4")]
            if face
        )
        if is_surface and checked < 3:
            row_vals = A.getValues(i, range(N))
            nonzero_vals = [(j, v) for j, v in enumerate(row_vals) if abs(v) > 1e-10]
            print(f"\n🧾 Matrix Row[{i}] Non-Zero Entries: {nonzero_vals}")
            print(f"➡️ b[{i}] = {b.getValue(i)}")
            print(f"📍 Centroid: {cell['centroid']} | φ: {cell.get('phi', 'N/A')}")
            checked += 1

    # Step 6: Vector b stats
    b_array = b.getArray()
    print(f"\n📊 b Vector Stats → min: {np.min(b_array):.2f}, max: {np.max(b_array):.2f}, mean: {np.mean(b_array):.2f}")

    return A, b



def build_laplacian_matrix_n(cells, outer_boundary_cells, U_infinity):
    from petsc4py import PETSc
    import numpy as np

    N = len(cells)
    A = PETSc.Mat().createAIJ([N, N], nnz=10)
    A.setUp()
    b = PETSc.Vec().createSeq(N)

    min_distance = 1e-3
    outer_set = set(outer_boundary_cells)

    def is_surface_cell(cell):
        return any(face.get("is_surface") for face in [cell.get("Face1"), cell.get("Face2"),
                                                       cell.get("Face3"), cell.get("Face4")])

    def get_avg_surface_normal(cell, i):
        normals = []
        for face_key in ["Face1", "Face2", "Face3", "Face4"]:
            face = cell.get(face_key, {})
            if face.get("is_surface"):
                n = face.get(f"normal_from_{i}")
                if n is not None:
                    normals.append(np.array(n))
        if normals:
            n_avg = np.mean(normals, axis=0)
            n_norm = np.linalg.norm(n_avg)
            if n_norm > 0:
                return n_avg / n_norm
        return None

    surface_cell_count = 0
    skipped_surface_due_to_normals = 0

    for i, cell in enumerate(cells):
        if i in outer_set:
            A.setValue(i, i, 1.0)
            b.setValue(i, cell.get("phi", 0.0))
            continue

        if is_surface_cell(cell):
            n_hat = get_avg_surface_normal(cell, i)
            if n_hat is None:
                continue

            diag = 0.0
            for neighbor in cell.get("neighbors", []):
                nid = neighbor["neighbor_id"]
                if not isinstance(nid, int):
                    continue

                neighbor_centroid = np.array(cells[nid]["centroid"])
                my_centroid = np.array(cell["centroid"])
                dvec = neighbor_centroid - my_centroid
                d = max(np.linalg.norm(dvec), 1e-5)

                # Tangency: project direction of gradient along normal
                projection = np.dot(dvec, n_hat) / (d * d)  # true 1/length scaling
                A.setValue(i, nid, projection)
                diag -= projection

            A.setValue(i, i, diag)
            b.setValue(i, -np.dot(U_infinity, n_hat))
            continue

        # Standard Laplacian for interior cells
        diag = 0.0
        for neighbor in cell["neighbors"]:
            nid = neighbor["neighbor_id"]
            if not isinstance(nid, int):
                continue

            face = neighbor["connected_face"]
            A_f = face["area"] if face else 0.0
            d = max(neighbor["distance"], min_distance)
            w = A_f / d

            A.setValue(i, nid, -w)  # Off-diagonal
            diag += w

        A.setValue(i, i, diag)

    # Summary after assembly
    print(f"🔢 Total surface cells processed: {surface_cell_count}")
    print(f"⚠️ Surface cells skipped (degenerate normals): {skipped_surface_due_to_normals}")

    A.assemble()
    b.assemble()

    return A, b


def build_laplacian_matrix_n1(cells, outer_boundary_cells, box_min, box_max):
    from petsc4py import PETSc
    import numpy as np

    N = len(cells)
    A = PETSc.Mat().createAIJ([N, N], nnz=10)
    A.setUp()
    b = PETSc.Vec().createSeq(N)

    min_distance = 1e-3
    outer_set = set(outer_boundary_cells)

    def is_surface_cell(cell):
        return any(face.get("is_surface") for face in [cell.get("Face1"), cell.get("Face2"),
                                                       cell.get("Face3"), cell.get("Face4")])

    def get_avg_surface_normal(cell, i):
        normals = []
        for face_key in ["Face1", "Face2", "Face3", "Face4"]:
            face = cell.get(face_key, {})
            if face.get("is_surface"):
                n = face.get(f"normal_from_{i}")
                if n is not None:
                    normals.append(np.array(n))
        if normals:
            n_avg = np.mean(normals, axis=0)
            n_norm = np.linalg.norm(n_avg)
            if n_norm > 0:
                return n_avg / n_norm
        return None

    surface_cell_count = 0
    skipped_surface_due_to_normals = 0
    inlet_tol = 2.0
    for i, cell in enumerate(cells):
        x = cell["centroid"][0]
        if (box_min[0] <= x <= box_min[0] + inlet_tol):
            A.setValue(i, i, 1.0)
            b.setValue(i, cell.get("phi", 0.0))  # inlet anchor
            continue
        elif (box_max[0] - inlet_tol <= x <= box_max[0]):
            A.setValue(i, i, 1.0)
            b.setValue(i, cell.get("phi", 0.0))  # outlet anchor
            continue
        
        if is_surface_cell(cell):
            # Count how many of this cell’s real neighbors are also surface
            surface_neighbors = 0
            for neighbor in cell.get("neighbors", []):
                nid = neighbor.get("neighbor_id")
                if isinstance(nid, int) and is_surface_cell(cells[nid]):
                    surface_neighbors += 1

            surface_cell_count += 1
            n_hat = get_avg_surface_normal(cell, i)
            if n_hat is None:
                skipped_surface_due_to_normals += 1
                continue  # Skip degenerate surface cell

            diag = 0.0
            weights = []
            for neighbor in cell.get("neighbors", []):
                nid = neighbor["neighbor_id"]
                if not isinstance(nid, int):
                    continue

                neighbor_centroid = np.array(cells[nid]["centroid"])
                my_centroid = np.array(cell["centroid"])
                dvec = neighbor_centroid - my_centroid
                d = max(np.linalg.norm(dvec), min_distance)

                # Project along normal direction
                w = np.dot(dvec, n_hat) / d
                weights.append(w)
                A.setValue(i, nid, w)
                diag -= w

            A.setValue(i, i, diag)
            b.setValue(i, 0.0)  # Neumann: zero normal gradient

            if surface_cell_count <= 5:
                print(f"✅ Neumann on cell {i} | normal={n_hat}, surface_neighbors={surface_neighbors}, weights={weights}, diag={diag}")

            continue

        # Standard Laplacian for all other cells
        diag = 0.0
        for neighbor in cell["neighbors"]:
            nid = neighbor["neighbor_id"]
            if not isinstance(nid, int):
                continue

            face = neighbor["connected_face"]
            A_f = face["area"] if face else 0.0
            d = max(neighbor["distance"], min_distance)
            w = A_f / d

            A.setValue(i, nid, -w)  # Off-diagonal
            diag += w

        A.setValue(i, i, diag)

    # Summary after assembly
    print(f"🔢 Total surface cells processed: {surface_cell_count}")
    print(f"⚠️ Surface cells skipped (degenerate normals): {skipped_surface_due_to_normals}")

    A.assemble()
    b.assemble()

    return A, b


#Apply Variability to boundary/Outer on Aadi's recommendation:

def build_laplacian_matrix_n2(cells, outer_boundary_cells, U_infinity):
    from petsc4py import PETSc
    import numpy as np

    N = len(cells)
    A = PETSc.Mat().createAIJ([N, N], nnz=10)
    A.setUp()
    b = PETSc.Vec().createSeq(N)

    outer_set = set(outer_boundary_cells)

    def is_surface_cell(cell):
        return any(face.get("is_surface") for face in [cell.get("Face1"), cell.get("Face2"),
                                                       cell.get("Face3"), cell.get("Face4")])

    def phi_gradient(cell):
        phi_gradient_mag = np.linalg.norm(cell["U"])
        return phi_gradient_mag if phi_gradient_mag > 1e-5 else None

    for i, cell in enumerate(cells):
        if i in outer_set or is_surface_cell(cell):
            dphi_dn = phi_gradient(cell)
            if dphi_dn is None:
                dphi_dn = 0.0

            A.setValue(i, i, 1.0)
            b.setValue(i, cell.get("phi", 0.0))
            continue

        if is_surface_cell(cell):
            dphi_dn = phi_gradient(cell)
            if dphi_dn is None:
                dphi_dn = 0.0

            diag = 0.0
            for neighbor in cell.get("neighbors", []):
                nid = neighbor["neighbor_id"]
                if not isinstance(nid, int):
                    continue
                d = max(neighbor["distance"], 1e-5)
                w = dphi_dn / d  # Optional: replace with projection version
                A.setValue(i, nid, w)
                diag -= w

            A.setValue(i, i, diag)
#            b.setValue(i, dphi_dn)
            continue

        # Standard Laplacian for volume cells
        diag = 0.0
        for neighbor in cell["neighbors"]:
            nid = neighbor["neighbor_id"]
            if not isinstance(nid, int):
                continue
            face = neighbor["connected_face"]
            A_f = face["area"] if face else 0.0
            d = max(neighbor["distance"], 1e-5)
            w = A_f / d

            A.setValue(i, nid, -w)
            diag += w

        A.setValue(i, i, diag)

    A.assemble()
    b.assemble()
    return A, b




def build_laplacian_matrix_n3(cells, outer_boundary_cells, U_infinity):
    from petsc4py import PETSc
    import numpy as np

    N = len(cells)
    A = PETSc.Mat().createAIJ([N, N], nnz=10)
    A.setUp()
    b = PETSc.Vec().createSeq(N)

    outer_set = set(outer_boundary_cells)

    def is_surface_cell(cell):
        return any(face.get("is_surface") for face in [cell.get("Face1"), cell.get("Face2"),
                                                       cell.get("Face3"), cell.get("Face4")])


    def get_avg_surface_normal(cell, i):
        normals = []
        for face_key in ["Face1", "Face2", "Face3", "Face4"]:
            face = cell.get(face_key, {})
            if face.get("is_surface"):
                n = face.get(f"normal_from_{i}")
                if n is not None:
                    normals.append(np.array(n))
        if normals:
            n_avg = np.mean(normals, axis=0)
            n_norm = np.linalg.norm(n_avg)
            if n_norm > 0:
                return n_avg / n_norm
        return None

    def phi_gradient(cell, U_infinity, i):
        n_hat = get_avg_surface_normal(cell, i)
        if n_hat is None:
            return None
        phi_gradient_mag = -np.dot(U_infinity, n_hat)
        return phi_gradient_mag if abs(phi_gradient_mag) > 1e-5 else None
    

    for i, cell in enumerate(cells):
        if i in outer_set:
            A.setValue(i, i, 1.0)
            b.setValue(i, cell.get("phi", 0.0))
            continue

        if is_surface_cell(cell):
            dphi_dn = phi_gradient(cell, U_infinity, i)
            if dphi_dn is None:
                dphi_dn = 0.0

            diag = 0.0
            for neighbor in cell.get("neighbors", []):
                nid = neighbor["neighbor_id"]
                if not isinstance(nid, int):
                    continue
                d = max(neighbor["distance"], 1e-5)
                w = dphi_dn / d  # Optional: replace with projection version
                A.setValue(i, nid, w)
                diag -= w

            A.setValue(i, i, diag)
#            b.setValue(i, dphi_dn)
            continue

        # Standard Laplacian for volume cells
        diag = 0.0
        for neighbor in cell["neighbors"]:
            nid = neighbor["neighbor_id"]
            if not isinstance(nid, int):
                continue
            face = neighbor["connected_face"]
            A_f = face["area"] if face else 0.0
            d = max(neighbor["distance"], 1e-5)
            w = A_f / d

            A.setValue(i, nid, -w)
            diag += w

        A.setValue(i, i, diag)

    A.assemble()
    b.assemble()
    return A, b





from petsc4py import PETSc
import numpy as np

def build_laplacian_matrix_velocity_consistent(cells, outer_boundary_cells, U_infinity):
    N = len(cells)
    comm = PETSc.COMM_WORLD

    A = PETSc.Mat().createAIJ([N, N], nnz=10, comm=comm)
    A.setUp()

    b = PETSc.Vec().create(comm=comm)
    b.setSizes(N)
    b.setFromOptions()

    min_distance = 1e-5

    outer_boundary_cells = set(outer_boundary_cells or [])

    for i, cell in enumerate(cells):
        center = cell.get("center", [0.0, 0.0, 0.0])
        x = center[0]
        phi_i = float(cell.get("phi", 0.0))

        # --- Apply Dirichlet condition to all cells with x in [45, 50] ---
        if 40.0 <= x <= 50.0:
            A.setValue(i, i, 1.0, addv=True)
            b.setValue(i, phi_i, addv=True)
            continue

        # --- Interior/surface row ---
        diag = 0.0
        rhs_i = 0.0

        for nb in (cell.get("neighbors") or []):
            nid = nb.get("neighbor_id")
            face = nb.get("connected_face") or {}
            A_f = float(face.get("area", 1.0))
            d = float(nb.get("distance", 0.0))
            d = max(d, min_distance)

            w = A_f / d
            diag += w

            if not isinstance(nid, int) or nid < 0 or nid >= N:
                # --- Ghost cell handling ---
                phi_ghost = phi_i
                rhs_i += w * phi_ghost
                continue

            neighbor_x = cells[nid].get("center", [0.0, 0.0, 0.0])[0]
            if 45.0 <= neighbor_x <= 50.0:
                phi_D = float(cells[nid].get("phi", 0.0))
                rhs_i += w * phi_D
            else:
                A.setValue(i, nid, -w, addv=True)

        if diag <= 0.0:
            A.setValue(i, i, 1.0, addv=True)
            b.setValue(i, float(cell.get("phi", 0.0)), addv=True)
        else:
            A.setValue(i, i, diag, addv=True)
            b.setValue(i, rhs_i, addv=True)

    A.assemble()
    b.assemble()
    return A, b
