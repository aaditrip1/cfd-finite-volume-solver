from petsc4py import PETSc
import numpy as np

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