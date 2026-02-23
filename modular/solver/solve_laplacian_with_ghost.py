from petsc4py import PETSc

def solve_laplacian_with_ghost(A, b, all_cells, primary_cell_count):
    N = len(all_cells)
    
    ksp = PETSc.KSP().create()
    ksp.setOperators(A)
    ksp.setType('gmres')

    try:
        ksp.getPC().setType('hypre')
    except PETSc.Error:
        ksp.getPC().setType('jacobi')

    ksp.setTolerances(rtol=1e-10, atol=1e-12, max_it=2000)
    ksp.setFromOptions()

    # Allocate full-length phi including ghost cells
    phi = PETSc.Vec().createSeq(N)
    for i, cell in enumerate(all_cells):
        phi.setValue(i, cell.get("phi", 0.0))  # Default to 0.0 if not set
    phi.assemble()

    ksp.solve(b, phi)

    # 🧾 Convergence check
    try:
        converged = ksp.is_converged
    except AttributeError:
        converged = ksp.isConverged()

    if not converged:
        print(f"⚠️ Solver did not converge — Iterations: {ksp.getIterationNumber()} | Residual: {ksp.getResidualNorm():.2e}")
    else:
        print(f"✅ Converged in {ksp.getIterationNumber()} iterations | Residual: {ksp.getResidualNorm():.2e}")

    # Extract phi only for primary cells
    phi_array = phi.getArray()
    return phi_array[:primary_cell_count], ksp