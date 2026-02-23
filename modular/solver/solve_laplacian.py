from petsc4py import PETSc
import numpy as np

def solve_laplacian(A, b, cells):
    ksp = PETSc.KSP().create()
    ksp.setOperators(A)
    ksp.setType('gmres')  # keep GMRES; switch to 'cg' only if you're sure A is SPD

    # Preconditioner chain
    pc = ksp.getPC()
    try:
        pc.setType('hypre')
        try:
            pc.setHYPREType('boomeramg')
        except Exception:
            pass
    except PETSc.Error:
        try:
            pc.setType('gamg')
        except PETSc.Error:
            pc.setType('jacobi')

    ksp.setTolerances(rtol=1e-10, atol=1e-12, max_it=2000)

    # ---- Use initialized phi as initial guess ----
    x = A.createVecRight()  # correct layout/comm
    init_phi = np.array([float(c.get("phi", 0.0)) for c in cells], dtype=float)
    # sanitize NaNs/Infs just in case
    if not np.all(np.isfinite(init_phi)):
        init_phi = np.nan_to_num(init_phi, nan=0.0, posinf=0.0, neginf=0.0)
    x.setArray(init_phi)
    ksp.setInitialGuessNonzero(True)

    ksp.setFromOptions()  # allow -ksp_* overrides
    ksp.solve(b, x)

    # ---- Convergence report (robust) ----
    reason = ksp.getConvergedReason()
    its = ksp.getIterationNumber()
    res = ksp.getResidualNorm()
    if reason < 0:
        print(f"⚠️ KSP diverged (reason {reason}) | iters={its} | resid={res:.2e}")
    else:
        print(f"✅ KSP converged (reason {reason}) | iters={its} | resid={res:.2e}")

    return x, ksp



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