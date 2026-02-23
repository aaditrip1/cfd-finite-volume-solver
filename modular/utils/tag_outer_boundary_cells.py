import numpy as np

def tag_outer_boundary_cells(cells):
    outer_boundary_cells = set()
    for i, cell in enumerate(cells):
        for face in [cell["Face1"], cell["Face2"], cell["Face3"], cell["Face4"]]:
            if face.get("is_outer_boundary"):
                outer_boundary_cells.add(i)
                break
    return outer_boundary_cells
