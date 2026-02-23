def update_phi_field(cells, phi_vec):
    arr = phi_vec.getArray()
    for i in range(len(cells)):
        cells[i]["phi_initial"] = cells[i].get("phi", 0.0)  # preserve prior phi
        cells[i]["phi"] = arr[i]  # update to new phi from solver