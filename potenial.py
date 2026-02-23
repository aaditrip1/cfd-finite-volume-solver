if i in stagnation_indices:
    for neighbor in cell["neighbors"]:
        nid = neighbor["neighbor_id"]
        if not isinstance(nid, int):
            continue
        neighbor_contributions.append((nid, 1.0))
        diag += 1.0

    if diag > 0:
        for nid, w in neighbor_contributions:
            A.setValue(row, nid, -w / diag)
        A.setValue(row, row, 1.0)
        b.setValue(row, cell["phi"])
    continue