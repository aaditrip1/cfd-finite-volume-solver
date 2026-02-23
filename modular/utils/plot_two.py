import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib import colormaps

def plot_velocity_field_2D(cells, face_lookup, edges_2d, box_min, box_max, save_path=None):
    """
    Plot velocity vectors (XZ projection) colored by magnitude with surface vectors highlighted.
    """
    fig, ax = plt.subplots(figsize=(10, 4), dpi=200)

    # --- Velocity vectors and magnitudes ---
    U_vectors = np.array([cell["U"] for cell in cells])
    U_magnitudes = np.linalg.norm(U_vectors, axis=1)

    centroids = np.array([cell["centroid"] for cell in cells])
    x_real = centroids[:, 0]
    z_real = centroids[:, 2]

    # --- Quiver for full velocity field ---
    norm = Normalize(vmin=0.0, vmax=600.0)
    cmap = colormaps["turbo"]
    U_xz = U_vectors[:, [0, 2]]
    U_x, U_z = U_xz[:, 0], U_xz[:, 1]

    ax.quiver(
        x_real, z_real, U_x, U_z, U_magnitudes,
        cmap=cmap, norm=norm,
        angles='xy', scale_units='xy',
        scale=1000.0, width=0.002, zorder=2
    )

    # --- Surface highlight quiver ---
    surface_centroids = {
        cid for face in face_lookup.values()
        if face.get("is_surface") for cid in face["cells"]
    }

    if surface_centroids:
        cell_dict = {i: c for i, c in enumerate(cells)}  # Use list index as ID
        idx = sorted(surface_centroids)
        highlight_xyz = np.array([cell_dict[i]["centroid"] for i in idx if i in cell_dict])
        highlight_U = np.array([cell_dict[i]["U"] for i in idx if i in cell_dict])
        highlight_mags = np.linalg.norm(highlight_U, axis=1)

        ax.quiver(
            highlight_xyz[:, 0], highlight_xyz[:, 2],
            highlight_U[:, 0], highlight_U[:, 2],
            highlight_mags, cmap=cmap, norm=norm,
            angles='xy', scale_units='xy',
            scale=1000.0, width=0.0035, edgecolor='black',
            linewidth=0.2, zorder=10
        )

    # --- Mesh overlay ---
    for segment in np.array(edges_2d):
        ax.plot(*zip(*segment), color='black', linewidth=0.3, alpha=0.5, zorder=1)

    # --- Colorbar and formatting ---
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label("‖ū‖ Velocity Magnitude", fontsize=6)

    ax.set_aspect('equal')
    ax.set_xlim(box_max[0], box_min[0])
    ax.set_ylim(box_min[2], box_max[2])
    ax.set_title("Velocity Field (‖ū = ∇φ‖) — Surface Vectors Highlighted", fontsize=8)
    ax.set_xlabel("X (mm)", fontsize=6)
    ax.set_ylabel("Z (mm)", fontsize=6)
    plt.tick_params(labelsize=6)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
    else:
        plt.show()


def plot_xz_field_2D(cells, face_lookup, edges_2d, box_min, box_max, save_path=None):
    """
    Plot velocity vectors (XZ projection) colored by magnitude with surface vectors highlighted.
    Filters for a narrow Y-slab (cross-section).
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib import colormaps

    fig, ax = plt.subplots(figsize=(10, 4), dpi=200)

    # --- Compute full vectors and centroids first ---
    centroids = np.array([cell["centroid"] for cell in cells])
    U_vectors = np.array([cell["U"] for cell in cells])
    U_magnitudes = np.linalg.norm(U_vectors, axis=1)

    # --- Filter for a Y-cross-section slab (e.g., y ≈ 0) ---
    y_slice = 0.0
    y_tol = 1.0  # mm
    mask = (centroids[:, 1] >= y_slice - y_tol) & (centroids[:, 1] <= y_slice + y_tol)

    centroids = centroids[mask]
    U_vectors = U_vectors[mask]
    U_magnitudes = U_magnitudes[mask]

    x_real = centroids[:, 0]
    z_real = centroids[:, 2]

    # --- Quiver for full velocity field ---
    norm = Normalize(vmin=0.0, vmax=600.0)
    cmap = colormaps["turbo"]
    U_xz = U_vectors[:, [0, 2]]
    U_x, U_z = U_xz[:, 0], U_xz[:, 1]

    ax.quiver(
        x_real, z_real, U_x, U_z, U_magnitudes,
        cmap=cmap, norm=norm,
        angles='xy', scale_units='xy',
        scale=1000.0, width=0.002, zorder=2
    )

    # --- Surface highlight quiver (no Y-filtering here) ---
    surface_centroids = {
        cid for face in face_lookup.values()
        if face.get("is_surface") for cid in face["cells"]
    }

    if surface_centroids:
        cell_dict = {i: c for i, c in enumerate(cells)}  # Original cells list
        idx = sorted(surface_centroids)
        highlight_xyz = np.array([cell_dict[i]["centroid"] for i in idx if i in cell_dict])
        highlight_U = np.array([cell_dict[i]["U"] for i in idx if i in cell_dict])
        highlight_mags = np.linalg.norm(highlight_U, axis=1)

        ax.quiver(
            highlight_xyz[:, 0], highlight_xyz[:, 2],
            highlight_U[:, 0], highlight_U[:, 2],
            highlight_mags, cmap=cmap, norm=norm,
            angles='xy', scale_units='xy',
            scale=1000.0, width=0.0035, edgecolor='black',
            linewidth=0.2, zorder=10
        )

    # --- Mesh overlay ---
    for segment in np.array(edges_2d):
        ax.plot(*zip(*segment), color='black', linewidth=0.3, alpha=0.5, zorder=1)

    # --- Colorbar and formatting ---
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label("‖ū‖ Velocity Magnitude", fontsize=6)

    ax.set_aspect('equal')
    ax.set_xlim(box_max[0], box_min[0])
    ax.set_ylim(box_min[2], box_max[2])
    ax.set_title("Velocity Field (‖ū = ∇φ‖) — Surface Vectors Highlighted", fontsize=8)
    ax.set_xlabel("X (mm)", fontsize=6)
    ax.set_ylabel("Z (mm)", fontsize=6)
    plt.tick_params(labelsize=6)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
    else:
        plt.show()