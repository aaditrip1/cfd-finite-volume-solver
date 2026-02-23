import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib import colormaps

def plot_velocity_field_YZ_slice(cells, slice_x=0.0, delta=0.5, vmax=600.0, save_path=None):
    """
    Plot YZ-plane velocity slice at given X (±delta), showing velocity vectors in Y-Z plane.
    """

    # --- Prepare data ---
    centroids = np.array([cell["centroid"] for cell in cells])
    U_vectors = np.array([cell["U"] for cell in cells])
    U_mag_full = np.linalg.norm(U_vectors, axis=1)

    # --- Slice filtering: keep only cells close to slice_x ---
    mask = np.abs(centroids[:, 0] - slice_x) < delta
    centroids_yz = centroids[mask]
    U_yz = U_vectors[mask][:, [1, 2]]
    U_mag = np.linalg.norm(U_yz, axis=1)

    # --- Setup figure ---
    fig, ax = plt.subplots(figsize=(5, 5), dpi=200)

    norm = Normalize(vmin=0.0, vmax=vmax)
    cmap = colormaps["turbo"]

    ax.quiver(
        centroids_yz[:, 1], centroids_yz[:, 2],  # Y, Z
        U_yz[:, 0], U_yz[:, 1],                  # Uy, Uz
        U_mag, cmap=cmap, norm=norm,
        angles='xy', scale_units='xy',
        scale=1000.0, width=0.002, zorder=2
    )

    # --- Colorbar ---
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label("‖ū‖ Velocity Magnitude", fontsize=6)

    ax.set_aspect('equal')
    ax.set_title(f"YZ Velocity Slice at X = {slice_x:.2f} mm", fontsize=8)
    ax.set_xlabel("Y (mm)", fontsize=6)
    ax.set_ylabel("Z (mm)", fontsize=6)
    plt.tick_params(labelsize=6)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
    else:
        plt.show()