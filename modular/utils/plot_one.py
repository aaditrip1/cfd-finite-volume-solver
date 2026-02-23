import numpy as np
import matplotlib.pyplot as plt

def plot_one(node_coords, element_node_indices, box_min, box_max):
    """
    Preview XZ slice of the tetrahedral mesh using 2D projection.

    Parameters:
    - node_coords: ndarray of shape (N, 3) containing mesh node coordinates
    - element_node_indices: ndarray of shape (M, 4) with tetrahedral element node indices (0-based)
    - box_min: ndarray or list with 3 elements [x_min, y_min, z_min]
    - box_max: ndarray or list with 3 elements [x_max, y_max, z_max]
    """
    print("📊 Plotting XZ mesh slice for inspection...")

    edges_2d_preview = []
    for tet in element_node_indices:
        p = node_coords[tet]
        if not (np.all(p[:, 1] > 0) or np.all(p[:, 1] < 0)):
            edges_2d_preview.extend([
                [[p[0][0], p[0][2]], [p[1][0], p[1][2]]],
                [[p[0][0], p[0][2]], [p[2][0], p[2][2]]],
                [[p[0][0], p[0][2]], [p[3][0], p[3][2]]],
                [[p[1][0], p[1][2]], [p[2][0], p[2][2]]],
                [[p[1][0], p[1][2]], [p[3][0], p[3][2]]],
                [[p[2][0], p[2][2]], [p[3][0], p[3][2]]]
            ])

    fig, ax = plt.subplots(figsize=(10, 4), dpi=200)
    for segment in np.array(edges_2d_preview):
        ax.plot(*zip(*segment), color='black', linewidth=0.3, alpha=0.5)

    ax.set_aspect('equal')
    ax.set_xlim(box_max[0], box_min[0])
    ax.set_ylim(box_min[2], box_max[2])
    ax.set_xlabel("X (mm)", fontsize=6)
    ax.set_ylabel("Z (mm)", fontsize=6)
    ax.set_title("Initial Mesh Geometry (XZ Slice)", fontsize=8)
    plt.tick_params(labelsize=6)
    plt.tight_layout()
    plt.show()