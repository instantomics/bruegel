# %%
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.interpolate import splprep, splev

def fit_curve_spline(points, scalars, s=1.0, k=3, num_points=300):
    """
    Fits a smooth 3D B-spline curve to a point cloud.
    
    Args:
        points (np.ndarray): Array of 3D points (N, 3).
        scalars (np.ndarray): Array of associated scalars (N,).
        s (float): The smoothing factor. s=0 is interpolation, s>0 is smoothing.
                   A larger s means more smoothing.
        k (int): The degree of the spline (e.g., 3 for cubic).
        num_points (int): The number of points to generate for the smooth curve.
        
    Returns:
        np.ndarray: An array of points (num_points, 3) representing the smooth curve.
    """
    sort_indices = np.argsort(scalars)
    u_sorted = scalars[sort_indices]
    points_sorted = points[sort_indices]
    coords = points_sorted.T
    
    tck, u = splprep([coords[0], coords[1], coords[2]], u=u_sorted, s=s, k=k)
    
    u_smooth = np.linspace(u.min(), u.max(), num_points)
    x_smooth, y_smooth, z_smooth = splev(u_smooth, tck)
    
    return np.vstack([x_smooth, y_smooth, z_smooth]).T

def find_optimal_view_angle(points_3d):
    """Finds the optimal viewing angle (elevation, azimuth) for a 3D curve using PCA."""
    centered_points = points_3d - np.mean(points_3d, axis=0)
    cov_matrix = np.cov(centered_points, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    
    normal_vector = eigenvectors[:, np.argmin(eigenvalues)]
    
    if normal_vector[2] < 0:
        normal_vector = -normal_vector
        
    x, y, z = normal_vector
    azimuth = np.degrees(np.arctan2(y, x))
    elevation = np.degrees(np.arcsin(z))
    
    return elevation, azimuth

def draw_axis_arrows(ax, length_ratio=0.1):
    """
    Draws a reference axis triad (gnomon) in the corner of a 3D plot.
    
    Args:
        ax (Axes3D): The 3D axes to draw on.
        length_ratio (float): The length of the arrows as a fraction of the plot's diagonal size.
    """
    xlim, ylim, zlim = ax.get_xlim(), ax.get_ylim(), ax.get_zlim()
    
    # Calculate a suitable length for the arrows
    x_range = xlim[1] - xlim[0]
    y_range = ylim[1] - ylim[0]
    z_range = zlim[1] - zlim[0]
    arrow_length = np.mean([x_range, y_range, z_range]) * length_ratio
    
    # Define the origin for the arrows (e.g., lower-left-front corner)
    origin = [xlim[0], ylim[0], zlim[0]]
    
    # Draw X (red), Y (green), and Z (blue) arrows
    ax.quiver(*origin, arrow_length, 0, 0, color='r', arrow_length_ratio=0.2)
    ax.quiver(*origin, 0, arrow_length, 0, color='g', arrow_length_ratio=0.2)
    ax.quiver(*origin, 0, 0, arrow_length, color='b', arrow_length_ratio=0.2)

# %%
# --- Main Execution ---
if __name__ == '__main__':
    # 1. Generate sample noisy 3D data
    num_data_points = 80
    true_s = np.linspace(0, 1, num_data_points)
    x_true = 2 * true_s
    y_true = np.cos(true_s * 6 * np.pi)
    z_true = np.sin(true_s * 6 * np.pi)
    
    true_curve = np.vstack([x_true, y_true, z_true]).T
    rotation_angle = np.deg2rad(30)
    rot_matrix = np.array([
        [np.cos(rotation_angle), -np.sin(rotation_angle), 0],
        [np.sin(rotation_angle), np.cos(rotation_angle), 0],
        [0, 0, 1]
    ])
    true_curve_rotated = true_curve @ rot_matrix.T
    
    noise_level = 0.25
    points_noisy = true_curve_rotated + np.random.normal(0, noise_level, (num_data_points, 3))
    scalars = np.copy(true_s)
    p = np.random.permutation(num_data_points)
    points_noisy = points_noisy[p]
    scalars = scalars[p]

    # --- PROCESSING ---
    # 2. Find smooth curves with DIFFERENT smoothing factors
    curve_interpolated = fit_curve_spline(points_noisy, scalars, s=0)         # s=0: Noisy interpolation
    curve_medium_smooth = fit_curve_spline(points_noisy, scalars, s=1.0)      # s=1.0: Good general smoothing
    curve_very_smooth = fit_curve_spline(points_noisy, scalars, s=20.0)       # s=20.0: High smoothing
    
    # 3. Find the optimal view angle for the REPRESENTATIVE (medium smooth) curve
    elev, azim = find_optimal_view_angle(curve_very_smooth)
    
    print(f"Optimal View Found:")
    print(f"  - Elevation: {elev:.2f} degrees")
    print(f"  - Azimuth:   {azim:.2f} degrees")

    # --- VISUALIZATION ---
    fig = plt.figure(figsize=(16, 8))
    plt.suptitle("Curve Smoothing Control and Optimal View with Axis Reference", fontsize=16)

    # Plot 1: Default View showing different smoothing levels
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.scatter(*points_noisy.T, c='gray', alpha=0.4, s=20, label='Noisy Data')
    ax1.plot(*curve_interpolated.T, 'orange', linestyle='--', linewidth=2, label='Interpolated (s=0)')
    ax1.plot(*curve_medium_smooth.T, 'r-', linewidth=3, label='Medium Smooth (s=1.0)')
    ax1.plot(*curve_very_smooth.T, 'purple', linestyle=':', linewidth=3, label='Very Smooth (s=20.0)')
    ax1.set_title("Default View - Effect of Smoothing Factor 's'")
    ax1.set_xlabel('X'); ax1.set_ylabel('Y'); ax1.set_zlabel('Z')
    ax1.set_aspect('equal', 'box')
    ax1.legend()
    draw_axis_arrows(ax1) # Add the gnomon

    # Plot 2: Optimal View
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.scatter(*points_noisy.T, c='gray', alpha=0.4, s=20, label='Noisy Data')
    # ax2.plot(*curve_interpolated.T, 'orange', linestyle='--', linewidth=2, label='Interpolated (s=0)')
    # ax2.plot(*curve_medium_smooth.T, 'r-', linewidth=3, label='Medium Smooth (s=1.0)')
    ax2.plot(*curve_very_smooth.T, 'purple', linestyle=':', linewidth=3, label='Very Smooth (s=20.0)')
    ax2.set_title(f"Optimal View (Elev={elev:.1f}°, Azim={azim:.1f}°)")
    ax2.set_xlabel('X'); ax2.set_ylabel('Y'); ax2.set_zlabel('Z')
    ax2.set_aspect('equal', 'box')
    ax2.legend()
    
    # Apply the calculated view and add the gnomon
    ax2.view_init(elev=elev, azim=azim)
    draw_axis_arrows(ax2)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()