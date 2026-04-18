"""
Statistical analysis of injection point distributions.

Performs:
1. Between-group analysis: Tests for significant differences in centroid positions
2. Within-group analysis: Measures of spread and similarity within each group
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from scipy.spatial.distance import pdist, squareform
import warnings
import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.stats import chi2

# Configure matplotlib for SVG export with embedded fonts
matplotlib.rcParams['svg.fonttype'] = 'none'  # Embed fonts as paths for compatibility
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['Helvetica', 'Arial', 'DejaVu Sans', 'sans-serif']
matplotlib.rcParams['pdf.fonttype'] = 42  # TrueType fonts for PDF compatibility

# Define paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'data'
OUTPUT_DIR = BASE_DIR / 'output'

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')


def load_injection_data(csv_path):
    """Load injection points from CSV file.
    
    Parameters:
    -----------
    csv_path : str or Path
        Path to CSV file with columns: sample, group, x, y, z, coronal_width, sagittal_width
    
    Returns:
    --------
    pd.DataFrame with injection data
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Injection points CSV not found: {csv_path}")
    
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} injection points from {csv_path}")
    
    # Validate required columns
    required_cols = ['group', 'x', 'y', 'z']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"CSV missing required columns: {missing_cols}")
    
    # Ensure group is integer
    df['group'] = df['group'].astype(int)
    
    return df


def calculate_ellipsoid_volume(coronal_width, sagittal_width):
    """Calculate ellipsoid volume from coronal and sagittal widths.
    
    Parameters:
    -----------
    coronal_width : float or array
        Diameter in coronal plane (Z-axis, ML direction) in microns
    sagittal_width : float or array
        Diameter in sagittal plane (X-axis, AP direction) in microns
    
    Returns:
    --------
    float or array
        Volume in cubic microns (μm³)
    """
    # Convert diameters to radii
    r_x = sagittal_width / 2.0  # X-axis (AP)
    r_y = (coronal_width + sagittal_width) / 4.0  # Y-axis (DV) - average
    r_z = coronal_width / 2.0  # Z-axis (ML)
    
    # Ellipsoid volume: V = (4/3) * π * a * b * c
    volume = (4.0 / 3.0) * np.pi * r_x * r_y * r_z
    
    return volume


def between_group_analysis(df):
    """Perform statistical tests comparing group centroids.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with columns: group, x, y, z
    
    Returns:
    --------
    dict
        Dictionary containing test results
    """
    groups = sorted(df['group'].unique())
    n_groups = len(groups)
    
    if n_groups < 2:
        print("Warning: Need at least 2 groups for between-group analysis")
        return None
    
    results = {
        'groups': groups,
        'n_groups': n_groups,
        'group_centroids': {},
        'group_covariances': {},
        'group_sizes': {},
        'pairwise_tests': [],
        'manova_results': None
    }
    
    # Calculate group statistics
    for group in groups:
        group_data = df[df['group'] == group][['x', 'y', 'z']].values
        results['group_centroids'][group] = np.mean(group_data, axis=0)
        results['group_covariances'][group] = np.cov(group_data.T)
        results['group_sizes'][group] = len(group_data)
    
    # Pairwise comparisons using Hotelling's T² test
    print("\n" + "="*70)
    print("BETWEEN-GROUP ANALYSIS: Centroid Position Comparisons")
    print("="*70)
    
    for i, group1 in enumerate(groups):
        for group2 in groups[i+1:]:
            data1 = df[df['group'] == group1][['x', 'y', 'z']].values
            data2 = df[df['group'] == group2][['x', 'y', 'z']].values
            
            n1, n2 = len(data1), len(data2)
            centroid1 = results['group_centroids'][group1]
            centroid2 = results['group_centroids'][group2]
            
            # Calculate pooled covariance
            cov1 = results['group_covariances'][group1]
            cov2 = results['group_covariances'][group2]
            pooled_cov = ((n1 - 1) * cov1 + (n2 - 1) * cov2) / (n1 + n2 - 2)
            
            # Hotelling's T² test
            # T² = n1*n2/(n1+n2) * (μ1 - μ2)' * Σ_pooled^-1 * (μ1 - μ2)
            diff = centroid1 - centroid2
            try:
                inv_pooled_cov = np.linalg.inv(pooled_cov)
                t_squared = (n1 * n2 / (n1 + n2)) * diff.T @ inv_pooled_cov @ diff
                
                # Convert to F-statistic
                p = 3  # 3D space
                f_stat = ((n1 + n2 - p - 1) / (p * (n1 + n2 - 2))) * t_squared
                df1, df2 = p, n1 + n2 - p - 1
                p_value = 1 - stats.f.cdf(f_stat, df1, df2)
                
            except np.linalg.LinAlgError:
                # If covariance is singular, use univariate tests on each axis
                print(f"\nWarning: Singular covariance for groups {group1} vs {group2}")
                print("  Falling back to univariate t-tests on each axis")
                t_stats = []
                p_values = []
                for axis, axis_name in enumerate(['X (AP)', 'Y (DV)', 'Z (ML)']):
                    t_stat, p_val = stats.ttest_ind(data1[:, axis], data2[:, axis])
                    t_stats.append(t_stat)
                    p_values.append(p_val)
                
                # Bonferroni correction for multiple comparisons
                p_value = min(p_values) * 3  # 3 axes
                f_stat = None
                t_squared = None
            
            # Also calculate Euclidean distance between centroids
            centroid_distance = np.linalg.norm(diff)
            
            # Store results
            # Initialize variables in case of exception
            t_squared_val = t_squared if 't_squared' in locals() else None
            f_stat_val = f_stat if 'f_stat' in locals() else None
            
            test_result = {
                'group1': group1,
                'group2': group2,
                'n1': n1,
                'n2': n2,
                'centroid1': centroid1,
                'centroid2': centroid2,
                'centroid_distance_um': centroid_distance,
                't_squared': t_squared_val,
                'f_statistic': f_stat_val,
                'p_value': p_value,
                'significant': p_value < 0.05
            }
            results['pairwise_tests'].append(test_result)
            
            # Print results
            print(f"\nGroup {group1} vs Group {group2}:")
            print(f"  Sample sizes: n1={n1}, n2={n2}")
            print(f"  Centroid 1: ({centroid1[0]:.1f}, {centroid1[1]:.1f}, {centroid1[2]:.1f}) μm")
            print(f"  Centroid 2: ({centroid2[0]:.1f}, {centroid2[1]:.1f}, {centroid2[2]:.1f}) μm")
            print(f"  Centroid distance: {centroid_distance:.1f} μm")
            if t_squared is not None:
                print(f"  Hotelling's T²: {t_squared:.4f}")
                print(f"  F-statistic: {f_stat:.4f} (df={df1},{df2})")
            print(f"  p-value: {p_value:.6f}")
            print(f"  Significant: {'Yes' if p_value < 0.05 else 'No'} {'***' if p_value < 0.001 else '**' if p_value < 0.01 else '*' if p_value < 0.05 else ''}")
    
    return results


def within_group_analysis(df):
    """Analyze spread and similarity within each group.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with columns: group, x, y, z, coronal_width, sagittal_width
    
    Returns:
    --------
    dict
        Dictionary containing within-group statistics
    """
    groups = sorted(df['group'].unique())
    
    results = {
        'group_statistics': {}
    }
    
    print("\n" + "="*70)
    print("WITHIN-GROUP ANALYSIS: Spread and Similarity Metrics")
    print("="*70)
    
    for group in groups:
        group_data = df[df['group'] == group].copy()
        n = len(group_data)
        
        if n < 2:
            print(f"\nGroup {group}: n={n} (insufficient for within-group analysis)")
            continue
        
        # Position statistics
        positions = group_data[['x', 'y', 'z']].values
        centroid = np.mean(positions, axis=0)
        
        # Calculate distances from centroid
        distances_from_centroid = np.linalg.norm(positions - centroid, axis=1)
        
        # Calculate pairwise distances
        pairwise_distances = pdist(positions)
        
        # Standard deviations along each axis
        std_x = np.std(positions[:, 0])
        std_y = np.std(positions[:, 1])
        std_z = np.std(positions[:, 2])
        
        # Volume statistics (if available)
        volume_stats = {}
        if 'coronal_width' in group_data.columns and 'sagittal_width' in group_data.columns:
            # Filter out NaN values
            valid_volumes = group_data.dropna(subset=['coronal_width', 'sagittal_width'])
            if len(valid_volumes) > 0:
                volumes = calculate_ellipsoid_volume(
                    valid_volumes['coronal_width'].values,
                    valid_volumes['sagittal_width'].values
                )
                volume_stats = {
                    'mean_volume_um3': np.mean(volumes),
                    'std_volume_um3': np.std(volumes),
                    'cv_volume': np.std(volumes) / np.mean(volumes) if np.mean(volumes) > 0 else np.nan,
                    'min_volume_um3': np.min(volumes),
                    'max_volume_um3': np.max(volumes),
                    'n_with_volume': len(volumes)
                }
        
        # Store results
        group_stats = {
            'n': n,
            'centroid': centroid,
            'mean_distance_from_centroid_um': np.mean(distances_from_centroid),
            'std_distance_from_centroid_um': np.std(distances_from_centroid),
            'max_distance_from_centroid_um': np.max(distances_from_centroid),
            'mean_pairwise_distance_um': np.mean(pairwise_distances),
            'std_pairwise_distance_um': np.std(pairwise_distances),
            'std_x_um': std_x,
            'std_y_um': std_y,
            'std_z_um': std_z,
            'volume_stats': volume_stats
        }
        results['group_statistics'][group] = group_stats
        
        # Print results
        print(f"\nGroup {group} (n={n}):")
        print(f"  Centroid: ({centroid[0]:.1f}, {centroid[1]:.1f}, {centroid[2]:.1f}) μm")
        print(f"  Spread from centroid:")
        print(f"    Mean distance: {np.mean(distances_from_centroid):.1f} μm")
        print(f"    Std distance: {np.std(distances_from_centroid):.1f} μm")
        print(f"    Max distance: {np.max(distances_from_centroid):.1f} μm")
        print(f"  Pairwise distances:")
        print(f"    Mean: {np.mean(pairwise_distances):.1f} μm")
        print(f"    Std: {np.std(pairwise_distances):.1f} μm")
        print(f"  Standard deviations by axis:")
        print(f"    X (AP): {std_x:.1f} μm")
        print(f"    Y (DV): {std_y:.1f} μm")
        print(f"    Z (ML): {std_z:.1f} μm")
        
        if volume_stats:
            print(f"  Injection site volumes:")
            print(f"    Mean: {volume_stats['mean_volume_um3']:.2e} μm³ ({volume_stats['mean_volume_um3']/1e9:.2f} nL)")
            print(f"    Std: {volume_stats['std_volume_um3']:.2e} μm³ ({volume_stats['std_volume_um3']/1e9:.2f} nL)")
            print(f"    CV: {volume_stats['cv_volume']:.3f}")
            print(f"    Range: {volume_stats['min_volume_um3']/1e9:.2f} - {volume_stats['max_volume_um3']/1e9:.2f} nL")
    
    return results


def plot_comparisons(between_results, output_path=None):
    """Create bar plots for between-group comparisons with p-values.
    
    Parameters:
    -----------
    between_results : dict or None
        Results from between_group_analysis
    output_path : str or Path, optional
        Path to save plot (default: output/comparison_plots.png)
    
    Returns:
    --------
    matplotlib.figure.Figure
        The figure object
    """
    if between_results is None or len(between_results['pairwise_tests']) == 0:
        print("Warning: No comparison data available for plotting")
        return None
    
    # Prepare data for plotting
    comparisons = []
    distances = []
    p_values = []
    significant = []
    
    for test in between_results['pairwise_tests']:
        comp_label = f"G{test['group1']} vs G{test['group2']}"
        comparisons.append(comp_label)
        distances.append(test['centroid_distance_um'])
        p_values.append(test['p_value'])
        significant.append(test['significant'])
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: Centroid distances
    colors = ['red' if sig else 'gray' for sig in significant]
    bars1 = ax1.bar(comparisons, distances, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('Centroid Distance (μm)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Group Comparison', fontsize=12, fontweight='bold')
    ax1.set_title('Centroid Distances Between Groups', fontsize=14, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.tick_params(axis='x', rotation=45)
    
    # Add p-values on top of bars
    for i, (bar, p_val, sig) in enumerate(zip(bars1, p_values, significant)):
        height = bar.get_height()
        # Format p-value
        if p_val < 0.001:
            p_text = 'p < 0.001***'
        elif p_val < 0.01:
            p_text = f'p = {p_val:.3f}**'
        elif p_val < 0.05:
            p_text = f'p = {p_val:.3f}*'
        else:
            p_text = f'p = {p_val:.3f}'
        
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                p_text,
                ha='center', va='bottom', fontsize=10, fontweight='bold' if sig else 'normal')
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='red', alpha=0.7, label='Significant (p < 0.05)'),
        Patch(facecolor='gray', alpha=0.7, label='Not significant')
    ]
    ax1.legend(handles=legend_elements, loc='upper left', fontsize=10)
    
    # Plot 2: P-values (log scale for better visualization)
    bars2 = ax2.bar(comparisons, p_values, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    ax2.axhline(y=0.05, color='red', linestyle='--', linewidth=2, label='α = 0.05')
    ax2.set_ylabel('P-value', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Group Comparison', fontsize=12, fontweight='bold')
    ax2.set_title('Statistical Significance (P-values)', fontsize=14, fontweight='bold')
    ax2.set_ylim([0, max(p_values) * 1.2])
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    ax2.tick_params(axis='x', rotation=45)
    ax2.legend(loc='upper right', fontsize=10)
    
    # Add p-value labels on bars
    for i, (bar, p_val) in enumerate(zip(bars2, p_values)):
        height = bar.get_height()
        if p_val < 0.001:
            p_text = '< 0.001***'
        elif p_val < 0.01:
            p_text = f'{p_val:.3f}**'
        elif p_val < 0.05:
            p_text = f'{p_val:.3f}*'
        else:
            p_text = f'{p_val:.3f}'
        
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                p_text,
                ha='center', va='bottom', fontsize=10, fontweight='bold' if p_val < 0.05 else 'normal')
    
    plt.tight_layout()
    
    # Save figure (PNG and SVG)
    if output_path is None:
        png_path = OUTPUT_DIR / 'comparison_plots.png'
        svg_path = OUTPUT_DIR / 'comparison_plots.svg'
    else:
        output_path = Path(output_path)
        png_path = output_path.with_suffix('.png')
        svg_path = output_path.with_suffix('.svg')
    
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    fig.savefig(svg_path, format='svg', bbox_inches='tight')
    print(f"Comparison plots saved to: {png_path}")
    print(f"Comparison plots saved to: {svg_path}")
    
    return fig


def create_confidence_ellipsoid(center, cov, confidence=0.95, n_points=50):
    """Create points for a confidence ellipsoid.
    
    Parameters:
    -----------
    center : array-like, shape (3,)
        Center of the ellipsoid
    cov : array-like, shape (3, 3)
        Covariance matrix
    confidence : float, default 0.95
        Confidence level (0.95 for 95% confidence)
    n_points : int, default 50
        Number of points to generate on the ellipsoid surface
    
    Returns:
    --------
    x, y, z : arrays
        Coordinates of points on the ellipsoid surface
    """
    # Chi-squared value for confidence level
    p = 3  # 3D space
    chi2_val = chi2.ppf(confidence, p)
    
    # Eigenvalue decomposition
    eigenvals, eigenvecs = np.linalg.eigh(cov)
    
    # Scale by chi-squared value
    radii = np.sqrt(chi2_val * eigenvals)
    
    # Generate sphere points
    u = np.linspace(0, 2 * np.pi, n_points)
    v = np.linspace(0, np.pi, n_points)
    x_sphere = np.outer(np.cos(u), np.sin(v))
    y_sphere = np.outer(np.sin(u), np.sin(v))
    z_sphere = np.outer(np.ones(np.size(u)), np.cos(v))
    
    # Transform sphere to ellipsoid
    points = np.stack([x_sphere.flatten(), y_sphere.flatten(), z_sphere.flatten()])
    points = eigenvecs @ np.diag(radii) @ points
    points = points.T + center
    
    return points[:, 0].reshape(n_points, n_points), \
           points[:, 1].reshape(n_points, n_points), \
           points[:, 2].reshape(n_points, n_points)


def create_confidence_ellipse(center, cov, confidence=0.95, n_points=100):
    """Create points for a 2D confidence ellipse.
    
    Parameters:
    -----------
    center : array-like, shape (2,)
        Center of the ellipse
    cov : array-like, shape (2, 2)
        Covariance matrix (2D)
    confidence : float, default 0.95
        Confidence level
    n_points : int, default 100
        Number of points on ellipse
    
    Returns:
    --------
    x, y : arrays
        Coordinates of points on the ellipse
    """
    # Chi-squared value for 2D
    chi2_val = chi2.ppf(confidence, 2)
    
    # Eigenvalue decomposition
    eigenvals, eigenvecs = np.linalg.eigh(cov)
    
    # Scale by chi-squared value
    radii = np.sqrt(chi2_val * eigenvals)
    
    # Generate circle points
    angles = np.linspace(0, 2 * np.pi, n_points)
    circle = np.array([np.cos(angles), np.sin(angles)])
    
    # Transform circle to ellipse
    ellipse = eigenvecs @ np.diag(radii) @ circle
    ellipse = ellipse.T + center
    
    return ellipse[:, 0], ellipse[:, 1]


def plot_3d_distributions(df, between_results, output_path=None):
    """Create 3D scatter plot with confidence ellipsoids.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with columns: group, x, y, z
    between_results : dict or None
        Results from between_group_analysis
    output_path : str or Path, optional
        Path to save plot (default: output/3d_distributions.png)
    
    Returns:
    --------
    matplotlib.figure.Figure
        The figure object
    """
    if between_results is None:
        print("Warning: No between-group results available for 3D plot")
        return None
    
    # Color map for groups
    colors = plt.cm.tab10(np.linspace(0, 1, len(between_results['groups'])))
    group_colors = {group: colors[i] for i, group in enumerate(between_results['groups'])}
    
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot data points and ellipsoids for each group
    for group in between_results['groups']:
        group_data = df[df['group'] == group][['x', 'y', 'z']].values
        centroid = between_results['group_centroids'][group]
        cov = between_results['group_covariances'][group]
        color = group_colors[group]
        
        # Plot data points
        ax.scatter(group_data[:, 0], group_data[:, 1], group_data[:, 2],
                  c=[color], s=50, alpha=0.6, label=f'Group {group} (n={len(group_data)})',
                  edgecolors='black', linewidths=0.5)
        
        # Plot centroid
        ax.scatter([centroid[0]], [centroid[1]], [centroid[2]],
                  c=[color], s=200, marker='*', edgecolors='black', linewidths=1.5,
                  label=f'Group {group} centroid')
        
        # Plot confidence ellipsoid
        try:
            x_ell, y_ell, z_ell = create_confidence_ellipsoid(centroid, cov, confidence=0.95)
            ax.plot_surface(x_ell, y_ell, z_ell, alpha=0.2, color=color, edgecolor='none')
        except (np.linalg.LinAlgError, ValueError):
            print(f"Warning: Could not create ellipsoid for Group {group} (singular covariance)")
    
    ax.set_xlabel('X (AP, μm)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Y (DV, μm)', fontsize=12, fontweight='bold')
    ax.set_zlabel('Z (ML, μm)', fontsize=12, fontweight='bold')
    ax.set_title('3D Distribution with 95% Confidence Ellipsoids', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=9, bbox_to_anchor=(0, 1))
    
    # Save figure (PNG and SVG)
    if output_path is None:
        png_path = OUTPUT_DIR / '3d_distributions.png'
        svg_path = OUTPUT_DIR / '3d_distributions.svg'
    else:
        output_path = Path(output_path)
        png_path = output_path.with_suffix('.png')
        svg_path = output_path.with_suffix('.svg')
    
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    fig.savefig(svg_path, format='svg', bbox_inches='tight')
    print(f"3D distribution plot saved to: {png_path}")
    print(f"3D distribution plot saved to: {svg_path}")
    
    return fig


def plot_2d_projections(df, between_results, output_path=None):
    """Create 2D projection plots (XY, XZ, YZ planes) with confidence ellipses.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with columns: group, x, y, z
    between_results : dict or None
        Results from between_group_analysis
    output_path : str or Path, optional
        Path to save plot (default: output/2d_projections.png)
    
    Returns:
    --------
    matplotlib.figure.Figure
        The figure object
    """
    if between_results is None:
        print("Warning: No between-group results available for 2D plots")
        return None
    
    # Color map for groups
    colors = plt.cm.tab10(np.linspace(0, 1, len(between_results['groups'])))
    group_colors = {group: colors[i] for i, group in enumerate(between_results['groups'])}
    
    # Define projection planes
    projections = [
        {'name': 'XY (AP-DV)', 'indices': [0, 1], 'labels': ['X (AP, μm)', 'Y (DV, μm)']},
        {'name': 'XZ (AP-ML)', 'indices': [0, 2], 'labels': ['X (AP, μm)', 'Z (ML, μm)']},
        {'name': 'YZ (DV-ML)', 'indices': [1, 2], 'labels': ['Y (DV, μm)', 'Z (ML, μm)']}
    ]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for ax_idx, proj in enumerate(projections):
        ax = axes[ax_idx]
        idx1, idx2 = proj['indices']
        
        # Plot data points and ellipses for each group
        for group in between_results['groups']:
            group_data = df[df['group'] == group][['x', 'y', 'z']].values
            centroid = between_results['group_centroids'][group]
            cov = between_results['group_covariances'][group]
            color = group_colors[group]
            
            # Extract 2D data
            data_2d = group_data[:, [idx1, idx2]]
            centroid_2d = centroid[[idx1, idx2]]
            cov_2d = cov[np.ix_([idx1, idx2], [idx1, idx2])]
            
            # Plot data points
            ax.scatter(data_2d[:, 0], data_2d[:, 1],
                      c=[color], s=50, alpha=0.6, label=f'Group {group}',
                      edgecolors='black', linewidths=0.5)
            
            # Plot centroid
            ax.scatter([centroid_2d[0]], [centroid_2d[1]],
                      c=[color], s=200, marker='*', edgecolors='black', linewidths=1.5)
            
            # Plot confidence ellipse
            try:
                x_ell, y_ell = create_confidence_ellipse(centroid_2d, cov_2d, confidence=0.95)
                ax.plot(x_ell, y_ell, color=color, linewidth=2, linestyle='--', alpha=0.7)
                ax.fill(x_ell, y_ell, color=color, alpha=0.15)
            except (np.linalg.LinAlgError, ValueError):
                print(f"Warning: Could not create ellipse for Group {group} in {proj['name']} projection")
        
        ax.set_xlabel(proj['labels'][0], fontsize=11, fontweight='bold')
        ax.set_ylabel(proj['labels'][1], fontsize=11, fontweight='bold')
        ax.set_title(proj['name'], fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(loc='upper right', fontsize=9)
        ax.set_aspect('equal', adjustable='box')
    
    plt.suptitle('2D Projections with 95% Confidence Ellipses', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    # Save figure (PNG and SVG)
    if output_path is None:
        png_path = OUTPUT_DIR / '2d_projections.png'
        svg_path = OUTPUT_DIR / '2d_projections.svg'
    else:
        output_path = Path(output_path)
        png_path = output_path.with_suffix('.png')
        svg_path = output_path.with_suffix('.svg')
    
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    fig.savefig(svg_path, format='svg', bbox_inches='tight')
    print(f"2D projection plots saved to: {png_path}")
    print(f"2D projection plots saved to: {svg_path}")
    
    return fig


def save_summary_csv(df, between_results, within_results, output_path=None):
    """Save comprehensive summary statistics to CSV file.
    
    Creates multiple CSV files:
    1. Individual injection points with calculated values
    2. Group summary statistics
    3. Pairwise comparison results
    4. Single comprehensive CSV with all data combined
    
    Parameters:
    -----------
    df : pd.DataFrame
        Original injection point data
    between_results : dict or None
        Results from between_group_analysis
    within_results : dict
        Results from within_group_analysis
    output_path : str or Path, optional
        Base path for CSV files (default: output/summary_statistics)
    """
    if output_path is None:
        base_path = OUTPUT_DIR / 'summary_statistics'
    else:
        base_path = Path(output_path)
    
    base_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 1. Individual injection points with calculated values
    df_individual = df.copy()
    
    # Add calculated volumes if available
    if 'coronal_width' in df.columns and 'sagittal_width' in df.columns:
        valid_mask = df['coronal_width'].notna() & df['sagittal_width'].notna()
        volumes = np.full(len(df), np.nan)
        volumes[valid_mask] = calculate_ellipsoid_volume(
            df.loc[valid_mask, 'coronal_width'].values,
            df.loc[valid_mask, 'sagittal_width'].values
        )
        df_individual['volume_um3'] = volumes
        df_individual['volume_nL'] = volumes / 1e9
    
    # Add distance from group centroid for each point
    if between_results and within_results:
        df_individual['distance_from_centroid_um'] = np.nan
        df_individual['distance_from_centroid_std'] = np.nan
        
        for group in between_results['groups']:
            group_mask = df_individual['group'] == group
            if group_mask.sum() > 0 and group in within_results['group_statistics']:
                group_data = df_individual.loc[group_mask, ['x', 'y', 'z']].values
                centroid = within_results['group_statistics'][group]['centroid']
                distances = np.linalg.norm(group_data - centroid, axis=1)
                df_individual.loc[group_mask, 'distance_from_centroid_um'] = distances
                
                # Add standardized distance (z-score)
                mean_dist = within_results['group_statistics'][group]['mean_distance_from_centroid_um']
                std_dist = within_results['group_statistics'][group]['std_distance_from_centroid_um']
                if std_dist > 0:
                    df_individual.loc[group_mask, 'distance_from_centroid_std'] = (distances - mean_dist) / std_dist
    
    # Save individual points
    individual_path = base_path.with_suffix('.individual_points.csv')
    df_individual.to_csv(individual_path, index=False)
    print(f"Individual injection points saved to: {individual_path}")
    
    # 2. Group summary statistics
    if within_results:
        group_summary = []
        for group in sorted(within_results['group_statistics'].keys()):
            stats = within_results['group_statistics'][group]
            row = {
                'group': group,
                'n': stats['n'],
                'centroid_x_um': stats['centroid'][0],
                'centroid_y_um': stats['centroid'][1],
                'centroid_z_um': stats['centroid'][2],
                'mean_distance_from_centroid_um': stats['mean_distance_from_centroid_um'],
                'std_distance_from_centroid_um': stats['std_distance_from_centroid_um'],
                'max_distance_from_centroid_um': stats['max_distance_from_centroid_um'],
                'mean_pairwise_distance_um': stats['mean_pairwise_distance_um'],
                'std_pairwise_distance_um': stats['std_pairwise_distance_um'],
                'std_x_um': stats['std_x_um'],
                'std_y_um': stats['std_y_um'],
                'std_z_um': stats['std_z_um'],
            }
            
            # Add volume statistics if available
            if stats['volume_stats']:
                row.update({
                    'mean_volume_um3': stats['volume_stats']['mean_volume_um3'],
                    'std_volume_um3': stats['volume_stats']['std_volume_um3'],
                    'cv_volume': stats['volume_stats']['cv_volume'],
                    'min_volume_um3': stats['volume_stats']['min_volume_um3'],
                    'max_volume_um3': stats['volume_stats']['max_volume_um3'],
                    'n_with_volume': stats['volume_stats']['n_with_volume'],
                })
            else:
                row.update({
                    'mean_volume_um3': np.nan,
                    'std_volume_um3': np.nan,
                    'cv_volume': np.nan,
                    'min_volume_um3': np.nan,
                    'max_volume_um3': np.nan,
                    'n_with_volume': 0,
                })
            
            group_summary.append(row)
        
        df_group_summary = pd.DataFrame(group_summary)
        group_path = base_path.with_suffix('.group_summary.csv')
        df_group_summary.to_csv(group_path, index=False)
        print(f"Group summary statistics saved to: {group_path}")
    
    # 3. Pairwise comparison results
    if between_results and len(between_results['pairwise_tests']) > 0:
        comparison_results = []
        for test in between_results['pairwise_tests']:
            row = {
                'group1': test['group1'],
                'group2': test['group2'],
                'n1': test['n1'],
                'n2': test['n2'],
                'centroid1_x_um': test['centroid1'][0],
                'centroid1_y_um': test['centroid1'][1],
                'centroid1_z_um': test['centroid1'][2],
                'centroid2_x_um': test['centroid2'][0],
                'centroid2_y_um': test['centroid2'][1],
                'centroid2_z_um': test['centroid2'][2],
                'centroid_distance_um': test['centroid_distance_um'],
                't_squared': test['t_squared'] if test['t_squared'] is not None else np.nan,
                'f_statistic': test['f_statistic'] if test['f_statistic'] is not None else np.nan,
                'p_value': test['p_value'],
                'significant': test['significant'],
            }
            comparison_results.append(row)
        
        df_comparisons = pd.DataFrame(comparison_results)
        comparison_path = base_path.with_suffix('.pairwise_comparisons.csv')
        df_comparisons.to_csv(comparison_path, index=False)
        print(f"Pairwise comparison results saved to: {comparison_path}")
    
    # 4. Single comprehensive CSV with all data combined
    df_comprehensive = df_individual.copy()
    
    # Add group-level statistics as columns (repeated for each point in group)
    if within_results:
        for group in sorted(within_results['group_statistics'].keys()):
            group_mask = df_comprehensive['group'] == group
            if group_mask.sum() > 0:
                stats = within_results['group_statistics'][group]
                
                # Group centroid
                df_comprehensive.loc[group_mask, 'group_centroid_x_um'] = stats['centroid'][0]
                df_comprehensive.loc[group_mask, 'group_centroid_y_um'] = stats['centroid'][1]
                df_comprehensive.loc[group_mask, 'group_centroid_z_um'] = stats['centroid'][2]
                
                # Group spread statistics
                df_comprehensive.loc[group_mask, 'group_mean_distance_from_centroid_um'] = stats['mean_distance_from_centroid_um']
                df_comprehensive.loc[group_mask, 'group_std_distance_from_centroid_um'] = stats['std_distance_from_centroid_um']
                df_comprehensive.loc[group_mask, 'group_max_distance_from_centroid_um'] = stats['max_distance_from_centroid_um']
                df_comprehensive.loc[group_mask, 'group_mean_pairwise_distance_um'] = stats['mean_pairwise_distance_um']
                df_comprehensive.loc[group_mask, 'group_std_pairwise_distance_um'] = stats['std_pairwise_distance_um']
                
                # Group axis standard deviations
                df_comprehensive.loc[group_mask, 'group_std_x_um'] = stats['std_x_um']
                df_comprehensive.loc[group_mask, 'group_std_y_um'] = stats['std_y_um']
                df_comprehensive.loc[group_mask, 'group_std_z_um'] = stats['std_z_um']
                
                # Group volume statistics
                if stats['volume_stats']:
                    df_comprehensive.loc[group_mask, 'group_mean_volume_um3'] = stats['volume_stats']['mean_volume_um3']
                    df_comprehensive.loc[group_mask, 'group_std_volume_um3'] = stats['volume_stats']['std_volume_um3']
                    df_comprehensive.loc[group_mask, 'group_cv_volume'] = stats['volume_stats']['cv_volume']
                    df_comprehensive.loc[group_mask, 'group_min_volume_um3'] = stats['volume_stats']['min_volume_um3']
                    df_comprehensive.loc[group_mask, 'group_max_volume_um3'] = stats['volume_stats']['max_volume_um3']
                else:
                    df_comprehensive.loc[group_mask, 'group_mean_volume_um3'] = np.nan
                    df_comprehensive.loc[group_mask, 'group_std_volume_um3'] = np.nan
                    df_comprehensive.loc[group_mask, 'group_cv_volume'] = np.nan
                    df_comprehensive.loc[group_mask, 'group_min_volume_um3'] = np.nan
                    df_comprehensive.loc[group_mask, 'group_max_volume_um3'] = np.nan
    
    # Add pairwise comparison results
    # For each point, add columns showing comparisons of its group vs all other groups
    if between_results and len(between_results['pairwise_tests']) > 0:
        # Get all unique groups
        all_groups = sorted(between_results['groups'])
        
        # For each group, create comparison columns vs all other groups
        for group in all_groups:
            group_mask = df_comprehensive['group'] == group
            
            for other_group in all_groups:
                if other_group == group:
                    continue
                
                # Find the comparison (could be group vs other or other vs group)
                comparison = None
                for test in between_results['pairwise_tests']:
                    if (test['group1'] == group and test['group2'] == other_group) or \
                       (test['group1'] == other_group and test['group2'] == group):
                        comparison = test
                        break
                
                if comparison:
                    # Determine which is group1 and group2 in the comparison
                    if comparison['group1'] == group:
                        centroid_other = comparison['centroid2']
                    else:
                        centroid_other = comparison['centroid1']
                    
                    # Add comparison columns
                    col_prefix = f'vs_group{other_group}_'
                    df_comprehensive.loc[group_mask, f'{col_prefix}centroid_distance_um'] = comparison['centroid_distance_um']
                    df_comprehensive.loc[group_mask, f'{col_prefix}t_squared'] = comparison['t_squared'] if comparison['t_squared'] is not None else np.nan
                    df_comprehensive.loc[group_mask, f'{col_prefix}f_statistic'] = comparison['f_statistic'] if comparison['f_statistic'] is not None else np.nan
                    df_comprehensive.loc[group_mask, f'{col_prefix}p_value'] = comparison['p_value']
                    df_comprehensive.loc[group_mask, f'{col_prefix}significant'] = comparison['significant']
                    df_comprehensive.loc[group_mask, f'{col_prefix}other_centroid_x_um'] = centroid_other[0]
                    df_comprehensive.loc[group_mask, f'{col_prefix}other_centroid_y_um'] = centroid_other[1]
                    df_comprehensive.loc[group_mask, f'{col_prefix}other_centroid_z_um'] = centroid_other[2]
    
    # Save comprehensive CSV
    comprehensive_path = base_path.with_suffix('.comprehensive.csv')
    df_comprehensive.to_csv(comprehensive_path, index=False)
    print(f"Comprehensive summary CSV saved to: {comprehensive_path}")


def save_results(between_results, within_results, output_path):
    """Save analysis results to text file.
    
    Parameters:
    -----------
    between_results : dict or None
        Results from between_group_analysis
    within_results : dict
        Results from within_group_analysis
    output_path : str or Path
        Path to save results file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("INJECTION POINT STATISTICAL ANALYSIS RESULTS\n")
        f.write("="*70 + "\n\n")
        
        if between_results:
            f.write("BETWEEN-GROUP ANALYSIS\n")
            f.write("-"*70 + "\n")
            for test in between_results['pairwise_tests']:
                f.write(f"\nGroup {test['group1']} vs Group {test['group2']}:\n")
                f.write(f"  Centroid distance: {test['centroid_distance_um']:.1f} μm\n")
                if test['f_statistic'] is not None:
                    f.write(f"  F-statistic: {test['f_statistic']:.4f}\n")
                f.write(f"  p-value: {test['p_value']:.6f}\n")
                f.write(f"  Significant: {'Yes' if test['significant'] else 'No'}\n")
        
        f.write("\n\n")
        f.write("WITHIN-GROUP ANALYSIS\n")
        f.write("-"*70 + "\n")
        for group, stats in within_results['group_statistics'].items():
            f.write(f"\nGroup {group} (n={stats['n']}):\n")
            f.write(f"  Mean distance from centroid: {stats['mean_distance_from_centroid_um']:.1f} μm\n")
            f.write(f"  Mean pairwise distance: {stats['mean_pairwise_distance_um']:.1f} μm\n")
            if stats['volume_stats']:
                f.write(f"  Mean volume: {stats['volume_stats']['mean_volume_um3']/1e9:.2f} nL\n")
                f.write(f"  Volume CV: {stats['volume_stats']['cv_volume']:.3f}\n")
    
    print(f"\nResults saved to: {output_path}")


def main():
    """Main analysis function."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Statistical analysis of injection point distributions'
    )
    parser.add_argument(
        'csv_path',
        type=str,
        nargs='?',
        default=str(DATA_DIR / 'injection_points.csv'),
        help='Path to CSV file with injection points (default: data/injection_points.csv)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Path to save results file (default: output/analysis_results.txt)'
    )
    parser.add_argument(
        '--plot',
        action='store_true',
        help='Generate bar plots for between-group comparisons'
    )
    parser.add_argument(
        '--plot-output',
        type=str,
        default=None,
        help='Path to save plot file (default: output/comparison_plots.png)'
    )
    
    args = parser.parse_args()
    
    # Load data
    df = load_injection_data(args.csv_path)
    
    # Check for groups
    if 'group' not in df.columns:
        print("Error: CSV must contain 'group' column")
        sys.exit(1)
    
    groups = sorted([int(g) for g in df['group'].unique()])
    print(f"\nFound {len(groups)} groups: {groups}")
    print(f"Total injection points: {len(df)}")
    
    # Between-group analysis
    between_results = between_group_analysis(df)
    
    # Within-group analysis
    within_results = within_group_analysis(df)
    
    # Save results
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = OUTPUT_DIR / 'analysis_results.txt'
    
    save_results(between_results, within_results, output_path)
    
    # Save summary statistics CSV
    save_summary_csv(df, between_results, within_results)
    
    # Generate plots if requested
    if args.plot or args.plot_output:
        plot_output = args.plot_output if args.plot_output else None
        plot_comparisons(between_results, plot_output)
        
        # Generate 3D and 2D distribution plots
        plot_3d_distributions(df, between_results)
        plot_2d_projections(df, between_results)
    
    print("\n" + "="*70)
    print("Analysis complete!")
    print("="*70)


if __name__ == '__main__':
    main()

