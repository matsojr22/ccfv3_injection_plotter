"""
Visualize mouse brain with VISp hull and injection points in CCFv3 coordinate space.
"""
import sys
import numpy as np
import pandas as pd
import pyvista as pv
import nrrd
from pathlib import Path

# Define paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'data'

# CCFv3 file paths
ANNOTATION_FILE = DATA_DIR / 'annotation_25.nrrd'

# Visual area structure IDs and layer IDs
# Structure IDs (parent) may not exist in annotation - must aggregate children
VISP_STRUCTURE_ID = 385  # Primary visual area (parent)
VISPM_STRUCTURE_ID = 386  # Posteromedial visual area (parent)
VISAL_STRUCTURE_ID = 387  # Anterolateral visual area (parent)

# Layer structure IDs (from Allen Brain Explorer beta web viewer)
VISP_LAYER_IDS = [
    593,  # VISp1 - Primary visual area, layer 1
    821,  # VISp2/3 - Primary visual area, layer 2/3
    721,  # VISp4 - Primary visual area, layer 4
    778,  # VISp5 - Primary visual area, layer 5
    33,   # VISp6a - Primary visual area, layer 6a
    305,  # VISp6b - Primary visual area, layer 6b
]

# VISpm layer IDs (posteromedial visual area)
VISPM_LAYER_IDS = [
    805,  # VISpm1 - Posteromedial visual area, layer 1
    41,   # VISpm2/3 - Posteromedial visual area, layer 2/3
    501,  # VISpm4 - Posteromedial visual area, layer 4
    565,  # VISpm5 - Posteromedial visual area, layer 5
    257,  # VISpm6a - Posteromedial visual area, layer 6a
    469,  # VISpm6b - Posteromedial visual area, layer 6b
]

# VISal layer IDs (anterolateral visual area)
VISAL_LAYER_IDS = [
    1074,  # VISal1 - Anterolateral visual area, layer 1
    905,   # VISal2/3 - Anterolateral visual area, layer 2/3
    1114,  # VISal4 - Anterolateral visual area, layer 4
    233,   # VISal5 - Anterolateral visual area, layer 5
    601,   # VISal6a - Anterolateral visual area, layer 6a
    649,   # VISal6b - Anterolateral visual area, layer 6b
]

# Flags to control which hulls are displayed
SHOW_VISP_HULL = True
SHOW_VISPM_HULL = False
SHOW_VISAL_HULL = False

# CCFv3 voxel size in microns (25μm per voxel)
VOXEL_SIZE_UM = 25.0

# Output directory
OUTPUT_DIR = BASE_DIR / 'output'

# Image output settings
OUTPUT_DPI = 600  # DPI for saved images

# Color table for injection point groups
# Define colors for groups 1-10 (you can customize these)
# You can use named colors (e.g., 'red', 'blue', 'cyan') or RGB tuples (e.g., (1.0, 0.0, 0.0))
GROUP_COLORS = {
    1: 'yellow',
    2: 'red',
    3: 'blue',
    4: 'green',
    5: 'magenta',
    6: 'cyan',
    7: 'orange',
    8: 'purple',
    9: 'pink',
    10: 'lime',
}
DEFAULT_COLOR = 'white'  # Color for points without group or group > 10


def load_ccfv3_data():
    """Load CCFv3 annotation NRRD file and return data with header."""
    if not ANNOTATION_FILE.exists():
        raise FileNotFoundError(
            f"Annotation file not found: {ANNOTATION_FILE}\n"
            f"Please download it to the data/ directory."
        )
    
    print(f"Loading annotation file: {ANNOTATION_FILE}")
    annotation_data, annotation_header = nrrd.read(str(ANNOTATION_FILE))
    
    print(f"Annotation volume shape: {annotation_data.shape}")
    print(f"Annotation data type: {annotation_data.dtype}")
    
    # Extract spacing information from header
    if 'space directions' in annotation_header:
        space_directions = annotation_header['space directions']
        # Extract diagonal elements (spacing in each dimension)
        if isinstance(space_directions, np.ndarray):
            spacing = np.abs(np.diag(space_directions))
            print(f"Spacing from NRRD header: {spacing} μm/voxel")
            # Verify spacing is consistent (should be [25, 25, 25] for CCFv3)
            if not np.allclose(spacing, VOXEL_SIZE_UM):
                print(f"WARNING: NRRD spacing {spacing} does not match expected {VOXEL_SIZE_UM} μm/voxel")
        else:
            print(f"Spacing from NRRD header: {space_directions}")
    elif 'spacings' in annotation_header:
        spacing = annotation_header['spacings']
        print(f"Spacing from NRRD header: {spacing} μm/voxel")
    else:
        print(f"WARNING: No spacing information found in NRRD header")
        print(f"Using default spacing: {VOXEL_SIZE_UM} μm/voxel")
    
    if 'space' in annotation_header:
        print(f"Coordinate space: {annotation_header['space']}")
    
    return annotation_data, annotation_header


def get_visp_layer_ids():
    """Get VISp layer structure IDs.
    
    The annotation file uses structure graph IDs directly.
    Structure ID 385 (VISp parent) doesn't exist in the annotation file,
    so we aggregate all VISp layer IDs to represent the parent VISp area.
    
    Returns list of structure IDs for all VISp layers.
    """
    # Use the verified structure IDs from Allen Brain Explorer
    return VISP_LAYER_IDS


def extract_structure_hull(annotation_data, structure_name, parent_id, layer_ids):
    """Extract structure region and create 3D hull by aggregating layer IDs.
    
    Parameters:
    -----------
    annotation_data : array
        CCFv3 annotation volume
    structure_name : str
        Name of the structure (e.g., 'VISp', 'VISpm', 'VISal')
    parent_id : int
        Parent structure ID (may not exist in annotation)
    layer_ids : list
        List of layer structure IDs to aggregate
    
    Returns:
    --------
    PyVista mesh of the structure hull
    """
    print(f"Extracting {structure_name} region...")
    
    # Check if parent ID exists directly
    parent_voxels = np.sum(annotation_data == parent_id)
    if parent_voxels > 0:
        print(f"  Found {structure_name} parent (ID {parent_id}) directly: {parent_voxels:,} voxels")
        structure_mask = (annotation_data == parent_id).astype(np.uint8)
    elif len(layer_ids) > 0:
        # Aggregate all layers
        structure_mask = np.zeros_like(annotation_data, dtype=np.uint8)
        for layer_id in layer_ids:
            layer_mask = (annotation_data == layer_id).astype(np.uint8)
            n_voxels = np.sum(layer_mask)
            if n_voxels > 0:
                structure_mask = np.logical_or(structure_mask, layer_mask).astype(np.uint8)
                print(f"  Layer ID {layer_id}: {n_voxels:,} voxels")
    else:
        raise ValueError(f"No layer IDs provided for {structure_name}")
    
    n_voxels = np.sum(structure_mask)
    print(f"  Total {structure_name} voxel count: {n_voxels:,}")
    
    if n_voxels == 0:
        raise ValueError(f"No voxels found for {structure_name}")
    
    # Create mesh using marching cubes
    # Use spacing=(25,25,25) to get vertices directly in MICRON coordinates
    # This matches injection points which are also in microns
    from skimage import measure
    
    verts, faces, normals, values = measure.marching_cubes(
        structure_mask, 
        level=0.5,
        spacing=(VOXEL_SIZE_UM, VOXEL_SIZE_UM, VOXEL_SIZE_UM)  # Direct micron coordinates
    )
    
    print(f"  {structure_name} mesh: {len(verts)} vertices, {len(faces)} faces")
    
    # Convert to PyVista format
    pv_faces = np.column_stack([np.full(len(faces), 3), faces]).ravel()
    structure_mesh = pv.PolyData(verts, pv_faces)
    
    # Smooth the mesh (vertices are already in microns)
    # Use Taubin smoothing (iterative) for better quality
    structure_mesh = structure_mesh.smooth(n_iter=100, relaxation_factor=0.1)
    
    print(f"  {structure_name} mesh smoothed (in micron coordinates)")
    
    return structure_mesh


def extract_visp_hull(annotation_data):
    """Extract VISp region and create 3D hull by aggregating VISp layer IDs."""
    visp_layer_ids = get_visp_layer_ids()
    return extract_structure_hull(annotation_data, 'VISp', VISP_STRUCTURE_ID, visp_layer_ids)


def create_brain_outline(annotation_data):
    """Create brain outline mesh from annotation volume."""
    print("Creating brain outline...")
    
    brain_mask = (annotation_data > 0).astype(np.uint8)
    
    # Create mesh using marching cubes
    # Use spacing=(25,25,25) to get vertices directly in MICRON coordinates
    from skimage import measure
    
    verts, faces, normals, values = measure.marching_cubes(
        brain_mask,
        level=0.5,
        spacing=(VOXEL_SIZE_UM, VOXEL_SIZE_UM, VOXEL_SIZE_UM)  # Direct micron coordinates
    )
    
    pv_faces = np.column_stack([np.full(len(faces), 3), faces]).ravel()
    brain_mesh = pv.PolyData(verts, pv_faces)
    
    # Smooth the brain outline mesh (vertices are already in microns)
    brain_mesh = brain_mesh.smooth(n_iter=100, relaxation_factor=0.1)
    
    print(f"Brain outline: {len(verts)} vertices, {len(faces)} faces (smoothed, in micron coordinates)")
    
    return brain_mesh


def load_injection_dataframe(csv_path):
    """Load injection points from CSV file and convert microns to voxels.
    
    CSV must contain columns: x, y, z (coordinates in microns from online viewer).
    Optional columns:
      - coronal_width: injection site diameter in coronal plane (microns)
      - sagittal_width: injection site diameter in sagittal plane (microns)
    Coordinates are converted to voxels using direct 1:1 mapping.
    Returns None if CSV file doesn't exist.
    """
    if not csv_path or not Path(csv_path).exists():
        print(f"Warning: Injection points CSV not found: {csv_path}")
        print("Continuing without injection points...")
        return None
    
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} injection points from {csv_path}")
    
    # Convert microns to voxels (25μm per voxel)
    # COORDINATE SYSTEM VERIFICATION:
    # - Online viewer uses PIR system: X=AP, Y=DV, Z=ML (in microns)
    # - NRRD header says "left-posterior-superior" but documentation suggests headers may be incorrect
    # - Current implementation: DIRECT 1:1 mapping (assumes NRRD data is actually in PIR)
    # - This means: Online X(AP) → NRRD X, Online Y(DV) → NRRD Y, Online Z(ML) → NRRD Z
    # - Conversion: divide by 25 μm/voxel to get voxel indices
    # 
    # If coordinates appear misaligned, verify by:
    # 1. Check known landmark in online viewer and verify structure ID at converted location
    # 2. If mismatch, try alternative transformation (see verify_coordinate_systems.py)
    if 'x' in df.columns and 'y' in df.columns and 'z' in df.columns:
        df['x_vox'] = df['x'] / VOXEL_SIZE_UM
        df['y_vox'] = df['y'] / VOXEL_SIZE_UM
        df['z_vox'] = df['z'] / VOXEL_SIZE_UM
        
        # Print coordinate conversion info for first point
        if len(df) > 0:
            print(f"\nCoordinate conversion example (first point):")
            print(f"  Input (microns, online viewer): x={df['x'].iloc[0]:.1f}, y={df['y'].iloc[0]:.1f}, z={df['z'].iloc[0]:.1f}")
            print(f"  Output (voxels, NRRD indices): x={df['x_vox'].iloc[0]:.2f}, y={df['y_vox'].iloc[0]:.2f}, z={df['z_vox'].iloc[0]:.2f}")
            print(f"  Voxel size: {VOXEL_SIZE_UM} μm/voxel")
            print(f"  Coordinate system: Direct mapping (Online PIR → NRRD)")
    else:
        raise ValueError("CSV must contain 'x', 'y', 'z' columns")
    
    return df


def create_ball_mesh(center, radius=1):
    """Create a sphere mesh at given center coordinates.
    
    Parameters:
    -----------
    center : list or array
        Center coordinates in microns
    radius : float
        Radius in microns
    """
    return pv.Sphere(radius=radius, center=center)


def create_injection_site_mesh(center, coronal_width, sagittal_width=None):
    """Create a transparent ellipsoid mesh for injection site width visualization.
    
    Parameters:
    -----------
    center : list or array
        Center coordinates in microns
    coronal_width : float
        Diameter of injection site in coronal plane (microns) - defines Z-axis (ML)
    sagittal_width : float, optional
        Diameter of injection site in sagittal plane (microns) - defines X-axis (AP)
        If None, uses coronal_width (creates sphere)
    
    Returns:
    --------
    PyVista sphere or ellipsoid mesh
    """
    coronal_radius = coronal_width / 2.0  # Convert diameter to radius
    
    if sagittal_width is not None:
        # Create ellipsoid with different radii for different axes
        sagittal_radius = sagittal_width / 2.0
        # X-axis (AP): sagittal_width
        # Z-axis (ML): coronal_width
        # Y-axis (DV): use average of both for reasonable shape
        y_radius = (coronal_radius + sagittal_radius) / 2.0
        
        # Create sphere at origin, scale to ellipsoid, then translate to center
        # This ensures the center position is preserved
        base_radius = min(coronal_radius, sagittal_radius)
        sphere = pv.Sphere(radius=base_radius, center=[0, 0, 0])
        scale_x = sagittal_radius / base_radius  # X-axis (AP) = sagittal width
        scale_y = y_radius / base_radius          # Y-axis (DV) = average
        scale_z = coronal_radius / base_radius   # Z-axis (ML) = coronal width
        sphere.scale([scale_x, scale_y, scale_z], inplace=True)
        # Translate to the desired center position
        sphere.translate(center, inplace=True)
        return sphere
    else:
        # Create sphere if sagittal width not specified
        return pv.Sphere(radius=coronal_radius, center=center)


def extract_vispm_hull(annotation_data):
    """Extract VISpm region and create 3D hull by aggregating VISpm layer IDs."""
    return extract_structure_hull(annotation_data, 'VISpm', VISPM_STRUCTURE_ID, VISPM_LAYER_IDS)


def extract_visal_hull(annotation_data):
    """Extract VISal region and create 3D hull by aggregating VISal layer IDs."""
    return extract_structure_hull(annotation_data, 'VISal', VISAL_STRUCTURE_ID, VISAL_LAYER_IDS)


def visualize_brain_with_injections(df, annotation_data, visp_mesh=None, vispm_mesh=None, 
                                     visal_mesh=None, output_path=None, 
                                     elevation=90, azimuth=90, preview_mode=False):
    """Create 3D visualization of brain, visual area hulls, and injection points.
    
    Parameters:
    -----------
    df : DataFrame or None
        Injection points dataframe with x_vox, y_vox, z_vox columns, or None if no points
    annotation_data : array
        CCFv3 annotation volume
    visp_mesh : PyVista mesh, optional
        VISp hull mesh
    vispm_mesh : PyVista mesh, optional
        VISpm hull mesh
    visal_mesh : PyVista mesh, optional
        VISal hull mesh
    output_path : str or Path, optional
        Path to save the visualization image
    elevation : float, default=90
        Camera elevation angle in degrees (90 = horizontal/dorsal view)
    azimuth : float, default=90
        Camera azimuth angle in degrees (rotation around viewing axis)
    preview_mode : bool, default=False
        If True, opens interactive preview window
    """
    print("Creating visualization...")
    
    interactive = preview_mode or (output_path is None)
    plotter = pv.Plotter(off_screen=not interactive)
    plotter.set_background('white')
    
    # Add brain outline
    brain_mesh = create_brain_outline(annotation_data)
    plotter.add_mesh(
        brain_mesh,
        color='lightgray',
        opacity=0.2,
        show_edges=False,
        smooth_shading=True
    )
    
    # Add visual area hulls based on flags
    if visp_mesh is not None:
        plotter.add_mesh(
            visp_mesh,
            color='gray',
            opacity=0.2,
            show_edges=False,
            edge_color='gray',
            line_width=2,
            smooth_shading=True
        )
    
    if vispm_mesh is not None:
        plotter.add_mesh(
            vispm_mesh,
            color='cyan',
            opacity=0.2,
            show_edges=False,
            edge_color='cyan',
            line_width=2,
            smooth_shading=True
        )
    
    if visal_mesh is not None:
        plotter.add_mesh(
            visal_mesh,
            color='magenta',
            opacity=0.2,
            show_edges=True,
            edge_color='magenta',
            line_width=2,
            smooth_shading=True
        )
    
    # Add injection points
    if df is not None and len(df) > 0:
        # Ball radius in microns (1 voxel * 25μm = 25μm)
        ball_radius_microns = 5 * VOXEL_SIZE_UM
        groups_used = set()
        
        for idx, row in df.iterrows():
            # Injection points are already in microns (from online viewer)
            # Convert from stored voxel coordinates back to microns
            center = [row['x_vox'] * VOXEL_SIZE_UM, row['y_vox'] * VOXEL_SIZE_UM, row['z_vox'] * VOXEL_SIZE_UM]
            
            # Get color based on group number
            if 'group' in row and pd.notna(row.get('group')):
                group_num = int(row['group'])
                color = GROUP_COLORS.get(group_num, DEFAULT_COLOR)
                groups_used.add(group_num)
            else:
                color = DEFAULT_COLOR
            
            # Plot injection site sphere (larger, transparent) if coronal_width is specified
            if 'coronal_width' in row and pd.notna(row.get('coronal_width')):
                coronal_width_microns = float(row['coronal_width'])
                # Get sagittal width if available
                sagittal_width_microns = None
                if 'sagittal_width' in row and pd.notna(row.get('sagittal_width')):
                    sagittal_width_microns = float(row['sagittal_width'])
                
                site_mesh = create_injection_site_mesh(center, coronal_width_microns, sagittal_width_microns)
                plotter.add_mesh(
                    site_mesh,
                    color=color,
                    opacity=0.1,  # Very faint/transparent
                    show_edges=False,
                    smooth_shading=True
                )
            
            # Plot injection point marker (small, solid)
            ball = create_ball_mesh(center, radius=ball_radius_microns)
            plotter.add_mesh(
                ball,
                color=color,
                opacity=1,
                show_edges=False,
                smooth_shading=True
            )
        
        # Print color mapping for used groups
        if groups_used:
            print(f"\nColor mapping for groups:")
            for group_num in sorted(groups_used):
                color = GROUP_COLORS.get(group_num, DEFAULT_COLOR)
                print(f"  Group {group_num}: {color}")
    else:
        print("No injection points to display")
    
    # Set camera view
    # IMPORTANT: Meshes are now in microns, so camera must also be in microns
    if elevation == 90:
        import math
        # Calculate center in microns (scale from voxels)
        center = (
            (annotation_data.shape[0] / 2) * VOXEL_SIZE_UM,
            (annotation_data.shape[1] / 2) * VOXEL_SIZE_UM,
            (annotation_data.shape[2] / 2) * VOXEL_SIZE_UM
        )
        # Camera distance in microns (scale from voxels)
        camera_distance = max(annotation_data.shape) * VOXEL_SIZE_UM * 1.5
        camera_pos = (center[0], center[1] - camera_distance, center[2])
        az_rad = math.radians(azimuth)
        up_vector = (math.sin(az_rad), 0, math.cos(az_rad))
        
        plotter.camera.position = camera_pos
        plotter.camera.focal_point = center
        plotter.camera.up = up_vector
    else:
        plotter.camera.elevation = elevation
        plotter.camera.azimuth = azimuth
    
    # Store axes config for re-adding after saving
    axes_config = {
        'line_width': 5,
        'labels_off': False,
        'xlabel': 'X (voxels)',
        'ylabel': 'Y (voxels)',
        'zlabel': 'Z (voxels)'
    }
    plotter.add_axes(**axes_config)
    
    plotter.add_text(
        'CCFv3 Mouse Brain with VISp Hull and Injection Points',
        font_size=14,
        position='upper_left',
        name='title_overlay'
    )
    
    # Add save callback for preview mode
    save_path = output_path if output_path else OUTPUT_DIR / 'brain_visualization.png'
    
    def save_current_view():
        """Save the current view to file without overlays."""
        nonlocal save_path
        current_save_path = save_path or OUTPUT_DIR / 'brain_visualization.png'
        Path(current_save_path).parent.mkdir(exist_ok=True)
        
        try:
            # Remove overlays before saving
            for overlay_name in ['instructions_overlay', 'title_overlay']:
                try:
                    plotter.remove_actor(overlay_name)
                except:
                    pass
            
            # Remove axes
            try:
                if plotter.renderer.axes_actor:
                    plotter.renderer.RemoveActor(plotter.renderer.axes_actor)
                    plotter.renderer.axes_actor = None
            except:
                pass
            
            print(f"\nSaving current view to: {current_save_path}")
            # Set window size for desired DPI (assuming ~10 inch width at desired DPI)
            # Calculate pixel dimensions for 600 DPI output
            width_inches = 10
            height_inches = 10
            window_width = int(width_inches * OUTPUT_DPI)
            window_height = int(height_inches * OUTPUT_DPI)
            
            plotter.screenshot(str(current_save_path), window_size=(window_width, window_height))
            print("✓ Visualization saved!")
            
            # Re-add overlays for preview (but NOT the "Saved!" message)
            if interactive:
                instructions = (
                    "Controls:\n"
                    "• Left-click + drag: Rotate\n"
                    "• Right-click + drag: Pan\n"
                    "• Scroll: Zoom\n"
                    "• Press 's': Save current view\n"
                    "• Press 'q' or close window: Exit"
                )
                plotter.add_text(
                    instructions,
                    font_size=10,
                    position='lower_left',
                    color='white',
                    font='courier',
                    name='instructions_overlay'
                )
                plotter.add_text(
                    'CCFv3 Mouse Brain with VISp Hull and Injection Points',
                    font_size=14,
                    position='upper_left',
                    name='title_overlay'
                )
                plotter.add_axes(**axes_config)
                plotter.render()
        except Exception as e:
            print(f"Error saving: {e}")
    
    # Add keyboard callback for saving
    if interactive:
        plotter.add_key_event('s', save_current_view)
        plotter.add_key_event('S', save_current_view)  # Also handle uppercase
        
        # Add instructions
        instructions = (
            "Controls:\n"
            "• Left-click + drag: Rotate\n"
            "• Right-click + drag: Pan\n"
            "• Scroll: Zoom\n"
            "• Press 's': Save current view\n"
            "• Press 'q' or close window: Exit"
        )
        plotter.add_text(
            instructions,
            font_size=10,
            position='lower_left',
            color='white',
            font='courier',
            name='instructions_overlay'
        )
    
    if preview_mode or not output_path:
        print("\n" + "=" * 60)
        print("Interactive Preview Mode")
        print("=" * 60)
        print("• Rotate: left-click + drag")
        print("• Pan: right-click + drag")
        print("• Zoom: scroll wheel")
        print("• Save: press 's'")
        print("• Exit: press 'q' or close window")
        print("=" * 60 + "\n")
        plotter.show()
    else:
        print(f"Saving visualization to: {save_path}")
        # Set window size for desired DPI (assuming ~10 inch width at desired DPI)
        width_inches = 10
        height_inches = 10
        window_width = int(width_inches * OUTPUT_DPI)
        window_height = int(height_inches * OUTPUT_DPI)
        plotter.screenshot(str(save_path), window_size=(window_width, window_height))
        print("Visualization saved!")
        plotter.close()


def main():
    """Main function to run the visualization."""
    print("=" * 60)
    print("CCFv3 Mouse Brain Injection Plotter")
    print("=" * 60)
    
    OUTPUT_DIR.mkdir(exist_ok=True)
    
    annotation_data, annotation_header = load_ccfv3_data()
    
    # Extract hulls based on flags
    visp_mesh = None
    vispm_mesh = None
    visal_mesh = None
    
    if SHOW_VISP_HULL:
        visp_mesh = extract_visp_hull(annotation_data)
    
    if SHOW_VISPM_HULL:
        vispm_mesh = extract_vispm_hull(annotation_data)
    
    if SHOW_VISAL_HULL:
        visal_mesh = extract_visal_hull(annotation_data)
    
    injection_csv = DATA_DIR / 'injection_points.csv'
    df = load_injection_dataframe(injection_csv)
    
    elevation = 90
    azimuth = 90
    preview_mode = True
    output_path = OUTPUT_DIR / 'brain_visualization.png'
    
    visualize_brain_with_injections(
        df, annotation_data,
        visp_mesh=visp_mesh,
        vispm_mesh=vispm_mesh,
        visal_mesh=visal_mesh,
        output_path=output_path,
        elevation=elevation,
        azimuth=azimuth,
        preview_mode=preview_mode
    )


if __name__ == '__main__':
    main()

