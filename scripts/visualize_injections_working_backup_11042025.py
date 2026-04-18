"""
Visualize mouse brain with VISp hull and injection points in CCFv3 coordinate space.
"""
import os
import sys
import numpy as np
import pandas as pd
import pyvista as pv
import nrrd
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

# Define paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'data'
RESOURCES_DIR = BASE_DIR / 'resources'

# CCFv3 file paths
ANNOTATION_FILE = DATA_DIR / 'annotation_25.nrrd'
TEMPLATE_FILE = DATA_DIR / 'template_25.nrrd'

# VISp structure ID in CCFv3 (Primary Visual Area)
# Note: The annotation file uses structure graph IDs directly
# Structure ID 385 (VISp parent) doesn't exist in annotation - must aggregate children
VISP_STRUCTURE_ID = 385  # Parent VISp structure ID (not in annotation file directly)

# VISp layer structure IDs (from Allen Brain Explorer beta web viewer)
VISP_LAYER_IDS = [
    593,  # VISp1 - Primary visual area, layer 1
    821,  # VISp2/3 - Primary visual area, layer 2/3
    721,  # VISp4 - Primary visual area, layer 4
    778,  # VISp5 - Primary visual area, layer 5
    33,   # VISp6a - Primary visual area, layer 6a
    305,  # VISp6b - Primary visual area, layer 6b
]

# CCFv3 voxel size in microns (25μm per voxel)
VOXEL_SIZE_UM = 25.0

# Output directory
OUTPUT_DIR = BASE_DIR / 'output'


def load_ccfv3_data():
    """Load CCFv3 annotation and template NRRD files."""
    if not ANNOTATION_FILE.exists():
        raise FileNotFoundError(
            f"Annotation file not found: {ANNOTATION_FILE}\n"
            f"Please download it to the data/ directory."
        )
    
    print(f"Loading annotation file: {ANNOTATION_FILE}")
    annotation_data, annotation_header = nrrd.read(str(ANNOTATION_FILE))
    
    print(f"Annotation volume shape: {annotation_data.shape}")
    print(f"Annotation data type: {annotation_data.dtype}")
    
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


def extract_visp_hull(annotation_data, visp_layer_ids=None):
    """Extract VISp region and create 3D hull.
    
    The annotation file uses structure graph IDs directly.
    Structure ID 385 (VISp parent) doesn't exist in the annotation file,
    so we aggregate all VISp layer structure IDs to represent the parent VISp area.
    
    Parameters:
    -----------
    annotation_data : array
        CCFv3 annotation volume
    visp_layer_ids : list, optional
        List of VISp layer structure IDs. If None, uses VISP_LAYER_IDS.
    """
    if visp_layer_ids is None:
        visp_layer_ids = get_visp_layer_ids()
    
    print(f"Extracting VISp region (structure ID {VISP_STRUCTURE_ID}) by aggregating {len(visp_layer_ids)} layers...")
    
    # First check if parent ID 385 exists directly
    parent_voxels = np.sum(annotation_data == VISP_STRUCTURE_ID)
    if parent_voxels > 0:
        print(f"Found VISp parent (ID {VISP_STRUCTURE_ID}) directly: {parent_voxels:,} voxels")
        visp_mask = (annotation_data == VISP_STRUCTURE_ID).astype(np.uint8)
    else:
        # Create binary mask by aggregating all VISp layers
        visp_mask = np.zeros_like(annotation_data, dtype=np.uint8)
        
        for layer_id in visp_layer_ids:
            layer_mask = (annotation_data == layer_id).astype(np.uint8)
            n_voxels = np.sum(layer_mask)
            if n_voxels > 0:
                visp_mask = np.logical_or(visp_mask, layer_mask).astype(np.uint8)
                # Get layer name from API for better reporting
                try:
                    import requests
                    url = f'https://api.brain-map.org/api/v2/data/Structure/{layer_id}.json'
                    resp = requests.get(url, timeout=5)
                    if resp.status_code == 200:
                        d = resp.json()
                        if d.get('msg'):
                            layer_name = d['msg'][0].get('acronym', f'ID_{layer_id}')
                        else:
                            layer_name = f'ID_{layer_id}'
                    else:
                        layer_name = f'ID_{layer_id}'
                except:
                    layer_name = f'ID_{layer_id}'
                
                print(f"  {layer_name} (structure ID {layer_id}): {n_voxels:,} voxels")
    
    n_voxels = np.sum(visp_mask)
    print(f"Total VISp voxel count (aggregated): {n_voxels:,}")
    
    if n_voxels == 0:
        raise ValueError(f"No voxels found for VISp (checked structure IDs: {[VISP_STRUCTURE_ID] + visp_layer_ids})")
    
    # Create mesh from binary volume using marching cubes
    from skimage import measure
    
    # Apply marching cubes to create mesh
    verts, faces, normals, values = measure.marching_cubes(
        visp_mask, 
        level=0.5,
        spacing=(1.0, 1.0, 1.0)  # CCFv3 uses 25um voxels, but we'll work in voxel space
    )
    
    print(f"VISp mesh vertices: {len(verts)}, faces: {len(faces)}")
    
    # Convert faces to PyVista format (each face starts with number of vertices)
    # scikit-image returns faces as (N, 3) array, PyVista needs (N*4,) with [3, i, j, k] for each face
    pv_faces = np.column_stack([np.full(len(faces), 3), faces]).ravel()
    
    # Create PyVista mesh
    visp_mesh = pv.PolyData(verts, pv_faces)
    
    return visp_mesh


def create_brain_outline(annotation_data):
    """Create a simple brain outline from the annotation volume."""
    print("Creating brain outline...")
    
    # Create binary mask for all brain tissue (non-zero values)
    brain_mask = (annotation_data > 0).astype(np.uint8)
    
    # Use marching cubes with lower resolution for performance
    from skimage import measure
    
    # Downsample for performance (reduce factor for better quality)
    downsample_factor = 1
    brain_mask_ds = brain_mask[::downsample_factor, ::downsample_factor, ::downsample_factor]
    
    verts, faces, normals, values = measure.marching_cubes(
        brain_mask_ds,
        level=0.5,
        spacing=(downsample_factor, downsample_factor, downsample_factor)
    )
    
    # Convert faces to PyVista format
    pv_faces = np.column_stack([np.full(len(faces), 3), faces]).ravel()
    
    brain_mesh = pv.PolyData(verts, pv_faces)
    
    print(f"Brain outline mesh: {len(verts)} vertices, {len(faces)} faces")
    
    return brain_mesh


def load_injection_dataframe(csv_path=None):
    """Load injection points from CSV file or create sample dataframe.
    
    Coordinates are expected to be in microns from the Allen Brain Explorer online viewer,
    which uses: X=AP (Anterior-Posterior), Y=DV (Dorsal-Ventral), Z=ML (Medial-Lateral).
    
    These are converted to the annotation file's coordinate system:
    - Annotation file uses: left-posterior-superior
    - Mapping: Online X_AP → Annotation Y_posterior
               Online Y_DV → Annotation Z_superior
               Online Z_ML → Annotation X_left
    """
    if csv_path and Path(csv_path).exists():
        df = pd.read_csv(csv_path)
        print(f"Loaded {len(df)} injection points from {csv_path}")
    else:
        # Create sample dataframe with test point (in microns)
        df = pd.DataFrame({
            'sample': ['test'],
            'x': [8162],
            'y': [905],
            'z': [7975]
        })
        print(f"Created sample dataframe with test point: (8162, 905, 7975) μm")
        
        # Save sample dataframe
        sample_csv = DATA_DIR / 'injection_points.csv'
        df.to_csv(sample_csv, index=False)
        print(f"Saved sample dataframe to: {sample_csv}")
    
    # Convert coordinates from microns to voxels
    # Based on analysis: Online viewer coordinates map directly to annotation file coordinates
    # Online viewer: X=AP, Y=DV, Z=ML (in microns)
    # Annotation file: data[X, Y, Z] where the coordinate system aligns with online viewer
    # No axis swapping needed - direct 1:1 mapping
    if 'x' in df.columns and 'y' in df.columns and 'z' in df.columns:
        print(f"Converting coordinates from online viewer to annotation file...")
        print(f"  Online viewer: X=AP, Y=DV, Z=ML (in microns)")
        print(f"  Using direct 1:1 mapping (no axis swap needed)")
        
        # Convert microns to voxels (25μm per voxel) - direct mapping
        df['x_vox'] = df['x'] / VOXEL_SIZE_UM  # X_AP → X
        df['y_vox'] = df['y'] / VOXEL_SIZE_UM  # Y_DV → Y
        df['z_vox'] = df['z'] / VOXEL_SIZE_UM  # Z_ML → Z
        
        print(f"Sample point:")
        print(f"  Online viewer: X_AP={df['x'].iloc[0]}, Y_DV={df['y'].iloc[0]}, Z_ML={df['z'].iloc[0]} μm")
        print(f"  → Annotation indices: X={df['x_vox'].iloc[0]:.1f}, Y={df['y_vox'].iloc[0]:.1f}, Z={df['z_vox'].iloc[0]:.1f} voxels")
    
    return df


def create_ball_mesh(center, radius=20):
    """Create a sphere mesh at given center coordinates.
    
    Parameters:
    -----------
    center : list or array
        Center coordinates in voxel space
    radius : float
        Radius in voxels (default 20 voxels = 500μm)
    """
    sphere = pv.Sphere(radius=radius, center=center)
    return sphere


def visualize_brain_with_injections(df, annotation_data, visp_mesh, output_path=None, 
                                     elevation=0, azimuth=0, preview_mode=False):
    """Create 3D visualization of brain, VISp hull, and injection points.
    
    Parameters:
    -----------
    df : DataFrame
        Injection points dataframe
    annotation_data : array
        CCFv3 annotation volume
    visp_mesh : PyVista mesh
        VISp hull mesh
    output_path : str or Path, optional
        Path to save the visualization image. If None, displays interactively.
    elevation : float, default=30
        Camera elevation angle in degrees (vertical rotation)
        - 0 = looking from the side
        - 90 = looking from the top
        - -90 = looking from the bottom
    azimuth : float, default=200
        Camera azimuth angle in degrees (horizontal rotation)
        - 0 = looking from front
        - 90 = looking from right
        - 180 = looking from back
        - 270 = looking from left
    preview_mode : bool, default=False
        If True, opens interactive preview window where you can:
        - Rotate/zoom with mouse
        - Press 's' to save current view
        - Press 'q' or close window to exit
    """
    print("Creating visualization...")
    
    # Create plotter - interactive if preview mode or no output path
    interactive = preview_mode or (output_path is None)
    plotter = pv.Plotter(off_screen=not interactive)
    plotter.set_background('black')
    
    # Add brain outline (semi-transparent)
    brain_mesh = create_brain_outline(annotation_data)
    plotter.add_mesh(
        brain_mesh,
        color='lightgray',
        opacity=0.2,
        show_edges=False,
        smooth_shading=True
    )
    
    # Add VISp hull
    plotter.add_mesh(
        visp_mesh,
        color='cyan',
        opacity=0.6,
        show_edges=True,
        edge_color='blue',
        line_width=2,
        smooth_shading=True
    )
    
    # Add injection points as balls
    # Use voxel radius: 5 voxels = 100μm (reasonable size for visualization)
    ball_radius_vox = 5
    
    for idx, row in df.iterrows():
        # Use voxel coordinates if available, otherwise assume input was already in voxels
        if 'x_vox' in row and 'y_vox' in row and 'z_vox' in row:
            center = [row['x_vox'], row['y_vox'], row['z_vox']]
        else:
            # Fallback: assume coordinates are already in voxel space
            center = [row['x'], row['y'], row['z']]
        
        ball = create_ball_mesh(center, radius=ball_radius_vox)
        
        # Color based on sample name if available
        color = 'yellow' if 'sample' in row and pd.notna(row.get('sample')) else 'red'
        plotter.add_mesh(
            ball,
            color=color,
            opacity=0.9,
            show_edges=False,
            smooth_shading=True,
            label=row.get('sample', f'Point {idx}')
        )
    
    # Set up camera view angle
    # For a horizontal/dorsal view (looking straight down from above):
    #   We set the camera position directly above the brain center, looking straight down
    #   Coordinate system: X=AP (anterior-posterior), Y=DV (dorsal-ventral), Z=ML (medial-lateral)
    #   For dorsal view: camera should be above (high Y), looking down (-Y direction)
    
    if elevation == 90:
        # Horizontal/dorsal view: camera directly above, looking straight down
        # Coordinate system: X=AP, Y=DV (dorsal=0, ventral=high), Z=ML
        # For dorsal view: camera at high Y (dorsal), looking down (-Y direction)
        
        # Get brain center from annotation data bounds
        # Data shape: (X, Y, Z) where X=AP, Y=DV, Z=ML
        center = (
            annotation_data.shape[0] / 2,  # X center (AP)
            annotation_data.shape[1] / 2,  # Y center (DV) 
            annotation_data.shape[2] / 2   # Z center (ML)
        )
        
        # Position camera high above the brain (at high Y, which is dorsal)
        # Camera should be looking straight down along the -Y axis
        camera_distance = max(annotation_data.shape) * 1.5
        
        # Camera positioned at: (X_center, Y_high, Z_center) looking down
        camera_pos = (center[0], center[1] + camera_distance, center[2])
        focal_point = center  # Looking at brain center
        
        # Up vector: Controls image orientation (which direction is "up" in the view)
        # For horizontal view, we need to rotate the up vector based on azimuth
        # Azimuth controls rotation around the viewing axis (vertical when elevation=90)
        import math
        
        # Position camera from ventral side (low Y, looking up) - this gives correct orientation
        camera_pos = (center[0], center[1] - camera_distance, center[2])  # Ventral side (low Y)
        
        # Up vector calculation with azimuth
        az_rad = math.radians(azimuth)
        up_vector = (math.sin(az_rad), 0, math.cos(az_rad))  # Rotate around Y axis
        
        plotter.camera.position = camera_pos
        plotter.camera.focal_point = focal_point
        plotter.camera.up = up_vector
        
        print(f"Camera: Horizontal view (looking from ventral side)")
        print(f"  Brain center: {center}")
        print(f"  Camera position: {camera_pos} (low Y = ventral, looking up)")
        print(f"  Focal point: {focal_point}")
        print(f"  Azimuth: {azimuth}° (controls rotation around viewing axis)")
        print(f"  Up vector: {up_vector}")
        print(f"  Note: Output may need 180° rotation in 2D space for final orientation")
    else:
        # For other views, use elevation/azimuth
        plotter.camera.elevation = elevation
        plotter.camera.azimuth = azimuth
        print(f"Camera angle: elevation={elevation}°, azimuth={azimuth}°")
    
    # Add axes (in voxel space)
    # Store axes config for re-adding after saving
    axes_config = {
        'line_width': 5,
        'labels_off': False,
        'xlabel': 'X (voxels)',
        'ylabel': 'Y (voxels)',
        'zlabel': 'Z (voxels)'
    }
    plotter.add_axes(**axes_config)
    
    # Add title
    plotter.add_text(
        'CCFv3 Mouse Brain with VISp Hull and Injection Points',
        font_size=14,
        position='upper_left',
        name='title_overlay'
    )
    
    # Add save callback for preview mode
    save_path = output_path if output_path else OUTPUT_DIR / 'brain_visualization.png'
    
    # Create save callback function
    def save_current_view():
        """Save the current view to file."""
        nonlocal save_path
        current_save_path = save_path
        if not current_save_path:
            current_save_path = OUTPUT_DIR / 'brain_visualization.png'
        
        # Ensure output directory exists
        Path(current_save_path).parent.mkdir(exist_ok=True)
        
        try:
            # Remove overlays before saving
            overlays_to_remove = ['instructions_overlay', 'title_overlay']
            for overlay_name in overlays_to_remove:
                try:
                    plotter.remove_actor(overlay_name)
                except:
                    pass  # Actor might not exist or already removed
            
            # Remove axes (accessed via renderer since add_axes doesn't support name parameter)
            try:
                if plotter.renderer.axes_actor:
                    plotter.renderer.RemoveActor(plotter.renderer.axes_actor)
                    plotter.renderer.axes_actor = None
            except:
                pass
            
            print(f"\nSaving current view to: {current_save_path}")
            plotter.screenshot(str(current_save_path))
            print("✓ Visualization saved!")
            
            # Re-add overlays after saving (so they're visible in preview)
            if interactive:
                # Re-add instructions overlay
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
            
            # Re-add title
            plotter.add_text(
                'CCFv3 Mouse Brain with VISp Hull and Injection Points',
                font_size=14,
                position='upper_left',
                name='title_overlay'
            )
            
            # Re-add axes (using stored config)
            plotter.add_axes(**axes_config)
            
            # Show confirmation message (temporary)
            plotter.add_text(
                f'Saved!',
                font_size=14,
                position='upper_right',
                color='lightgreen',
                name='save_confirmation'
            )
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
        # Interactive preview mode
        print("\n" + "=" * 60)
        print("Interactive Preview Mode")
        print("=" * 60)
        print("• Rotate the view with left-click + drag")
        print("• Pan with right-click + drag")
        print("• Zoom with scroll wheel")
        print("• Press 's' to save the current view")
        print("• Press 'q' or close window to exit")
        print("=" * 60 + "\n")
        
        plotter.show()
    else:
        # Non-interactive: save directly
        print(f"Saving visualization to: {save_path}")
        plotter.screenshot(str(save_path))
        print("Visualization saved!")
        plotter.close()


def main():
    """Main function to run the visualization."""
    print("=" * 60)
    print("CCFv3 Mouse Brain Injection Plotter")
    print("=" * 60)
    
    # Create output directory
    OUTPUT_DIR.mkdir(exist_ok=True)
    
    # Load CCFv3 data
    annotation_data, annotation_header = load_ccfv3_data()
    
    # Extract VISp hull (auto-detect ID if needed)
    visp_mesh = extract_visp_hull(annotation_data)
    
    # Load injection points dataframe
    injection_csv = DATA_DIR / 'injection_points.csv'
    df = load_injection_dataframe(injection_csv if injection_csv.exists() else None)
    
    # Create visualization
    # Adjust these angles to change the viewing angle:
    # - elevation: vertical rotation (0 = side view, 90 = top/dorsal view, -90 = bottom view)
    # - azimuth: horizontal rotation (0 = front, 90 = right, 180 = back, 270 = left)
    # 
    # For horizontal/coronal view (looking down from above/dorsal):
    #   elevation = 90, azimuth = 0 (straight down) or 180 (back toward viewer)
    # For side/sagittal view:
    #   elevation = 0, azimuth = 90 (right side) or 270 (left side)
    # For isometric/3D view:
    #   elevation = 30, azimuth = 45
    elevation = 90  # 90 = horizontal/dorsal view (looking down from above)
    azimuth = 90     # 0 = front-back aligned, 180 = back toward viewer
    
    # Set preview_mode=True to open interactive window where you can:
    # - Rotate/zoom with mouse to find the perfect angle
    # - Press 's' to save the current view
    # Set preview_mode=False to save directly without preview
    preview_mode = True  # Change to False for direct save without preview
    
    output_path = OUTPUT_DIR / 'brain_visualization.png'
    
    if preview_mode:
        # Interactive preview mode - output_path is optional (will use default if not provided)
        visualize_brain_with_injections(df, annotation_data, visp_mesh, 
                                       output_path=output_path,
                                       elevation=elevation,
                                       azimuth=azimuth,
                                       preview_mode=True)
    else:
        # Direct save mode
        visualize_brain_with_injections(df, annotation_data, visp_mesh, 
                                       output_path=output_path,
                                       elevation=elevation,
                                       azimuth=azimuth,
                                       preview_mode=False)
        
        print("\n" + "=" * 60)
        print("Visualization complete!")
        print(f"Output saved to: {output_path}")
        print("=" * 60)


if __name__ == '__main__':
    main()

