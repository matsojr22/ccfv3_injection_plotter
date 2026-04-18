"""
Verification script to analyze and document coordinate system alignment
between CCFv3 NRRD files and the Allen Brain Atlas online viewer.
"""
import numpy as np
import nrrd
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / 'data'
ANNOTATION_FILE = DATA_DIR / 'annotation_25.nrrd'

print("=" * 70)
print("CCFv3 Coordinate System Verification")
print("=" * 70)

# Load NRRD file
if not ANNOTATION_FILE.exists():
    print(f"Error: {ANNOTATION_FILE} not found")
    exit(1)

data, header = nrrd.read(str(ANNOTATION_FILE))

print("\n1. NRRD FILE INFORMATION:")
print("-" * 70)
print(f"File: {ANNOTATION_FILE.name}")
print(f"Shape: {data.shape} (X, Y, Z)")
print(f"Space attribute: {header.get('space', 'unknown')}")
print(f"Space directions:\n{header.get('space directions', 'unknown')}")
print(f"Space origin: {header.get('space origin', 'unknown')}")

# Extract spacing
if 'space directions' in header:
    space_dirs = header['space directions']
    if isinstance(space_dirs, np.ndarray):
        spacing = np.abs(np.diag(space_dirs))
        print(f"Voxel spacing: {spacing} μm/voxel")

print("\n2. COORDINATE SYSTEM DEFINITIONS:")
print("-" * 70)
print("CCFv3 Standard (PIR - Posterior-Inferior-Right):")
print("  X-axis: Anterior → Posterior (increasing)")
print("  Y-axis: Superior → Inferior (increasing)")  
print("  Z-axis: Left → Right (increasing)")
print("\nNRRD Header says: 'left-posterior-superior'")
print("  X-axis: Right → Left (positive = left)")
print("  Y-axis: Anterior → Posterior (positive = posterior)")
print("  Z-axis: Inferior → Superior (positive = superior)")

print("\n3. ONLINE VIEWER COORDINATE SYSTEM:")
print("-" * 70)
print("According to Allen Brain Atlas documentation:")
print("  Uses PIR system: X=AP, Y=DV, Z=ML")
print("  Coordinates provided in MICRONS")
print("  X increases: Anterior → Posterior")
print("  Y increases: Superior → Inferior (Dorsal → Ventral)")
print("  Z increases: Left → Right")

print("\n4. COORDINATE TRANSFORMATION ANALYSIS:")
print("-" * 70)
print("If NRRD header is CORRECT (left-posterior-superior):")
print("  NRRD X = -Online Z (left = -right)")
print("  NRRD Y = Online X (posterior = AP)")
print("  NRRD Z = -Online Y (superior = -inferior)")
print("\nIf NRRD header is INCORRECT (actual data is PIR):")
print("  NRRD X = Online X (direct mapping)")
print("  NRRD Y = Online Y (direct mapping)")
print("  NRRD Z = Online Z (direct mapping)")

print("\n5. CURRENT IMPLEMENTATION:")
print("-" * 70)
print("Using DIRECT 1:1 mapping (assumes NRRD header is incorrect)")
print("  Online X (AP, microns) → NRRD X (voxels)")
print("  Online Y (DV, microns) → NRRD Y (voxels)")
print("  Online Z (ML, microns) → NRRD Z (voxels)")
print("  Conversion: divide by 25 μm/voxel")

print("\n6. VERIFICATION RECOMMENDATIONS:")
print("-" * 70)
print("To verify coordinate system alignment:")
print("1. Pick a known landmark point in the online viewer")
print("2. Note its coordinates (X, Y, Z in microns)")
print("3. Convert to voxels: divide by 25")
print("4. Check if that voxel location in NRRD file contains the expected structure")
print("5. If structure doesn't match, try the alternative transformation")

print("\n7. TEST POINT FROM CSV:")
print("-" * 70)
test_point_microns = (8773, 1216, 2994)  # First point from CSV
test_point_voxels = (test_point_microns[0] / 25, 
                     test_point_microns[1] / 25, 
                     test_point_microns[2] / 25)
print(f"Test point (microns): {test_point_microns}")
print(f"Test point (voxels): ({test_point_voxels[0]:.2f}, {test_point_voxels[1]:.2f}, {test_point_voxels[2]:.2f})")
print(f"Valid range: X=[0-{data.shape[0]-1}], Y=[0-{data.shape[1]-1}], Z=[0-{data.shape[2]-1}]")

# Check if point is in valid range
if (0 <= test_point_voxels[0] < data.shape[0] and
    0 <= test_point_voxels[1] < data.shape[1] and
    0 <= test_point_voxels[2] < data.shape[2]):
    print("✓ Point is within valid range")
    x_idx = int(test_point_voxels[0])
    y_idx = int(test_point_voxels[1])
    z_idx = int(test_point_voxels[2])
    structure_id = data[x_idx, y_idx, z_idx]
    print(f"Structure ID at this location: {structure_id}")
else:
    print("✗ Point is OUTSIDE valid range")

print("\n" + "=" * 70)
print("Note: Documentation suggests NRRD orientation headers may be incorrect.")
print("The current implementation uses direct mapping, which should be verified")
print("by checking known landmark points.")
print("=" * 70)

