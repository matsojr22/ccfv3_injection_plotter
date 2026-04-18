# CCFv3 Coordinate System Verification

## Summary

This document verifies the coordinate system alignment between:
1. **Allen Brain Atlas Online Viewer** (source of injection point coordinates)
2. **CCFv3 NRRD annotation files** (used for visualization)

## Coordinate System Definitions

### CCFv3 Standard (PIR - Posterior-Inferior-Right)
According to Allen Brain Atlas documentation:
- **X-axis**: Anterior → Posterior (increasing)
- **Y-axis**: Superior → Inferior (increasing, also called Dorsal → Ventral)
- **Z-axis**: Left → Right (increasing, also called Medial → Lateral)

### Online Viewer
- Uses **PIR coordinate system**
- Coordinates provided in **MICRONS**
- X = AP (Anterior-Posterior)
- Y = DV (Dorsal-Ventral)
- Z = ML (Medial-Lateral)

### NRRD File Header
- Header says: `space: left-posterior-superior`
- This would mean:
  - X-axis: Right → Left (positive = left)
  - Y-axis: Anterior → Posterior (positive = posterior)
  - Z-axis: Inferior → Superior (positive = superior)
- **However**: Documentation suggests NRRD orientation headers may be incorrect

## Current Implementation

The code uses **DIRECT 1:1 mapping**, assuming the NRRD data is actually in PIR system (despite what the header says and given that allen docs say to sometimes ignore the header):

```
Online Viewer (microns) → NRRD (voxels)
  X (AP) → X (divide by 25)
  Y (DV) → Y (divide by 25)
  Z (ML) → Z (divide by 25)
```

## Verification Results

### Test Point Verification
- Test point from CSV: `(8773, 1216, 2994)` microns
- Converted to voxels: `(350.92, 48.64, 119.76)`
- Structure ID at this location: **721** (VISp4 - Primary visual area, layer 4)
- **Result**: ✓ Point is correctly located in VISp region

This suggests the direct mapping is working correctly for VISp injection points.

## Alternative Transformation (if needed)

If coordinates appear misaligned, try this alternative transformation (assuming NRRD header is correct):

```python
# Alternative: NRRD header is correct (left-posterior-superior)
x_vox = -z / VOXEL_SIZE_UM  # NRRD X = -Online Z
y_vox = x / VOXEL_SIZE_UM   # NRRD Y = Online X  
z_vox = -y / VOXEL_SIZE_UM  # NRRD Z = -Online Y
```

## Verification Recommendations

To verify coordinate alignment for your specific points:

1. Pick a known landmark in the online viewer (e.g., center of a specific brain region)
2. Note its coordinates (X, Y, Z in microns)
3. Convert to voxels: divide by 25
4. Check structure ID at that location in the NRRD file
5. Verify the structure matches the expected landmark
6. If mismatch, try the alternative transformation

## Files

- Main script: `scripts/visualize_injections.py`
- Verification script: `scripts/verify_coordinate_systems.py`

## References

- Cell Locator documentation on coordinate systems
- Allen Brain Atlas CCFv3 documentation
- NRRD file format specification

