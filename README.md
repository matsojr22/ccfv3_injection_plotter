# CCFv3 Injection Plotter

Visualize mouse brain with VISp hull and injection points in CCFv3 (Common Coordinate Framework version 3) coordinate space.

## Setup

### 1. Create Conda Environment

```bash
conda env create -f environment.yml
conda activate injection_plotter
```

Alternatively, install dependencies directly:

```bash
conda create -n injection_plotter python=3.9
conda activate injection_plotter
pip install -r requirements.txt
```

### 2. Download CCFv3 Resources

Download the required CCFv3 NRRD files:

```bash
python scripts/download_resources.py
```

This will download:
- `data/annotation_25.nrrd` - CCFv3 annotation volume (structure IDs)
- `data/template_25.nrrd` - CCFv3 template volume (reference brain)

**Note:** These files are large (~1-2 GB each). The download may take several minutes depending on your connection.

### 3. Verify Setup (Optional)

Check that everything is set up correctly:

```bash
python scripts/verify_setup.py
```

### 4. Run Visualization

```bash
python scripts/visualize_injections.py
```

This will:
- Load the CCFv3 annotation data
- Extract the VISp (Primary Visual Area) hull
- Load injection points from `data/injection_points.csv`
- Create a 3D visualization with isometric view
- Save the output to `output/brain_visualization.png`

## Project Structure

```
ccfv3_injection_plotter/
├── data/                    # CCFv3 NRRD files and injection point data
│   ├── annotation_25.nrrd  # CCFv3 annotation volume (download required)
│   ├── template_25.nrrd    # CCFv3 template volume (download required)
│   └── injection_points.csv # Injection point coordinates (auto-created)
├── scripts/                 # Python scripts
│   ├── visualize_injections.py  # Main visualization script
│   └── download_resources.py    # Resource downloader
├── resources/              # Additional resources
├── output/                 # Generated visualizations
├── environment.yml         # Conda environment specification
├── requirements.txt        # Python package requirements
└── README.md              # This file
```

## Adding Injection Points

Edit `data/injection_points.csv` with your injection coordinates. The CSV should have columns:
- `sample`: Sample identifier (optional)
- `x`: X coordinate in CCFv3 space
- `y`: Y coordinate in CCFv3 space
- `z`: Z coordinate in CCFv3 space

Example:
```csv
sample,x,y,z
test,8162,905,7975
sample1,8000,900,8000
sample2,8200,950,7900
```

## Coordinate System

The CCFv3 coordinate system uses 25μm voxels. Coordinates are in voxel space (0-indexed).

## Statistical Analysis

A separate script (`scripts/analyze_injections.py`) performs statistical analysis on injection point distributions:

### Between-Group Analysis
- **Hotelling's T² test**: Multivariate t-test comparing group centroids in 3D space
- Tests for significant differences in clustering between groups
- Reports centroid distances, F-statistics, and p-values for all pairwise comparisons

### Within-Group Analysis
- **Position spread metrics**: Mean/std distances from centroid, pairwise distances
- **Standard deviations** along each axis (X=AP, Y=DV, Z=ML)
- **Ellipsoid volume statistics**: Mean, std, coefficient of variation (CV) for injection site volumes
- Measures similarity of injections within each group

### Usage

```bash
# Analyze default CSV file
python scripts/analyze_injections.py

# Analyze specific CSV file
python scripts/analyze_injections.py data/injection_points.csv

# Save results to custom location
python scripts/analyze_injections.py --output results/my_analysis.txt

# Generate bar plots for comparisons
python scripts/analyze_injections.py --plot

# Generate plots with custom output path
python scripts/analyze_injections.py --plot --plot-output results/comparisons.png
```

Results are printed to the console and saved to `output/analysis_results.txt` by default.

### Summary Statistics CSV Export

The script automatically generates four CSV files with all input and calculated data:

1. **`summary_statistics.comprehensive.csv`** ⭐ **MAIN FILE** - One row per injection point with ALL data
   - **Original input data**: sample, group, x, y, z, coronal_width, sagittal_width
   - **Calculated values**: volume_um3, volume_nL, distance_from_centroid_um, distance_from_centroid_std
   - **Group-level statistics** (repeated for each point in group):
     - Group centroid coordinates (group_centroid_x/y/z_um)
     - Group spread metrics (mean/std/max distance from centroid, pairwise distances)
     - Group axis standard deviations (group_std_x/y/z_um)
     - Group volume statistics (mean, std, CV, min, max)
   - **Pairwise comparison results** (for this point's group vs all other groups):
     - For each other group: centroid_distance_um, t_squared, f_statistic, p_value, significant
     - Other group's centroid coordinates
   - **Total: 60+ columns** with all input data, calculated values, group stats, and test results

2. **`summary_statistics.individual_points.csv`**: One row per injection point (simplified)
   - Original input data and calculated values only

3. **`summary_statistics.group_summary.csv`**: One row per group
   - Group centroid coordinates and all group-level statistics

4. **`summary_statistics.pairwise_comparisons.csv`**: One row per group comparison
   - All pairwise test results with statistics

**Recommended**: Use `summary_statistics.comprehensive.csv` as it contains everything in a single file. The other files are provided for convenience if you need separate views of the data.

These CSV files provide a complete record of all analyses and can be easily imported into Excel, R, or other analysis tools.

### Visualization

The script can generate multiple types of plots when using the `--plot` flag:

#### 1. Bar Plots (`comparison_plots.png` / `.svg`)
- **Centroid distances** between groups with p-values displayed on each bar
- **P-value plot** showing statistical significance with α = 0.05 threshold line
- Significant comparisons are highlighted in red, non-significant in gray
- P-values are formatted with significance indicators (*, **, ***)
- **Exported as both PNG (300 DPI) and SVG** with Helvetica/Arial fonts

#### 2. 3D Distribution Plot (`3d_distributions.png` / `.svg`)
- **3D scatter plot** showing all injection points colored by group
- **Group centroids** marked with star symbols
- **95% confidence ellipsoids** around each group's centroid
- Visualizes the spatial distribution and overlap/separation between groups
- Standard visualization for multivariate statistical tests
- **Exported as both PNG (300 DPI) and SVG** with Helvetica/Arial fonts

#### 3. 2D Projection Plots (`2d_projections.png` / `.svg`)
- **Three 2D projections**: XY (AP-DV), XZ (AP-ML), and YZ (DV-ML) planes
- **Data points** and **centroids** for each group
- **95% confidence ellipses** on each projection plane
- Easier to interpret than 3D plots and suitable for publications
- Shows distribution shape and orientation in each anatomical plane
- **Exported as both PNG (300 DPI) and SVG** with Helvetica/Arial fonts

**Note**: All plots use Helvetica font (with Arial fallback) and are exported with `svg.fonttype = 'none'` for maximum compatibility. SVG files embed fonts as paths, ensuring consistent rendering across different systems.

### Methodology Documentation

For detailed information about the statistical methods, assumptions, and interpretation, see **[STATISTICAL_METHODOLOGY.md](STATISTICAL_METHODOLOGY.md)**.

## Notes

- **VISp ID Mapping**: The annotation file uses `atlas_id` values (755 for VISp), not structure graph IDs (385). The script automatically uses the correct annotation ID.
- The visualization uses an isometric view for optimal XYZ visualization
- Ball size is set to 5 voxels radius (125μm) by default (adjustable in the script)
- Brain outline is rendered semi-transparent for context
- **Important**: Structure graph IDs (like 385) differ from annotation file IDs (like 755). The script handles this mapping automatically.

