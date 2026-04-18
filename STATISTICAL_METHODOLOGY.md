# Statistical Analysis Methodology

This document describes the statistical methods used in `scripts/analyze_injections.py` for analyzing injection point distributions in 3D space.

## Overview

The analysis script performs two main types of statistical tests:

1. **Between-Group Analysis**: Tests for significant differences in centroid positions between groups
2. **Within-Group Analysis**: Measures of spread, similarity, and consistency within each group

---

## Between-Group Analysis

### Hotelling's T² Test

**Purpose**: Test whether two groups have significantly different centroid positions in 3D space.

**Method**: Hotelling's T² is a multivariate generalization of the Student's t-test, allowing simultaneous comparison of multiple dependent variables (X, Y, Z coordinates).

#### What is a "Centroid"?

**Important**: Each group has **one centroid**, which is calculated as the **mean (average) of all injection point coordinates** within that group. This is **not**:
- An average of multiple centroids
- A calculation using standard error of the mean (SEM)
- A "grand centroid" calculated from all groups combined

**Example**: If Group 1 contains 5 injection points with coordinates:
- Point 1: \((x_1, y_1, z_1)\)
- Point 2: \((x_2, y_2, z_2)\)
- Point 3: \((x_3, y_3, z_3)\)
- Point 4: \((x_4, y_4, z_4)\)
- Point 5: \((x_5, y_5, z_5)\)

Then the centroid for Group 1 is:
\[
\text{Centroid}_1 = \left( \frac{x_1 + x_2 + x_3 + x_4 + x_5}{5}, \frac{y_1 + y_2 + y_3 + y_4 + y_5}{5}, \frac{z_1 + z_2 + z_3 + z_4 + z_5}{5} \right)
\]

This represents the **mean position** of all injection points in that group. The test then compares these group centroids pairwise (e.g., Group 1's centroid vs. Group 2's centroid) while accounting for the spread and correlation of the data within each group through the covariance matrix.

#### Mathematical Formulation

For two groups with sample sizes \(n_1\) and \(n_2\):

1. **Calculate group centroids**:
   \[
   \bar{\mathbf{x}}_1 = \frac{1}{n_1} \sum_{i=1}^{n_1} \mathbf{x}_{1i}, \quad
   \bar{\mathbf{x}}_2 = \frac{1}{n_2} \sum_{i=1}^{n_2} \mathbf{x}_{2i}
   \]
   where \(\mathbf{x}_{1i}\) and \(\mathbf{x}_{2i}\) are 3D coordinate vectors \((x, y, z)\) for each injection point. Each centroid is the mean of all injection point coordinates within its respective group.

2. **Calculate pooled covariance matrix**:
   \[
   \mathbf{S}_p = \frac{(n_1 - 1)\mathbf{S}_1 + (n_2 - 1)\mathbf{S}_2}{n_1 + n_2 - 2}
   \]
   where \(\mathbf{S}_1\) and \(\mathbf{S}_2\) are the sample covariance matrices for groups 1 and 2.

3. **Compute Hotelling's T² statistic**:
   \[
   T^2 = \frac{n_1 n_2}{n_1 + n_2} (\bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_2)^T \mathbf{S}_p^{-1} (\bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_2)
   \]

4. **Convert to F-statistic**:
   \[
   F = \frac{n_1 + n_2 - p - 1}{p(n_1 + n_2 - 2)} T^2
   \]
   where \(p = 3\) (the number of dimensions).

5. **Test statistic distribution**:
   - Under the null hypothesis (no difference between group centroids), \(F\) follows an F-distribution with degrees of freedom:
     - Numerator: \(df_1 = p = 3\)
     - Denominator: \(df_2 = n_1 + n_2 - p - 1\)

6. **P-value calculation**:
   \[
   p\text{-value} = 1 - F_{df_1, df_2}(F_{\text{observed}})
   \]

#### Interpretation

- **Null Hypothesis (\(H_0\))**: The two groups have the same centroid position in 3D space.
- **Alternative Hypothesis (\(H_1\))**: The two groups have different centroid positions.
- **Significance level**: \(\alpha = 0.05\)
- If \(p < 0.05\), we reject \(H_0\) and conclude that the groups have significantly different centroids.

#### Advantages

- **Multivariate**: Tests all three dimensions simultaneously, accounting for correlations between X, Y, and Z coordinates.
- **Controls Type I error**: More appropriate than performing three separate univariate t-tests, which would inflate the family-wise error rate.
- **Accounts for covariance**: Considers the shape and orientation of the data distribution, not just the mean positions.

#### Limitations

- **Sample size requirements**: Requires \(n_1 + n_2 > p + 1\) (at least 4 total samples for 3D data).
- **Covariance matrix invertibility**: If the pooled covariance matrix is singular (e.g., all points are collinear), the test cannot be performed. In this case, the script falls back to univariate t-tests on each axis with Bonferroni correction.

#### Fallback Method

If the covariance matrix is singular (non-invertible), the script performs:
- Three separate univariate t-tests (one for each axis: X, Y, Z)
- Bonferroni correction: \(p_{\text{adjusted}} = \min(p_X, p_Y, p_Z) \times 3\)

This is a conservative approach that controls the family-wise error rate but may have reduced power compared to the multivariate test.

---

## Within-Group Analysis

### Position Spread Metrics

#### 1. Distance from Centroid

**Purpose**: Measure how spread out injection points are within each group.

**Calculation**:
- For each injection point \(i\) in group \(g\):
  \[
  d_i = \|\mathbf{x}_i - \bar{\mathbf{x}}_g\|
  \]
  where \(\bar{\mathbf{x}}_g\) is the group centroid and \(\|\cdot\|\) is the Euclidean norm.

**Statistics reported**:
- **Mean distance**: \(\bar{d} = \frac{1}{n} \sum_{i=1}^{n} d_i\)
- **Standard deviation**: \(\sigma_d = \sqrt{\frac{1}{n-1} \sum_{i=1}^{n} (d_i - \bar{d})^2}\)
- **Maximum distance**: \(\max(d_i)\)

**Interpretation**:
- Lower values indicate tighter clustering around the centroid.
- Higher values indicate greater spread within the group.

#### 2. Pairwise Distances

**Purpose**: Measure the typical distance between any two injection points within a group.

**Calculation**:
- For all pairs of points \((i, j)\) in group \(g\):
  \[
  d_{ij} = \|\mathbf{x}_i - \mathbf{x}_j\|
  \]
- Total number of pairs: \(\binom{n}{2} = \frac{n(n-1)}{2}\)

**Statistics reported**:
- **Mean pairwise distance**: \(\bar{d}_{\text{pair}} = \frac{1}{\binom{n}{2}} \sum_{i<j} d_{ij}\)
- **Standard deviation**: \(\sigma_{d_{\text{pair}}}\)

**Interpretation**:
- Provides a measure of overall group dispersion.
- Useful for comparing consistency across groups.

#### 3. Standard Deviations by Axis

**Purpose**: Measure spread along each anatomical axis independently.

**Calculation**:
- For each axis \(k \in \{X, Y, Z\}\):
  \[
  \sigma_k = \sqrt{\frac{1}{n-1} \sum_{i=1}^{n} (x_{ik} - \bar{x}_k)^2}
  \]

**Axes**:
- **X-axis (AP)**: Anterior-Posterior direction
- **Y-axis (DV)**: Dorsal-Ventral direction
- **Z-axis (ML)**: Medial-Lateral direction

**Interpretation**:
- Identifies which anatomical direction has the most variability.
- Useful for understanding the shape of the injection distribution.

---

### Ellipsoid Volume Statistics

**Purpose**: Analyze the consistency of injection site sizes within each group.

#### Volume Calculation

For each injection point with `coronal_width` (\(w_c\)) and `sagittal_width` (\(w_s\)):

1. **Convert diameters to radii**:
   \[
   r_x = \frac{w_s}{2} \quad \text{(X-axis, AP direction)}
   \]
   \[
   r_y = \frac{w_c + w_s}{4} \quad \text{(Y-axis, DV direction - average)}
   \]
   \[
   r_z = \frac{w_c}{2} \quad \text{(Z-axis, ML direction)}
   \]

2. **Calculate ellipsoid volume**:
   \[
   V = \frac{4}{3} \pi r_x r_y r_z
   \]

**Note**: The Y-axis (DV) radius uses the average of coronal and sagittal widths to create a reasonable 3D ellipsoid shape.

#### Volume Statistics

For each group, the following statistics are calculated:

- **Mean volume**: \(\bar{V} = \frac{1}{n} \sum_{i=1}^{n} V_i\)
- **Standard deviation**: \(\sigma_V = \sqrt{\frac{1}{n-1} \sum_{i=1}^{n} (V_i - \bar{V})^2}\)
- **Coefficient of variation (CV)**: \(\text{CV} = \frac{\sigma_V}{\bar{V}}\)
- **Minimum volume**: \(\min(V_i)\)
- **Maximum volume**: \(\max(V_i)\)

#### Interpretation

- **Mean volume**: Typical injection site size for the group.
- **CV (Coefficient of Variation)**: Normalized measure of variability.
  - CV < 0.2: Low variability (consistent injection sizes)
  - 0.2 ≤ CV < 0.5: Moderate variability
  - CV ≥ 0.5: High variability (inconsistent injection sizes)
- **Range**: Spread of injection site sizes within the group.

---

## Coordinate System

All coordinates are in **microns (μm)** from the CCFv3 online viewer coordinate system:
- **X-axis**: Anterior-Posterior (AP) direction
- **Y-axis**: Dorsal-Ventral (DV) direction
- **Z-axis**: Medial-Lateral (ML) direction

Distances and volumes are reported in:
- **Distances**: Microns (μm)
- **Volumes**: Cubic microns (μm³) or nanoliters (nL), where 1 nL = 10⁹ μm³

---

## Statistical Assumptions

### Hotelling's T² Test Assumptions

1. **Multivariate normality**: The data in each group should follow a multivariate normal distribution.
   - **Robustness**: The test is relatively robust to violations of this assumption, especially with larger sample sizes.

2. **Equal covariance matrices**: The covariance matrices of the two groups should be equal (homoscedasticity).
   - **Note**: The pooled covariance matrix assumes this equality.
   - **Robustness**: The test is reasonably robust to moderate violations.

3. **Independence**: Observations within and between groups should be independent.

4. **Sample size**: Requires \(n_1 + n_2 > p + 1\) (at least 4 total samples for 3D data).

### Within-Group Analysis Assumptions

- **No specific distributional assumptions**: The descriptive statistics (mean, std, distances) are non-parametric and do not require specific distributional assumptions.
- **Independence**: Injection points should be independent observations.

---

## Multiple Comparisons

When comparing multiple groups pairwise, the script performs all possible pairwise comparisons:
- For \(k\) groups, there are \(\binom{k}{2} = \frac{k(k-1)}{2}\) comparisons.

**Note**: The script does **not** apply multiple comparisons correction (e.g., Bonferroni, FDR) to the p-values. If you are performing many pairwise comparisons, consider:
- **Bonferroni correction**: Multiply each p-value by the number of comparisons
- **False Discovery Rate (FDR)**: Less conservative than Bonferroni
- **Family-wise error rate control**: Adjust significance threshold based on number of tests

**Recommendation**: For exploratory analysis, report uncorrected p-values but interpret with caution. For confirmatory analysis, apply appropriate multiple comparisons correction.

---

## References

1. **Hotelling, H. (1931)**: "The Generalization of Student's Ratio." *Annals of Mathematical Statistics*, 2(3), 360-378.

2. **Johnson, R. A., & Wichern, D. W. (2007)**: *Applied Multivariate Statistical Analysis* (6th ed.). Pearson Prentice Hall.

3. **Rencher, A. C., & Christensen, W. F. (2012)**: *Methods of Multivariate Analysis* (3rd ed.). Wiley.

---

## Implementation Notes

- The script uses `scipy.stats` for statistical functions.
- `numpy.linalg.inv()` is used for matrix inversion in Hotelling's T² test.
- `scipy.spatial.distance.pdist()` is used for efficient pairwise distance calculations.
- Singular covariance matrices are detected using `numpy.linalg.LinAlgError` exceptions.

---

## Example Interpretation

### Between-Group Results

```
Group 1 vs Group 2:
  Centroid distance: 223.3 μm
  p-value: 0.926678
  Significant: No
```

**Interpretation**: Groups 1 and 2 have centroids that are 223.3 μm apart, but this difference is not statistically significant (p = 0.927). We cannot reject the null hypothesis that the groups have the same centroid position.

### Within-Group Results

```
Group 1 (n=5):
  Mean distance from centroid: 489.6 μm
  Mean pairwise distance: 734.9 μm
  Volume CV: 0.790
```

**Interpretation**: 
- Injection points in Group 1 are, on average, 489.6 μm away from the group centroid.
- The typical distance between any two injection points is 734.9 μm.
- The coefficient of variation for injection volumes is 0.790, indicating high variability in injection site sizes (79% relative variability).

