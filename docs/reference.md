# Results and MATLAB comparison

[PyACDM](../README.md) · [Monitor](monitor.md)

## Saved files

| File | Contents |
| --- | --- |
| `summary.csv` | Status and measurements for each recorded stage |
| `settings.json` | Analysis parameters for reuse in the monitor or with `--settings` |
| `*_acdm.mat` | Detailed crack results at the selected save interval |

### Summary

Check `status` before interpreting a row. A skipped or unreadable stage does not represent a measurement of zero crack width.

| Columns | Meaning |
| --- | --- |
| `n_branches`, `n_points` | Number of branches and measurement points |
| `max_width_mm`, `max_width_X`, `max_width_Y` | Maximum opening in millimeters and its location |
| `crack_area_pct` | Crack area as a percentage of the analyzed area |
| `spacing_median_mm`, `spacing_mean_mm`, `spacing_p05_mm`, `spacing_p95_mm` | Median, mean and 5th and 95th percentiles of spacing |

The summary also includes load, processing times and any configured family measurements.

### MATLAB files

Open a result with MATLAB's `load` command. `BW` holds the crack skeleton and `BRANCH` stores the ordered points, geometry and kinematics. Indices start at one. The kinematic columns correspond to the reference and the measured stage. Use `width` for opening and `slip` for sliding.

For multiple areas of interest, `BW` contains a cell per area and `BRANCH.aoi` identifies the area. Additional results include `SPACING` and, when configured, `FAMILY`.

## Comparison with ACDM-RT

An earlier comparison of nine Karrer TC-5 stages reported matching crack skeletons, branch order and crack measurements between PyACDM and MATLAB ACDM-RT, with numerical differences at floating-point precision. The comparison covered that dataset only. The MATLAB reference data are separate from the [Python tests](code.md).

Differences to consider when comparing other experiments include the following.

- Threshold detection uses the current stage. MATLAB ACDM-RT can combine several stages.
- The optional multiple-reference-point method approximates the grid path with a straight digital line.
- PyACDM treats infinite values as missing and limits thinning to 1,000 iterations.
- Use the same DIC grids and parameters when comparing crack calculations.
