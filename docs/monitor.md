# Reading the monitor

[PyACDM](../README.md) · [VIC files](../PYACDM.md) · [Results](reference.md)

## Inspect a stage

Click a point in a time plot or move the history slider to review a processed stage. Press **LIVE** to follow new stages again. The threshold lamps always show the latest measurements, even while you inspect an earlier stage.

Hover over a crack point to read its branch, inclination, width, slip and reliability index. The blue and green markers show reference points on opposite sides of the crack. The orange markers show the relative motion used to calculate opening and slip.

## Compare stages

Use **Overlay** to show the camera image, strain, displacement, correlation confidence or detected crack pixels beneath the crack pattern. Adjust opacity to see the underlying image. Lock the color scale to compare stages consistently.

- **Δ previous file** compares the selected stage with the previous processed stage. The first stage uses the reference.
- **Δ reference** compares the selected stage with the undeformed specimen.
- In the crack pixel difference view, red marks new pixels, pink marks unchanged pixels and blue marks pixels that disappeared.

## Interpret crack spacing

The spacing overlay shows the shortest path through a grid point between two distinct cracks. Paths stay inside the valid specimen area and cannot cross a crack. For parallel cracks, the spacing is their separation. Transparent areas have no defined spacing.

The nearest-crack overlay measures distance to one crack. Hover over the spacing map to inspect the paths used for a point.

## Group cracks

Use **Crack families** to group branches by inclination, length or area. Assign colors to inspect the groups on the map. The summary records maximum width and crack area for each family.
