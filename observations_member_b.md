# Member B draft observations: Tasks 5-6

AI-assisted working notes for group review, not a final report section. The group
must verify the results and decide on the reasoning and claims used in its report.

## Task 5: character outlines

Input: A's cleaned Otsu binary, 135 x 910, 43,383 foreground pixels. A 3x3 square
erosion with background outside the ROI identifies foreground pixels whose
8-neighbourhood is not fully foreground. Subtracting this erosion from the mask
produces inner outlines, including internal hole boundaries. The explicit NumPy
implementation matches OpenCV erosion exactly for this image.

OpenCV contour hierarchy gives seven external contours and nine hole contours.
Seven external outlines correspond to seven connected regions, not ten letters:
the merged pairs are still merged at this stage. The separate contour plot is
useful for distinguishing hole boundaries from exterior boundaries.

Figures: `T5_01_character_outlines.png`, `T5_02_contour_hierarchy.png`.
Raster boundary output: `data/processed/T5_outline.png`.

## Task 6: width-guided partition

The median of the lower half of the seven component widths is 82.5 pixels. Ratios
rounded to the nearest integer classify widths 174/175 as two-character regions
and widths 79-88 as singles. This gives ten outputs without using the reference
string as an algorithm input.

A constrained dynamic program separates each pair around its midpoint. The cost
charges the mean foreground occupancy of the two columns adjacent to the boundary,
a quadratic distance penalty from the midpoint, and a small movement penalty.
The chosen band radius is 5% of pair width, centre weight 0.2 and movement weight
0.05. The seam can move by at most one pixel per row. Pixels are assigned to one
side or the other, not erased. The seam therefore expresses a segmentation
boundary even when the original connected region cannot be disconnected without
cutting through foreground.

### Midpoint baseline and band sensitivity

| Region at ROI x | Human reference | Midpoint horizontal foreground contacts | DP contacts, 5% band |
|---|---|---:|---:|
| 106 | D4 | 26 | 3 |
| 460 | 80 | 18 | 12 |
| 722 | 00 | 46 | 36 |

This counts horizontal foreground adjacencies crossing the boundary, not total
8-neighbour adjacencies and not segmentation accuracy. The lower counts are a
useful cut diagnostic, but the glyphs must also be inspected visually.

Bands of 3%, 5% and 8% with centre weight fixed at 0.2 produce very similar seams
and the same contact counts for these three pairs. This is limited sensitivity
within the selected range; it does not establish robustness to other photographs.
A preliminary broad-band trial (10%, weaker centre weight 0.04) pulled the 00 seam
into the left zero's counter, visibly distorting the split. This motivates the
narrow centre prior and shows why minimizing foreground crossings alone is unsafe.
The retained sensitivity plot and CSV reproduce the controlled 3/5/8% sweep.

### Output checks

- Ten segments, each with one 8-connected component.
- Pixel-for-pixel conservation of all 43,383 original foreground pixels, with no
  duplicated ownership and no added foreground.
- Every PNG reloads identically; exported binary crops plus the index reconstruct
  the numeric label image and original Task 4 foreground exactly.
- Visual gallery order agrees with the supplied reference HD44780A00. These are
  human reference labels, not automatic recognition results.
- IDs 2 (D) and 4 (the second 4) touch the original ROI edge. The existing crop
  limits source information; zero-padding cannot restore it.

### Assumptions and remaining work

The width model assumes approximately equal widths and only singles/pairs. Unequal
fonts, strong skew, larger merged groups and fragmented glyphs are not covered.
There is no pixel-level ground-truth mask, so no segmentation-accuracy percentage
is reported. The 00 division is visually plausible but ambiguous inside its thick
bridge. Classifier performance and domain mismatch must be evaluated by C and D.

The default exports are binary plus masked grayscale foreground, with eight pixels
of black padding and no resizing. C and D control model-specific preprocessing.
No training/test split or classifier has been implemented here, and the microchip
image must not become training data.

Figures: `T6_01_pair_splitting.png`, `T6_02_labelled_characters.png`,
`T6_03_character_gallery.png`, `T6_04_seam_sensitivity.png`.

## Group discussion

1. Review the 00 split and whether A should revisit the top/bottom crop margin.
2. Confirm binary/masked-grayscale input expectations with both classifier owners.
3. Once recognition results exist, determine whether preprocessing or segmentation
   changes are needed, keeping ground-truth reference separate from predictions.
