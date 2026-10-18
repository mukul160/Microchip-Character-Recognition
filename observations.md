# Task 1 observations: contrast enhancement

## 1. File properties
- Image is 367 x 990, 3 channels, uint8.
- Max channel differences: |B-G| = 24, |G-R| = 48, but the mean differences are only 5.2 and 3.04,
  so the large gaps come from a small number of isolated pixels. Channel means are 94.5 (B), 89.4 (G),
  87.8 (R): a slight blue tint, with the same structure in all three (Fig. T1_00).
- No single channel shows the characters better than the others, so the standard grayscale conversion
  is justified and loses no meaningful information.
- Grayscale range 41-246, mean 89.6, std 23.0.

## 2. Original histogram (Fig. T1_01)
- Range is 41-246, but most pixels sit roughly between 60 and 130, mainly 70-100. Much of 0-255 is unused,
  so global contrast is low.
- The histogram is a single broad hump with no separate character peak, so the character and
  background intensities overlap. This suggests thresholding (Task 4) will be hard.
- The histogram is a comb: many intensity values have zero pixels. Hypothesis: the image was scaled or
  processed before it reached us.

## 3. Summary of results

| Method                 | min | max | mean  | std  |
|------------------------|-----|-----|-------|------|
| Original               | 41  | 246 | 89.6  | 23.0 |
| Stretch: min/max       | 0   | 255 | 60.5  | 28.6 |
| Stretch: percentile    | 0   | 255 | 72.8  | 50.9 |
| Histogram equalization | 0   | 255 | 132.8 | 71.4 |
| CLAHE (2.0, 8x8)       | 24  | 251 | 96.0  | 37.4 |

Note: std is a global measure. It counts speckle contrast as much as character contrast, so it
does not rank the methods by usefulness.

## 4. Min/max stretching (Fig. T1_02)
- Scale factor 255/(246-41) = 1.24: only ~24% more spread. Std rose 23.0 -> 28.6, consistent with this.
- The image gets darker, not just higher-contrast: subtracting the low value (41) first moves the mean
  from 89.6 to ~60 (measured 60.5).
- The few bright pixels near 246 set the whole scale, so most pixels barely move.

## 5. Percentile stretching, 0.5-99.5 (Fig. T1_03)
- Limits 57 and 171, scale factor 255/(171-57) = 2.24. Much stronger contrast, std 23.0 -> 50.9.
- Clipping: 1.2% of pixels -> 0, 0.53% -> 255 (1.73% total, not the nominal 1%). The lower tail is
  more than double 0.5% because many pixels share the value 57 exactly, and all of them map to 0.
- Where the clipping falls (Fig. T1_08): the pixels forced to 255 lie on the character strokes
  (bright highlights on the rings), so some stroke detail is lost. The pixels forced to 0 are mostly
  scattered background gaps, plus a solid patch in the top-left corner (a dark region of the source photo).
- Characters become clearer, but the background texture is amplified as well.
- Both stretched histograms are combs with gaps: stretching moves values apart but cannot create
  the in-between values.

## 6. Histogram equalization (Fig. T1_04)
- Own implementation (cumulative histogram -> 256-entry lookup table). Max difference vs cv2.equalizeHist = 0,
  so the outputs are identical for this image.
- Histogram now spans the full 0-255 range, std 71.4 (a perfectly uniform spread would give
  255/sqrt(12) = 73.6), but it is not flat: all pixels sharing an input value must share an output value,
  so the large peaks cannot be split and remain as spikes.
- Characters are much brighter, but the speckle is strongly amplified too (mean 132.8). Equalization
  cannot tell character from texture. Global contrast is not the same as foreground/background separation.
- The dark top-left patch is exaggerated (the darkest values are pushed to 0).

## 7. CLAHE (Fig. T1_05, sweep in Fig. T1_07)
- Library function (OpenCV), acknowledged as such in the report. Equalizes per tile, with each tile's
  histogram clipped at clipLimit to cap amplification.
- At clipLimit 2.0, 8x8 tiles: min 24, max 251, std 37.4, mean 96.0. It uses less of the range than the
  other methods, and amplifies the background much less than global equalization.
- clipLimit sweep (1.0 / 2.0 / 8.0): speckle goes from soft to harsh as the limit rises. This is the
  larger effect.
- Tile sweep (2x2 / 16x16 at clip 2.0): smaller effect than clipLimit; 2x2 looks close to a mild
  global result, 16x16 slightly more mottled.
- 8.0 with 16x16 is the noisiest panel; the two effects compound.

## 8. Decision
- Percentile stretch and CLAHE (2.0, 8x8) were the two closest candidates. The choice was deferred to Task 4, to be based on which gives the cleaner binary image, not on
  which looks most contrast-enhanced.
- Closed in the Task 4 follow-up (see "Task 4 follow-up checks" below, Fig. T4_07): **no contrast enhancement is used before binarization.**
  The percentile stretch keeps the order of the pixel values, so Otsu's threshold just moves with it (107 -> 112) and the binary is
  practically unchanged (219 px, 0.18%). Equalization and CLAHE both give a worse binary. Task 1 is therefore an analysis and display
  step: it explains why the image is hard to threshold (overlapping character/background intensities), but none of the methods fixes that.
- Implementation note for the report: histogram, stretching and equalization are our own code (equalization
  verified against OpenCV); CLAHE is a library call.

# Task 2 observations: averaging filter

## 1. 5x5 averaging result (Figs. T2_01-T2_02)
- The 5x5 box filter reduces the visible grain, but it also softens the character strokes and their boundaries.
  The loss of edge detail is stronger than the reduction in background variation: background std falls
  10.79 -> 8.57 (~21%), while edge strength falls 7.09 -> 3.90 (~45%).
- This is therefore not independent removal of high-frequency noise. The filter is averaging away part of
  the character structure at the same time as the grain.
- Own box-filter implementation matches `cv2.blur` exactly for the 5x5 case (max difference = 0).

## 2. Filter-size sweep (Fig. T2_03)

| Filter size | bg std | edge strength |
|-------------|--------|---------------|
| Original    | 10.79  | 7.09          |
| 3x3         | 9.56   | 5.19          |
| 5x5         | 8.57   | 3.90          |
| 9x9         | 7.22   | 2.94          |
| 15x15       | 5.69   | 2.06          |
| 25x25       | 4.28   | 1.24          |

- Small windows have limited effect on the grain: even 3x3 only lowers background std from 10.79 to 9.56.
  This suggests the grain is spatially correlated over several neighbouring pixels rather than being
  isolated pixel-to-pixel noise. Averaging a small neighbourhood therefore combines similar fluctuations
  instead of cancelling them strongly.
- Increasing the window continues to suppress the background variation, but edge strength drops rapidly.
  The characters remain readable through about 9x9; by 15x15 the strokes are visibly breaking down and
  neighbouring features begin to merge. The 25x25 result is clearly over-smoothed.
- The useful range is therefore set by preservation of character shape, not by the minimum achievable
  background standard deviation.

## 3. Box vs Gaussian vs median (Fig. T2_05)

| Method      | bg std | edge strength |
|-------------|--------|---------------|
| Box 5x5     | 8.57   | 3.90          |
| Gaussian 5x5| 9.27   | 4.79          |
| Median 5x5  | 8.88   | 4.07          |
| Box 9x9     | 7.22   | 2.94          |
| Gaussian 9x9| 8.30   | 3.66          |
| Median 9x9  | 7.52   | 3.06          |

- All three filters show the same basic trade-off on this image: stronger smoothing lowers the background
  variation but also weakens the character edges. None gives a large separation between noise removal and
  stroke preservation.
- Gaussian filtering preserves somewhat more edge strength because the centre pixels receive higher weight,
  but correspondingly removes less of the background variation. The box filter smooths more aggressively
  because every pixel in the window has equal weight.
- Median filtering is normally advantageous for isolated impulse/salt-and-pepper noise, because an extreme
  pixel can be rejected without averaging it into its neighbours. Here the grain is spatially correlated
  rather than isolated, so neighbouring grain values also enter the median and the advantage is small.
- This explains why box, Gaussian and median look broadly similar here: the dominant disturbance exists over
  multi-pixel regions, while the character strokes themselves also occupy that spatial scale. A local filter
  therefore has difficulty suppressing one without affecting the other.

## 4. Metrics and decision
- A noise-reduction/edge-loss ratio can keep improving as the kernel grows: relative to the original,
  `(10.79 - bg std) / (7.09 - edge strength)` rises from about 0.65 at 3x3 to 1.11 at 25x25.
  Taken alone, that ratio would misleadingly favour the largest, most destructive filters.
- The reason is that the metric rewards every further reduction in background variation even after the
  character strokes have become too blurred to be useful. Once readability is lost, additional smoothing
  has no practical value for the later recognition/segmentation tasks.
- The filter choice must therefore be made primarily from the visual criterion: suppress enough grain while
  keeping the character shapes intact. On this image, about 9x9 is the upper end of the useful range; 15x15
  and 25x25 fail that criterion despite their better noise numbers.


## Task 3: Sub-image containing HD44780A00

### Work done
- Cropped a rectangular ROI around the `HD44780A00` line from the full image. Final ROI: rows 205-340, cols 45-955, sub-image shape 135 x 910.
- Two sub-images kept for later tasks: one cropped from the original grayscale image, and one cropped from the 5x5 averaged image.
- The averaged image was smoothed on the full image first, then cropped. Smoothing a crop directly would mirror-pad its borders, which can create artifacts right next to the characters.
- Both crops saved as PNG (lossless) to `data/processed/`. Reloading the saved original crop gave an array identical to the in-memory crop (`True`), so Tasks 4-6 start from exactly the same pixels.

### Observations
- The first ROI attempt (rows 205-330) removed `7M2` completely but left the bottom margin too thin. The strokes nearly touched the bottom border.
- Row-profile margin check on the first attempt: top 11, bottom 5, left 20, right 20 px. The row profile was still falling at the bottom edge instead of settling at background level, so the real clearance was even smaller than 5 px.
- Extending only the bottom edge to row 340 gave margins of top 10, bottom 14, left 20, right 21 px, and the row profile settled back to background level at the bottom.
- The top edge could not be moved up without letting `7M2` back into the crop, so the top margin is limited by the gap between the two lines. A comfortable margin was obtained by extending the other three sides instead.
- The margins are half-maximum estimates from the 5x5 averaged crop, so they are approximate (a few pixels), not exact.
- Column profile: it shows many more peaks than the 10 characters in `HD44780A00`, and there is no clear dip at each character boundary.
  - Reason 1: each character produces several peaks (for example, "H" has two vertical strokes).
  - Reason 2: the valleys inside characters such as "D", "0" and "A" are about as deep as the gaps between characters.
  - Reason 3: adjacent characters such as "44" and "00" have little visible gap.
- The 5x5 averaged crop looks visibly smoother than the original crop, with the ring-shaped grain suppressed, while the characters stay readable.

### Learned Lessons
- Check the margin objectively with row/column profiles instead of judging by eye. The visual check alone suggested the margins were fine, while the profile showed the bottom was too tight.
- Both the original and averaged crops are carried into Task 4 so we can test whether smoothing before thresholding helps.

### Figures for the report
- `T3_01_roi_and_subimages.png`: ROI drawn on the full image, plus both crops (use the re-saved version with the bottom edge at row 340)
- `T3_02_profiles.png`: row and column profiles with the half-maximum threshold and detected extents
- The printed margins line and the ROI bounds / saved-file check line

## Task 4: Binary image

### Work Done
- Compared the histograms of the original crop and the 5x5 averaged crop.
- Implemented Otsu's threshold from the cumulative histogram and cross-checked it against `cv2.threshold` (OpenCV, Otsu flag). Both gave t=107 on both crops.
- Checked background uniformity with a 3x10 block grid, measured blob sizes with connected components, removed white specks below 500 px, and swept the threshold from 80 to 140.
- Final binary image: 5x5 averaged crop, Otsu t=107, specks (white blobs < 500 px) removed. Saved as `data/processed/T4_binary_otsu107.png` (lossless). Shape 135 x 910, 35.3% white pixels. The reloaded file is identical to the in-memory array.

### Observations
- Histograms: the original crop has a spiky comb shape (the original uses only some grey levels); the averaged crop fills the gaps. Both have mean 100.9 (averaging redistributes brightness without changing it). Std drops only from 27.7 to 25.7.
- The averaged histogram is not bimodal: one main hump around 78 (background) and a shoulder from about 100 to 150 (strokes). Background and stroke brightness overlap heavily, so any single threshold misclassifies some pixels.
- Otsu t=107 sits at the foot of the shoulder. Both crops give the same t, with 35.9% and 36.0% white pixels.
- Original crop binary: characters recognisable, but with small holes in strokes and white specks in the background. Averaged crop binary: much cleaner, strokes solid and connected, outlines slightly wavy.
- Background uniformity: block-wise background level (10th percentile) ranged from 68 to 78 (spread 10), against a gap of 29-39 grey levels to t=107. No strong spatial pattern (mild drift from about 74 on the left to about 70 on the right). A single global threshold is adequate, so adaptive thresholding was not needed.
- Blob areas: white blobs show a clear cliff between 7 large blobs (>= 3,026 px) and 35 specks (<= 128 px). Any cutoff from about 130 to 3,000 px removes the same specks, so the clean-up is not sensitive to the exact value (500 used).
- No small black holes inside strokes were found (smallest black blob 623 px, a genuine counter), so no hole filling was applied. The cleaned image still has 11 black blobs: 2 background pieces (46,971 and 11,034 px) plus 9 genuine counters (D, 4, 4, 8 x2, 0 x3, A).
- The D4 blob (left 106, width 174) spans the full crop height (rows 0-135), touching top and bottom, and splits the background into a left and a right piece.
- 7 white blobs for 10 characters: three pairs are merged. Widths show it: singles are 79-88 px wide, pairs are 174-175 px.

| Blob | Contents | Width |
|---|---|---|
| 1 | H | 88 |
| 2 | D + 4 (merged) | 174 |
| 3 | 4 | 82 |
| 4 | 7 | 79 |
| 5 | 8 + 0 (merged) | 175 |
| 6 | A | 83 |
| 7 | 0 + 0 (merged) | 175 |

- Threshold sweep (t = 80 to 140, step 5): the number of large white blobs rises from 1 (t=80) to 9 (t=120), never reaching 10, then jumps to 16 at t=125 as strokes fragment. The specks count is U-shaped: many at low t (bright grain turns white, 89 at t=90), a minimum of 7 at t=120, and many at high t (strokes crumble, 105 at t=140). At t=130 the strokes of most characters are visibly broken into pieces.

### Learned Lessons
- No single threshold separates all 10 characters. Raising t thins the bridges between merged characters but starts breaking strokes at about the same t, so thresholding alone cannot split the pairs. A dedicated splitting step is needed in Task 6.
- Smoothing before thresholding helped: the averaged crop gave a cleaner binary image than the original crop at the same t.
- Measuring the blobs before cleaning (instead of applying a standard hole-fill or opening) showed that the only junk was small white specks. Filling holes would have destroyed the real counters.
- Fixed a divide-by-zero RuntimeWarning in the Otsu code by dividing only where `denom > 0`. The thresholds were unaffected.
- Final binary (Otsu t=107, averaged crop, specks removed) is carried into Task 5.

### Figures for the report
- `T4_00_crop_histograms.png`: histograms of the two crops with stats
- `T4_01_otsu.png`: Otsu binary of both crops with the threshold marked on each histogram
- `T4_02_background_levels.png`: block-wise background level heatmap
- `T4_03_blob_areas.png`: white and black blob areas (cliff plot)
- `T4_04_cleaned_blobs.png`: coloured, numbered blobs showing the 3 merged pairs, with its table
- `T4_05_threshold_sweep_counts.png` and `T4_06_threshold_sweep_images.png`: threshold sensitivity
- The printed lines: Otsu thresholds (ours vs cv2), saved-file check, and the bounding-box check
## Task 4 follow-up checks

Run after Tasks 5-6 and 7-2 existed. Neither check changes `data/processed/T4_binary_otsu107.png` or `T3_sub_smooth5.png`:
Yueyao Si's Task 5-6 code reads both by name and stores their SHA-256 hashes, and the files are still byte-identical to those hashes.

### 1. Contrast enhancement before binarization (closes the Task 1 decision)

Each Task 1 result was put through the same Task 4 steps (5x5 average on the full image, ROI crop, Otsu, specks < 500 px removed).

| Enhancement | Otsu t | Specks | White blobs | Pixels differing from final |
|---|---|---|---|---|
| None (final) | 107 | 35 | 7 | 0 |
| Percentile stretch | 112 | 35 | 7 | 219 (0.18%) |
| Histogram equalization | 154 | 87 | 3 | 23,317 (18.98%) |
| CLAHE (2.0, 8x8) | 117 | 54 | 7 | 2,873 (2.34%) |

- Percentile stretch: t moves from 107 to 112, which is exactly 107 mapped through the stretch. A monotonic global mapping keeps the
  order of the pixel values, so a single threshold splits them the same way before and after. Only the clipped tails and rounding differ.
- Equalization: the binary falls apart. The crowded background values are spread over a wide range, and the slightly darker left part
  of the image is pushed into the stroke range.
- CLAHE: still 7 blobs, but more specks and thicker strokes. Local equalization amplifies the grain as well as the characters.
- Decision: no enhancement before binarization. Contrast enhancement helps a human viewer, not the threshold.

### 2. Characters touching the crop border (answers Yueyao Si's question on the Task 3 margin)

- Task 6 flags the D (ID 2) and the second 4 (ID 4) as touching the ROI border, although the Task 3 profile gave top/bottom margins of 10/14 px.
- Row widths show these are thin attachments, not clipped characters: the D4 blob is 4-5 px wide in its top 7 rows and bottom 2 rows,
  and the second 4 has a 13 px grain cluster on the top row joined through a 3 px neck. Strokes are about 25 px wide.
  They are bright grain in the gap between the two text lines, joined to the strokes by thresholding.
- So the ROI does not need to change. Moving the top edge up is not possible anyway without letting `7M2` back in.

### 3. Morphological opening to remove the attachments (Fig. T4_08)

| Ellipse | White blobs | Touching top/bottom | Black blobs | Foreground kept |
|---|---|---|---|---|
| 3x3 | 7 | 2 | 11 | 99.8% |
| 5x5 | 7 | 1 | 10 | 99.3% |
| 7x7 | 7 | 0 | 10 | 99.1% |
| 9x9 | 8 | 0 | 9 | 98.5% |
| 11x11 | 8 | 0 | 7 | 97.5% |

- 7x7 is the smallest element that removes every border contact while keeping all characters and all 9 counters
  (black blobs 11 -> 10 only because the D4 blob no longer cuts the background in two).
- 9x9 cuts open the loop of the 0 after the 8, and separates D from 4 only by eroding the strokes too, so it is not a usable splitter.
- Downstream check, on a separate copy of the repository (nothing committed to the other branches): the 7x7-opened binary through
  `src/member_b.py` (member-b/tasks-5-6), then Yitian You's chip inference with the frozen models (member-d/task7-2).

| Input to Task 6 | Segments | Border contacts | MLP on chip | SVM on chip |
|---|---|---|---|---|
| Final binary (as committed) | 10 | IDs 2, 4 | HD44780A00 (10/10) | HD4A780A00 (9/10) |
| 7x7-opened binary | 10 | none | HD44780A00 (10/10) | HDAA780A00 (8/10) |

- The first row reproduces Yitian You's committed results, so the check is like for like.
- The spur on the second 4 was **not** the cause of the SVM's 4 -> A error: removing it makes the SVM read both 4s as A.
  The more likely cause is the font, whose 4 has a closed, pointed top much like an A. This is a point for the Task 7-3 discussion
  (Yitian You), not a Task 4 problem.
- Decision: opening not adopted. It is cosmetic for Task 6 (each character is padded with background anyway) and does not help recognition.

### Learned Lessons
- A visually plausible explanation (spur -> misclassification) failed when tested end to end. Checking the downstream effect
  before changing a shared handoff file avoided invalidating Tasks 5-7 for no gain.
- Judge preprocessing by its effect on the task (here, the binary image), not by how much it improves the look of the image.

### Figures for the report
- `T4_07_enhancement_before_binarization.png`: the four Task 1 options carried through the Task 4 pipeline
- `T4_08_opening_sweep.png`: final binary vs 5x5 / 7x7 / 9x9 openings

## Flowcharts (Tasks 1-4)

Rendered in `report_figs/flowcharts/` (sources `*.dot`, render with `dot -Tpng`).

## External libraries used in Tasks 1-4 (for the report's acknowledgements)

| Library | Used for | Own implementation alongside? |
|---|---|---|
| OpenCV | image I/O, grayscale conversion, CLAHE, Gaussian and median blur (comparison only), connected components, morphological opening (follow-up only) | Histogram, stretching, equalization, box filter and Otsu are our own code; equalization, box filter and Otsu are checked against `cv2.equalizeHist`, `cv2.blur` and `cv2.threshold` (max difference 0 / same t) |
| NumPy | array operations, percentiles, cumulative sums | - |
| Matplotlib | all figures | - |
