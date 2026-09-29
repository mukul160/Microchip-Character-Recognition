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
- Percentile stretch and CLAHE (2.0, 8x8) are the two closest candidates. Both are carried into
  Task 2. The final choice is made after Task 4, based on which gives the cleaner binary image, not on
  which looks most contrast-enhanced.
- Implementation note for the report: histogram, stretching and equalization are our own code (equalization
  verified against OpenCV); CLAHE is a library call.