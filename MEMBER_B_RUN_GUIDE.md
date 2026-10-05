# Member B: Tasks 5-6 run guide and handoff

## Setup and run

Tested on macOS arm64 with Python 3.12. The command-line implementation and the
five notebook code cells ran successfully. No classifier or training dataset is
needed for Tasks 5-6. The notebook has saved outputs for review.

From the repository root:

```bash
python3.12 -m venv venv_member_b
source venv_member_b/bin/activate
python -m pip install -r requirements_member_b.txt
python src/member_b.py
```

For interactive use, install `ipykernel` in that environment and select its Python
interpreter as the kernel for `notebooks/tasks_5_6.ipynb` in VS Code. Alternatively,
install `jupyterlab` there and run `python -m jupyterlab`. Restart the kernel and
Run All. Open the notebook from the root or `notebooks/` directory.

The local verification environment was separate from the Git repository; do not
commit a virtual environment. This dependency file covers Member B only and has
not replaced the team's shared environment file.

## Inputs from A

- `data/processed/T4_binary_otsu107.png`: aligned uint8 binary, 135 x 910,
  white foreground (255), black background (0).
- `data/processed/T3_sub_smooth5.png`: aligned uint8 grayscale.

If either is missing, run Member A's notebook first. B does not change A's notebook
or outputs. The output metadata records SHA-256 hashes of the two input files.

## Outputs to C and D

Read **`data/processed/task6/index.csv`**, rather than guessing from directory order.
There are ten rows, in left-to-right reading order.

- `char_01_binary.png` through `char_10_binary.png`: lossless uint8, white character
  on black; tight foreground bounding box plus eight black pixels on every side.
- `char_XX_gray_foreground.png`: same geometry; source grayscale intensities on
  assigned foreground pixels, zero elsewhere. These are **masked foreground**
  images, not untouched grayscale context crops.
- Width and height vary; no resizing, inversion, scaling or classifier-specific
  normalization has been applied.
- `index`, `x`, `y`, `width`, `height`, `area`, `padding`, `connected_components`,
  `touches_roi_border`, and image paths document each segment. Coordinates are
  zero-based within the Task 3 ROI; add (45, 205) for full-image x/y coordinates.
- `reference_character` is the supplied text for human checking. It is not a
  prediction and must not be used as the classifier's output or training label
  for the microchip image.
- `labels.png`: uint8, background 0 and segment IDs 1-10. It appears nearly black
  in an ordinary viewer; use `T6_02_labelled_characters.png` for display.
- `metadata.json`: source hashes, assumptions, seam paths, geometry and versions.
- `validation.json`: counts, foreground preservation, connectivity and border flags.
- `sensitivity.csv`: seam-band sweep and midpoint baseline diagnostics.

C and D must agree on the same training/test split and separately validate the
polarity, resizing/padding and intensity transformations required by their models.
The chip image is for inference, not training. Saved reference text is only for
checking the resulting predictions.

## Algorithm flow

```text
Task 4 binary -> validate values and alignment
              -> own 3x3 erosion -> foreground minus erosion -> Task 5 outlines
              -> 8-connected components -> sort by x -> estimate single width
              -> keep singles / split pairs with constrained dynamic-programming seam
              -> exclusive pixel ownership check -> IDs 1-10
              -> tight crops + padding -> PNGs + index -> C and D input conversion
```

`src/member_b.py` contains the implementation. NumPy is used for array operations;
OpenCV supplies connected-component labeling, contour tracing, image I/O and an
independent erosion check in the notebook. Outline erosion, width-based grouping,
seam optimization and mask partitioning are explicit project code. Cite these
libraries when preparing the report.

## Review and limitations

The reference text is HD44780A00, but the algorithm does not read it when choosing
splits. It assumes approximately equal character widths, an adequate number of
single components to estimate width, and no component containing more than two
characters. It is a baseline for this provided line, not a general OCR segmenter.

IDs 2 (D) and 4 (the second 4) contain foreground on the ROI edge. Padding adds
background, not missing source pixels. The 00 bridge remains inherently ambiguous;
review the gallery and seam figures before model integration. Ten components and
pixel conservation do not establish ground-truth segmentation accuracy.

Changes are local only. Command-line `git pull` could not authenticate against the
private repository during this session. Before sharing, use GitHub Desktop to
fetch/pull, review these new files, and resolve any overlapping changes. No commit,
push or message to another group member was made.

The assignment permits LLM use for report language editing and requires group-owned
ideas, analysis and reasoning. This AI-assisted draft must be reviewed by the group
and used only within the course's allowed scope; it is not a ready-to-submit report.
