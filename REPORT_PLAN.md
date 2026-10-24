# Report writing plan (Group 22)

Source: `ME5411_Project_AY2627.pdf`, plus the current state of this repo.

## Hard requirements from the brief

| Item | Requirement |
|------|-------------|
| Deadline | **2026-11-20, 23:59 SGT**, upload `Group 22.zip` (report + code) to Canvas > Project |
| Format | 11-pt Arial, single line spacing, **max 50 pages**, typical 30-40 |
| Must contain | (i) title page with all names **and student numbers**, (ii) introduction, (iii) algorithm descriptions **with flow charts**, (iv) screen captures of intermediate results at each stage, (v) discussion and conclusion (rationale, investigations, lessons learned) |
| Also | step-by-step "how to run the code" guide inside the report; all external libraries/code acknowledged and referenced |
| LLM use | language editing only; ideas, analysis and reasoning must be the group's own |
| Marking | one shared mark: correctness, robustness, depth of investigation, report clarity |

Gaps to close first:
- `README.md` still has `<student number>` placeholders. Everyone sends theirs to Mukul.
- No flowchart yet for 7-1/7-2/7-3 as a combined pipeline. T1-T6, T7_1 and T7_2 exist in `report_figs/flowcharts/`. 7-3 only needs a small comparison-procedure diagram, or none.
- The brief calls the image `charact2.bmp`; we use `Test_Image_2026.bmp`. State the file name once in the intro.

## Page budget (target about 38 pages, hard cap 50)

| # | Section | Owner | Pages | Source material |
|---|---------|-------|-------|-----------------|
| 0 | Title page, abstract, contents | Mukul | 1.5 | README table |
| 1 | Introduction: problem, image, pipeline overview, group split | Mukul | 1.5 | brief, README |
| 2 | Task 1 contrast enhancement | Mukul | 3 | `observations.md` §Task 1, T1_00-T1_08 |
| 3 | Task 2 averaging filters | Mukul | 3 | `observations.md` §Task 2, T2_01-T2_05 |
| 4 | Task 3 sub-image | Mukul | 1.5 | T3_01-T3_02 |
| 5 | Task 4 binarisation | Mukul | 3.5 | T4_00-T4_08 (threshold sweep, opening, specks) |
| 6 | Task 5 outlines | Yueyao | 2.5 | `observations_member_b.md`, T5_01-T5_02 |
| 7 | Task 6 segmentation and labelling | Yueyao | 4 | T6_01-T6_04 (pair splitting, seam sensitivity) |
| 8 | Task 7 setup: dataset, shared 75/25 split, preprocessing study (padding/resizing, as the brief asks) | Yan (lead), Yitian | 2.5 | `make_split.py`, T7_00, T7_1_01-03 |
| 9 | Subtask 7-1 CNN: architecture, training, sensitivity, seeds | Yan | 5 | `observations_task7_cnn.md`, T7_1_04-10 |
| 10 | Subtask 7-2 MLP + SVM/HOG: features, models, hyperparameters, sensitivity | Yitian | 5 | `results/experiments`, `selection_summary.csv`, T7_2_01-05, T7_2_SVM_01 |
| 11 | Subtask 7-3 comparison: accuracy, speed, size, chip result, explanation | Mukul (numbers), Yan + Yitian (explanation) | 3.5 | `results/task7_3_comparison`, T7_3_01-02 |
| 12 | Overall discussion, conclusions, lessons learned | All, Mukul assembles | 2 | each member's "Learned Lessons" |
| 13 | How to run the code (step by step) | Mukul, each owner checks their row | 2 | README "How to run" + run guides |
| 14 | References and acknowledgements (OpenCV, NumPy, scikit-learn, PyTorch, etc.) | Mukul collects | 1 | `observations.md` §External libraries |
| | **Total** | | **about 43** | trim figures to reach 38 if needed |

Splitting Task 7 into dataset/setup, then one section per subtask, then a comparison keeps each member's work in one place and still lets the reader follow the story.

## Per-member checklist

Everyone, for their own sections:
1. Write from your `observations*.md`. Turn notes into prose: what was done, why this method, what the intermediate result looks like, what failed, what you learned.
2. Use only figures already named `T<task>_NN_*` in `report_figs/`. Each needs a numbered caption and must be cited in the text. Prefer 2-4 figures per page-pair.
3. Include a "Rationale and alternatives" paragraph. The brief grades the reasoning, not only the result.
4. Include one "Lessons learned" paragraph (3-5 sentences).
5. Verify every number against the committed result files. Copy them from the files, not from memory.

Mukul (Tasks 1-4, 7-3, assembly):
- Task 1: explain why the chosen enhancement was or was not kept (see "Decision" and the T4 follow-up on enhancement before binarisation).
- Task 4: the handoff hashes and Otsu t=107 are the central result. Mention that later stages depend on them.
- 7-3: the comparison table in the README is the backbone. Report the caveats honestly (below).
- Owns the master document, styles, caption numbering, page count, title page, final zip.

Yueyao (Tasks 5-6):
- Describe the contour method and hierarchy handling (T5_02), then the width-guided partition versus the midpoint baseline and band sensitivity (T6_04).
- State assumptions and remaining limits from "Assumptions and remaining work".
- Make clear that the 10 segmented characters are the Task 7 inference inputs.

Yan (7-1, shared Task 7 setup):
- Describe the development history, sensitivity study (one factor at a time), 5-seed final model, and efficiency numbers.
- Describe feature-map visualisation (T7_1_08) and what the net learned.
- Explain the seed-4 failure (D read as 0) in terms of dataset-versus-chip domain shift (T7_1_02, T7_1_03).

Yitian (7-2):
- Justify choosing MLP and SVM from the Part 2 methods, and why HOG for the SVM.
- Cover hyperparameter tuning (lr, width, depth, SVM C/gamma sweep) and the preprocessing study (gray32 vs bin32 vs pad32 vs res64).
- Explain the SVM's consistent 4-to-A error on the chip despite 99.7% test accuracy.

## Points the discussion must make (these earn depth marks)

1. **Test accuracy and chip accuracy disagree.** SVM is best on the test set (99.72%) but 0/5 on the chip; the MLP is 5/5 on the chip with 98.82% test accuracy; the CNN is 4/5. The reason is distribution shift between the dataset and the segmented chip characters (T7_1_02). This is the report's most interesting finding.
2. **Effectiveness versus efficiency.** MLP is fastest (0.0007 ms/image), CNN gains the most on GPU, SVM+HOG pays for feature extraction (0.076 of 0.142 ms).
3. **Fair-comparison statement.** All three trained on the same split, 5 seeds, one machine, CPU. Say that CNN CPU training is not bit-identical across machines.
4. **Preprocessing sensitivity (required by the brief):** padding versus plain resizing, binarisation versus grayscale, resolution 32 versus 64.
5. **Fig. 1 never used for training.** State this explicitly.
6. **Upstream error propagation:** Task 4 threshold, then Task 6 splits, then Task 7 chip inputs.

## Timeline (today is 2026-10-24)

| Date | Milestone |
|------|-----------|
| Oct 31 | Mukul sets up the Overleaf project (Arial, 11 pt, caption style, section files, empty headings that compile). Members get access. Student numbers collected. |
| Nov 3 | Page-count checkpoint: every member has pasted a rough first pass or figure placeholders into their file, so overruns show up early. |
| Nov 7 | First drafts of own sections (prose plus figures in place), pushed or shared. |
| Nov 11 | Cross-read: each member reads one other member's section for clarity and number consistency. |
| Nov 14 | Merge into one document. Write overall discussion, conclusion, run guide. Check page count (at most 50). |
| Nov 16 | Fresh-clone test: a member who did not write the code follows the run guide in a clean venv on the final zip. |
| Nov 18 | Proofread, check references, export PDF, build `Group 22.zip`. |
| Nov 19 | Upload (one day of slack). |

## Tooling suggestion

Write in one shared Overleaf project. The point is not simultaneous editing but one compile: a single preamble, one numbering of figures and tables, one bibliography, and a live page count against the 50-page cap.

- Mukul owns `main.tex` (preamble, title page, `\input{}` lines, bibliography) and the shared style (caption format, figure widths, label prefixes).
- Each member owns only their own files: `sec_task1_4.tex` (Mukul), `sec_task5_6.tex` (Yueyao), `sec_task7_1.tex` (Yan), `sec_task7_2.tex` (Yitian), `sec_task7_3.tex` (Mukul, with input from Yan and Yitian). Nobody edits another member's file or `main.tex`.
- Label prefixes avoid clashes: `fig:t5-...`, `tab:t7_2-...`, and so on.
- Font: compile with XeLaTeX or LuaLaTeX, `fontspec`, and upload `arial.ttf`, `arialbd.ttf`, `ariali.ttf`, `arialbi.ttf`. Set 11 pt and single spacing in the preamble. Arimo or Liberation Sans is a metric-compatible fallback but is not literally Arial.
- Figures go in an Overleaf `report_figs/` folder with the same file names as the repo. Re-sync from the repo when figures change.
- Fallback if some members prefer to work offline: they write in a copy of Mukul's template and send finished `.tex` files, with no preamble changes.
- Mukul exports the PDF from Overleaf for the final zip.

## Final zip contents (`Group 22.zip`)

- `Group_22_report.pdf`
- the repo folder: `src/`, `notebooks/`, `data/` (needed to run), `models/`, `results/`, `requirements.txt`, `README.md`
- check size on Canvas. If the dataset makes it too large, say in the run guide where to place `dataset_2026.zip`.
