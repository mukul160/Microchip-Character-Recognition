# How we work

## File ownership
Each notebook has one owner (see the table in README.md). Only edit your own notebook.
If you need a change in someone else's, message them or open an issue.

## Daily routine
1. `git pull` before you start.
2. Work in your own notebook.
3. Before committing a notebook: Restart -> Run All, and check nothing errors.
4. Commit small and often, with a message that says what changed
   (e.g. "Task 2: manual averaging filter, sizes 3-9").
5. `git push` when you finish a session.

## Shared files
`README.md`, `requirements.txt`, and `.gitignore` are shared. Pull first, keep edits small,
and push right away. If you install a new package, re-run `pip freeze > requirements.txt`
and mention it in the commit message.

## Report material
Figures go to `report_figs/` with names like `T2_03_avg_filter_sizes.png`
(task number first). Each person keeps their own observations file, so nobody edits
the same one.

## Communication
Where we discuss: WeChat