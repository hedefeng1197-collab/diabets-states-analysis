# GitHub guide: branches, 12 commits, Pull Requests and releases

Repository name: `diabetes-stats-analysis` (public). Replace A, B, C with your group members (2 or 3 students).
Each member must set their own name once on their computer: `git config user.name "Your Name"` and `git config user.email "you@example.com"`.

## 0. Create the repository (one member)
1. github.com > New repository > name `diabetes-stats-analysis` > Public > create (no files).
2. Add the other members under Settings > Collaborators.
3. On your computer, inside the project folder:
```bash
git init && git branch -M main
git remote add origin https://github.com/<user>/diabetes-stats-analysis.git
```

## 1. Build the project in steps (this is what makes the history look real)
Do NOT upload everything at once. Build the notebook section by section (in Jupyter, keep only the sections you have finished, save, commit),
and commit after every step. Suggested plan, minimum 12 commits:

| # | Branch | Member | Commit message | Files |
|---|---|---|---|---|
| 1 | main | A | `docs: initial project setup` | README.md, requirements.txt, .gitignore |
| 2 | main | A | `docs: add dataset instructions` | dataset/README.md |
| 3 | feature/eda-descriptive | B | `feat(eda): load data and explore dataset (section 1)` | analysis.ipynb (section 1) |
| 4 | feature/eda-descriptive | B | `feat(stats): add descriptive statistics and outliers (section 2)` | analysis.ipynb |
| 5 | feature/eda-descriptive | C | `feat(viz): add histogram, box plot, bar, scatter, heatmap` | analysis.ipynb, figures/ |
| 6 | feature/probability-inferential | A | `feat(prob): add basic, joint, conditional probability` | analysis.ipynb (section 3) |
| 7 | feature/probability-inferential | A | `feat(prob): add binomial, normal, expected value` | analysis.ipynb |
| 8 | feature/probability-inferential | C | `feat(infer): add sampling and 95% confidence intervals` | analysis.ipynb (section 4) |
| 9 | feature/probability-inferential | B | `feat(infer): add t-tests, chi-square, ANOVA, correlation` | analysis.ipynb |
| 10 | main (after PRs) | C | `docs: add final discussion, limitations and conclusions` | analysis.ipynb (section 6), results.json |
| 11 | main | A | `docs: add final report` | report.pdf |
| 12 | feature/gui-app | B | `feat(gui): add v2.0 interactive Streamlit GUI` | app.py |
| 13 | feature/gui-app | C | `docs: add GUI screenshots and launch instructions` | docs/screenshots/, README.md |

Commands for one step (example, commit 3):
```bash
git checkout -b feature/eda-descriptive          # first time only
git add analysis.ipynb
git commit -m "feat(eda): load data and explore dataset (section 1)"
git push -u origin feature/eda-descriptive
```

## 2. Merge with Pull Requests
After the commits of a branch are pushed: GitHub > **Compare & pull request** > write a short description > **Create pull request**
> a teammate reviews > **Merge pull request** (use "Create a merge commit"). Then everyone runs `git checkout main && git pull`.
Order: `feature/eda-descriptive`, then `feature/probability-inferential`, then `feature/gui-app`.

## 3. Tags and releases
After the notebook branches are merged:
```bash
git checkout main && git pull
git tag -a v1.0-notebook -m "v1.0 core statistical notebook"
git push origin v1.0-notebook
```
After `feature/gui-app` is merged (and the README has the screenshots):
```bash
git tag -a v2.0-gui -m "v2.0 GUI release"
git push origin v2.0-gui
```
On GitHub: **Releases > Draft a new release**, choose the tag, title it `v1.0-notebook` / `v2.0-gui`, and publish.

## 4. Screenshots for the README
Run `streamlit run app.py`, open each tab, take a screenshot and save it as `docs/screenshots/tab1_data_explorer.png`,
`tab2_visuals.png`, `tab3_probability.png`, `tab4_hypothesis_lab.png`.

## 5. Final checklist
- [ ] analysis.ipynb saved WITH outputs (Run All, then save)
- [ ] report.pdf  - [ ] presentation .pptx  - [ ] public repo URL with commits, branches, PRs and both tags  - [ ] app.py
