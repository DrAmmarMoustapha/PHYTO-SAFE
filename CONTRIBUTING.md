# Contributing to PHYTO-SAFE

For a reproducibility issue, report the operating system, Python version, command and failing check. Please omit individual chemical records, confidential datasets, credentials and local paths from public reports.

1. Create a branch for one change and describe the research question it addresses.
2. Run `python run.py` and `python run.py --figures`. Include a small synthetic regression test if the allocation or resampling rule changes.
3. Keep the four reference panels and frozen checksums intact for code-only revisions. A benchmark update needs a provenance note, regenerated aggregate tables and an explanation of changed counts.
4. Inspect the staged files before submitting. Exclude raw and derived records, private caches, model weights, manuscript drafts and execution logs.

A change to the score, budget, split or comparison family should be described as a new analysis. Report both gains and losses and avoid clinical claims from assay-only evidence.
