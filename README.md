# PHYTO-SAFE

**How many active cases does a toxicology team gain or lose when it moves a limited number of checks between compounds?**

[Arabic guide](docs/README_AR.md) · [Methods](docs/METHODS.md) · [Reproduction guide](docs/REPRODUCE.md) · [Aggregate results](results/) · [Code license](LICENSE)

PHYTO-SAFE allocates a fixed first-pass review budget across compound groups. It records both newly detected cases and detections lost through shorter reviews. This repository contains the Python implementation, aggregate benchmark results and tests for the allocation rule.

> **Research scope.** An active case has at least one positive assay record. A positive assay does not establish human toxicity. These experiments cannot determine whether a herbal product is safe or guide clinical decisions.

## One more detection, 51 different decisions

On Tox21, PHYTO-SAFE detected **500 of 621** active cases. A flexible neural network detected **499**. The totals differ by one, but PHYTO-SAFE alone found 26 and the network alone found 25. The recovery difference was 0.16 percentage points (pointwise 95% interval −2.05 to 2.53, Holm-adjusted p = 1.00). The comparison does not establish superiority.

![Tox21 cases found by only one policy. Bars on the left show comparator-only detections. Bars on the right show PHYTO-SAFE-only detections.](figures/Fig3_pairs.svg)

[All 80 paired comparisons](results/paired_audit.csv) · [Tox21 intervals and adjusted p values](results/T21_effects.csv)

## Run the public checks

Python 3.12 was used for the numerical replay. From the repository root, run the following in a terminal.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-replay.txt
python run.py
python run.py --figures
```

On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` for activation. The default command checks the public files and runs ten tests, including 150 exhaustive optimisation comparisons. The figures command draws all four figures in a new directory under `runs/`. Neither command downloads chemical data.

**What can I reproduce?** Public checks validate the reported arithmetic and the algorithm on synthetic inputs. Recomputing bootstrap results needs locally authorised inputs. See [replay and full reconstruction](docs/REPRODUCE.md) for both paths.

## What changes when the order stays fixed?

Each case starts with three records. The following comparison keeps the pooled ranking unchanged, so the counts reflect review depth alone.

| Panel | Complete cases | Active | Uniform hits | Gained | Lost | PHYTO-SAFE hits |
|:--|--:|--:|--:|--:|--:|--:|
| Tox21 | 2,889 | 621 | 486 | 17 | 3 | **500** |
| ToxCast ATG | 3,203 | 1,727 | 1,502 | 20 | 9 | **1,513** |
| Botanical holdout | 655 | 142 | 105 | 5 | 3 | **107** |
| SIDER | 347 | 326 | 303 | 1 | 1 | **303** |

[Source counts](results/bounds.csv) · [Comparisons across panels](figures/Fig2_effects.svg) · [Sensitivity analysis](figures/Fig4_sensitivity.svg)

The botanical holdout is a Tox21 subset. ATG shares chemical identities with Tox21. Do not sum the rows. A separate fixed three-assay panel recovered 112 active botanical cases, exceeding the 107 recovered by PHYTO-SAFE. In SIDER, activity means a recorded adverse-reaction category.

## How it works

![Scaffold-separated model fitting, ranking, cost and gain estimation, exchange and audit](figures/Fig1_method.svg)

1. Rank records using pooled probabilities from four calibrated models.
2. Keep the first two checks for every case. Compare the estimated cost of dropping a third record against the gain from extending another review.
3. Shorten at most 15% of reviews per batch. A case can receive up to six checks in total.
4. Reveal the archived calls and count both gains and losses. Repeat allocation in each scaffold bootstrap draw.

With a fixed within-case order, shortening D reviews and extending R others bounds the change in detections between −D and R. This is a worst-case count bound. It gives no guarantee about the clinical importance of a missed signal.

## Project map

| Path | Contents |
|---|---|
| [run.py](run.py) | Entry point for public checks, plots, local replay and full fitting |
| [src/exchange.py](src/exchange.py) | Allocation, disagreement adjustment and weighted bootstrap |
| [src/stats2.py](src/stats2.py) | Paired comparisons, Holm adjustment and sensitivity runs |
| [src/audit_cases.py](src/audit_cases.py) | Retrospective bounds and paired counts |
| [audit/](audit/) | Aggregate cohort summaries, split counts and source checksums |
| [results/](results/) | 21 reference CSVs, including an exploratory ClinTox analysis |
| [tests/](tests/) | Allocation, budget, inference and consistency tests |

## Reuse and citation

The original code is available under the [MIT License](LICENSE). Third-party data remain subject to the providers’ terms. No raw datasets, row-level decisions, model weights, manuscript files or derived prediction caches are distributed here.

For software attribution, cite **PHYTO-SAFE 2.0** and the exact Git commit used in your work. See [CITATION.cff](CITATION.cff). For changes, read [CONTRIBUTING.md](CONTRIBUTING.md).
