# Is Your Model Risk ALARP?

Code, results and manuscript for the paper *Is Your Model Risk ALARP? Evaluating Prospective Safety-Critical Applications of Complex Models*. This work was supported by the Alan Turing Institute and the Health and Safety Executive.

Preprint: <https://doi.org/10.48550/arXiv.2507.10817>

## Overview

A model that informs a safety decision is a source of risk.

1. identify the hazards of a model as its incorrect outputs, and cost them at the point where they lead to decisions;
2. estimate the reliability of the model, with its uncertainty, from test results;
3. test the model to failure with adversarial methods;
4. use value of information analysis to decide when further verification stops being worth its cost.

The example asks when the manual evaluation of weld radiographs can be replaced by a classifier, or by a hybrid of the classifier and an inspector.

## The interactive app

<img width="1552" height="1040" alt="image" src="https://github.com/user-attachments/assets/d0a39c5a-afa6-4828-8dbd-ae54659300a2" />

Find vulnerabilities in a high scoring computer vision model using adversarial methods.

## What is in this repository

| Folder | Contents |
|---|---|
| [`paper/`](paper/) | The manuscript (`model_risk.tex`, `model_risk.pdf`), its figures and references |
| [`weld_classification/`](weld_classification/) | The analysis: training the classifier, the reliability model, the decision analysis, the adversarial tests, and the script that draws the figures. Its [README](weld_classification/README.md) explains each file and how to reproduce every number in the paper |
| [`weld_classification/counterfactual_explorer/`](weld_classification/counterfactual_explorer/) | An interactive window for attacking the classifier yourself (see below) |

The trained classifiers and all results are saved in the repository, so the decision analysis
and the figures can be re-run without training anything.

## Requirements

- [Julia](https://julialang.org) 1.13, with the packages at the versions in
  `weld_classification/Manifest.toml`:

  ```bash
  julia --project=weld_classification -e 'using Pkg; Pkg.instantiate()'
  ```

- R, for the figures only, with the packages `tidyverse`, `patchwork`, `ggthemes`, `sf` and `isoband`.
- The RIAWELC dataset of weld radiographs, which is not in this repository. Download it from
  <https://github.com/stefyste/RIAWELC> and unpack it into `data/RIAWELC/`. It is needed to
  train the classifier, to run the adversarial tests, and to run the explorer.

## Reproducing the results

Run every command from the repository root. The decision analysis writes every table and
number quoted in the paper to `weld_classification/paper_tables.md`:

```bash
julia --project=weld_classification weld_classification/model_reliability_probabilistic_costs.jl
```

The figures are drawn by:

```bash
Rscript weld_classification/plots_decision_analysis.R
```

Training the classifier (about 90 minutes for each of six runs) and the adversarial tests are
described in the [analysis README](weld_classification/README.md).

## Counterfactual explorer

A window in which you can change a radiograph by painting on it, by adding random noise, or
with the targeted attack used in the paper, and watch the classifier's output change. It
needs Python, [uv](https://docs.astral.sh/uv/), and the requirements above.

Set it up once:

```bash
uv venv weld_classification/counterfactual_explorer/.venv
```

```bash
uv pip install --python weld_classification/counterfactual_explorer/.venv/bin/python -r weld_classification/counterfactual_explorer/requirements.txt
```

Then start it:

```bash
weld_classification/counterfactual_explorer/.venv/bin/python weld_classification/counterfactual_explorer/explorer.py
```

Julia starts in the background, which takes about a minute. The
[explorer README](weld_classification/counterfactual_explorer/README.md) lists the controls.

## Citing

If you use this work, please cite the preprint:

> Di Francesco, D., Forest, A. and Sobey, A. *Is Your Model Risk ALARP? Evaluating
> Prospective Safety-Critical Applications of Complex Models*. arXiv:2507.10817.
> <https://doi.org/10.48550/arXiv.2507.10817>

## Acknowledgements

Domenic Di Francesco is supported by the Ecosystem Leadership Award under the EPSRC Grant
EP/X03870X/1, and The Alan Turing Institute. Some computations were performed using the
Baskerville Tier 2 HPC service.
