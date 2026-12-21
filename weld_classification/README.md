# Weld radiograph classification: analysis

Code for the example in the paper. Run every command from the repository root.

## Files

| File | Purpose |
|---|---|
| `train_classifier.jl` | Trains the classifier and writes its test set predictions |
| `summarise_classifier.jl` | Combines the test results of the five weld-grouped runs |
| `check_dataset.jl` | Counts the repeated images in the dataset |
| `adversarial_tests.jl` | Counterfactual search on 24 test images, and the counterfactual and saliency maps of one of them |
| `model_reliability_probabilistic_costs.jl` | Decision analysis, and every table and number quoted in the paper (`paper_tables.md`) |
| `plots_decision_analysis.R` | Every figure in the paper that shows results |
| `Project.toml`, `Manifest.toml` | Julia packages and their exact versions |
| `classifier/` | Outputs of the classifier runs, including the trained models |
| `adversarial/` | Outputs of `adversarial_tests.jl` |
| `counterfactual_explorer/` | A pygame window for changing a radiograph by hand, with random noise or with the counterfactual search, and watching the classifier respond (see its README) |
| `archive/` | Earlier revisions (not in git) |

## Reproducing the classifier

1. Install Julia 1.13 and the packages, at the versions in `Manifest.toml`:

   ```bash
   julia --project=weld_classification -e 'using Pkg; Pkg.instantiate()'
   ```

2. Download the RIAWELC dataset from <https://github.com/stefyste/RIAWELC> and unpack
   the multi-part RAR archive into `data/RIAWELC/` (for example with `unar`). The folder
   `data/RIAWELC/DB - Copy/` should then contain `training/`, `validation/` and `testing/`,
   with 24,407 images in total. `data/` is not in git.

3. Train and test the classifier. Each run takes its settings, including the random seed,
   from the top of `train_classifier.jl`.

   ```bash
   for fold in 1 2 3 4 5; do
     julia --project=weld_classification --threads=8 weld_classification/train_classifier.jl "data/RIAWELC/DB - Copy" grouped $fold
   done
   julia --project=weld_classification --threads=8 weld_classification/train_classifier.jl "data/RIAWELC/DB - Copy" official
   julia --project=weld_classification weld_classification/summarise_classifier.jl
   ```

   One run takes about 90 minutes on an Apple M5 Pro. Three can be run at the same time.

4. Run the rest of the analysis, and draw the figures:

   ```bash
   julia --project=weld_classification weld_classification/check_dataset.jl "data/RIAWELC/DB - Copy"
   julia --project=weld_classification weld_classification/adversarial_tests.jl "data/RIAWELC/DB - Copy"
   julia --project=weld_classification weld_classification/model_reliability_probabilistic_costs.jl
   Rscript weld_classification/plots_decision_analysis.R
   ```

   `paper_tables.md` then lists every table and number in the paper, under the label of the
   table or section of `paper/model_risk.tex` in which it appears.

## The two splits

The dataset's images are overlapping crops of radiographs of 29 welds, and the split
provided with the dataset places crops of the same weld in its training, validation and
test sets. In addition, each of the 2,443 files in its `testing` folder is a byte-for-byte
copy of a file in its `training` folder, so the dataset holds 21,964 distinct images. Test
results on that split describe performance on images the model was trained on.

The `grouped` split keeps all crops of a weld together. The welds are divided into five
folds, and each run tests on one fold a model trained without it. Every image is tested
once, by a model that has not seen its weld. Both copies of a repeated image fall in the
same fold, and `summarise_classifier.jl` counts each image once. The 30 files named
"- Copia" are left out of these runs. `classifier/weld_folds.csv` lists the fold of
each weld, and `classifier/confusion_matrix_grouped.csv` is the combined result.

The dataset's class folders are numbered. They correspond to: `NoDifetto` no anomaly,
`Difetto1` cracking, `Difetto2` porosity, `Difetto4` lack of penetration.

## What is saved for each run

`classifier/<run>/` holds:

| File | Contents |
|---|---|
| `model_state.jld2` | The trained model (35 MB), with the pixel mean and standard deviation used to normalise its inputs |
| `predictions_test.csv` | The true class, predicted class and class scores of every test image |
| `confusion_matrix_test.csv` | The confusion matrix of the test set |
| `training_history.csv` | Training loss, validation loss and validation accuracy after each epoch |
| `run_info.toml` | Seed, image counts, package versions, thread counts, checksums and run time |

The runs are `grouped_fold1` to `grouped_fold5`, `grouped_fold1_repeat` and `official`.
`classifier/confusion_by_weld.csv` is the input to the decision analysis.

## Checking a run

`classifier/<run>/run_info.toml` records the seed, package versions, thread counts and
three checksums: of the list of images, of the trained parameters and of the test set
scores. Repeating a run on the same machine with the same number of threads should give
the same checksums. On a different processor the trained parameters can differ in the
last digits, so `model_state.jld2` is saved for each run.

`grouped_fold1_repeat` is a second run of `grouped_fold1`, made on 7 December 2026. Its
three checksums are the same as those of the first run.

## Known limitations of the saved runs

Neither of these lets a model see a test image, or an image of a test weld, in training.

- The dataset's `testing` folder holds copies of `training` images (see "The two splits").
  In the weld-grouped runs both copies are used, so about one image in ten is in a
  training set twice. `summarise_classifier.jl` counts each test image once.
- The 30 files named "- Copia" were left out of the weld-grouped runs on the assumption
  that they were copies. They are not copies of any other file: they are 28 distinct
  images (2 of the 30 files are in both `training` and `testing`).

`check_dataset.jl` reproduces these counts.

## Reliability model

The test images are overlapping crops of the radiographs of 29 welds, so the decision
analysis treats the weld, not the image, as the independent test. The posterior of the
classification probabilities is a Bayesian bootstrap over welds. Treating the images as
independent is one of the sensitivity cases.

## Inspector performance

The baseline inspector makes no errors, which is the case least favourable to the model.
A second analysis treats the inspector as uncertain: the probability of missing an anomaly
is uniform between 0% and 30%, and the probability of a false call (reporting an anomaly in
a weld that has none) is uniform between 0% and 20%. Both are set in `inspector_range` in
`model_reliability_probabilistic_costs.jl`, and are sampled as a seeded Latin hypercube
together with the reliability posterior. A false call is costed as a repair at the mean
repair cost of the three anomaly types. The results are written to `inspector_range.csv`
and `inspector_map.csv`, and drawn in `paper/Figures/inspector_range.pdf`.

The value of perfect information is largest at a proportion of welds with no anomaly at which
two strategies have the same expected cost, and between two such proportions it is convex
(`strategy_crossovers` in the script gives the reason). Every largest value quoted in the
paper is therefore evaluated at these proportions, and not only on a grid in steps of 1%,
which steps over the peak. `inspector_range.csv` is in steps of 1%, in steps of 0.1% above
95%, and includes these proportions.

`inspector_map.csv` holds the expected cost of each strategy at the four corners of the map
of the optimal strategy (the proportion of welds with no anomaly at 0 and 1, and the miss
probability at each end of its range). The expected cost of a project is linear in both, so
`plots_decision_analysis.R` works out the cost at every point of the map from the corners.

## Figures

`plots_decision_analysis.R` draws images as tiles, not with `geom_raster`: the quartz pdf
device (R 4.6.2 on macOS) draws raster images upside down.

The map of the optimal strategy in `inspector_range.pdf` is drawn in black and white. Each
region is an outlined area with a texture (none for manual, dots for fully automated,
cross-hatching for hybrid), set in `strategy_textures`. The textures are built with the
`sf` and `isoband` packages, and `map_aspect` (the width of the panel over its height) should
be updated if the size of the figure changes, to keep the hatching at 45 degrees.
