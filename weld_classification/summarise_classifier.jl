#############################################################
#
# Weld radiograph classifier: summary of the test results
#
# Combines the test set predictions of the five weld-grouped runs of
# train_classifier.jl. Each image is in the test set of exactly one run, and
# that run's model was trained without any image of the same weld. The
# combined confusion matrix therefore describes performance on welds that the
# model has not seen.
#
# Usage, from the repository root, after all runs have finished:
#
#   julia --project=weld_classification weld_classification/summarise_classifier.jl
#
#############################################################

using CSV, DataFrames, PrettyTables, Printf, Statistics

const CLASSES = ["no anomaly", "cracking", "porosity", "lack of penetration"]
const N_FOLDS = 5
const CLASSIFIER_DIR = joinpath(@__DIR__, "classifier")

confusion_matrix(truth, predicted) =
    [count((truth .== t) .& (predicted .== p)) for t in CLASSES, p in CLASSES]

function confusion_table(matrix)
    table = DataFrame(true_class = CLASSES)
    for (p, name) in enumerate(CLASSES)
        table[!, name] = matrix[:, p]
    end
    return table
end

function show_matrix(title, matrix)
    println("\n", title)
    pretty_table(confusion_table(matrix); alignment = [:l, :r, :r, :r, :r])
    @printf("accuracy %.4f, %d images\n", sum(matrix[i, i] for i in axes(matrix, 1)) / sum(matrix), sum(matrix))
end

# --- Weld-grouped runs -----------------------------------------------------------------------

folds = map(1:N_FOLDS) do fold
    predictions = CSV.read(joinpath(CLASSIFIER_DIR, "grouped_fold$fold", "predictions_test.csv"), DataFrame)
    predictions.fold .= fold
    predictions
end
grouped = reduce(vcat, folds)

# The dataset's "testing" folder holds copies of images that are also in its "training"
# folder. Both copies of an image belong to the same weld, so they are in the test set of
# the same run and receive the same class scores. Each image is counted once here.
copies = combine(groupby(grouped, :file), nrow => :copies,
                 :fold => (f -> length(unique(f))) => :runs,
                 :predicted_class => (p -> length(unique(p))) => :predictions)
all(copies.runs .== 1) || error("an image is in the test set of more than one run")
all(copies.predictions .== 1) || error("copies of an image were given different classes")
@printf("%d test predictions, %d distinct images (%d images were present twice)\n",
        nrow(grouped), nrow(copies), sum(copies.copies .> 1))
grouped = unique(grouped, :file)
all(length(unique(g.fold)) == 1 for g in groupby(grouped, :weld)) || error("a weld is split between runs")

grouped_matrix = confusion_matrix(grouped.true_class, grouped.predicted_class)
CSV.write(joinpath(CLASSIFIER_DIR, "confusion_matrix_grouped.csv"), confusion_table(grouped_matrix))
CSV.write(joinpath(CLASSIFIER_DIR, "predictions_grouped.csv"), grouped)
show_matrix("Weld-grouped split, five runs combined (rows: true class, columns: predicted class)", grouped_matrix)

for fold in 1:N_FOLDS
    f = folds[fold]
    @printf("  run %d: accuracy %.4f, %5d images from %d welds\n", fold,
            mean(f.true_class .== f.predicted_class), nrow(f), length(unique(f.weld)))
end

# Results for each weld: the model's reliability differs between welds, which the
# combined matrix averages over.
by_weld = combine(groupby(grouped, [:weld, :fold, :true_class]),
                  nrow => :images,
                  [:true_class, :predicted_class] => ((t, p) -> sum(t .== p)) => :correct,
                  :predicted_class => (p -> sum(p .== "no anomaly")) => :predicted_no_anomaly)
sort!(by_weld, [:true_class, :weld])
CSV.write(joinpath(CLASSIFIER_DIR, "results_by_weld.csv"), by_weld)

# The confusion matrix of each weld. Images cut from one weld overlap, so the decision
# analysis (model_reliability_probabilistic_costs.jl) treats the weld as the independent test.
confusion_by_weld = combine(groupby(grouped, [:weld, :fold, :true_class]),
                            [:predicted_class => (p -> count(==(name), p)) => name for name in CLASSES]...)
confusion_by_weld.true_class = String.(confusion_by_weld.true_class)
sort!(confusion_by_weld, [order(:true_class, by = c -> findfirst(==(c), CLASSES)), :weld])
CSV.write(joinpath(CLASSIFIER_DIR, "confusion_by_weld.csv"), confusion_by_weld)

println("\nAnomalies classified as 'no anomaly', by weld (welds with at least one)")
missed = by_weld[(by_weld.true_class .!= "no anomaly") .& (by_weld.predicted_no_anomaly .> 0), :]
pretty_table(missed[:, [:true_class, :weld, :images, :predicted_no_anomaly]]; alignment = [:l, :l, :r, :r])

# --- Split provided with the dataset ---------------------------------------------------------

official_file = joinpath(CLASSIFIER_DIR, "official", "predictions_test.csv")
if isfile(official_file)
    official = CSV.read(official_file, DataFrame)
    show_matrix("Split provided with the dataset, in which welds are shared between training and test sets",
                confusion_matrix(official.true_class, official.predicted_class))
end
