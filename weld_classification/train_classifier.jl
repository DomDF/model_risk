#############################################################
#
# Weld radiograph classifier: seeded training and evaluation
#
# Trains a convolutional neural network on the RIAWELC dataset
# (https://github.com/stefyste/RIAWELC) and writes its test set predictions
# and confusion matrix to weld_classification/classifier/<run>/.
#
# Usage, from the repository root:
#
#   julia --project=weld_classification --threads=8 \
#       weld_classification/train_classifier.jl <dataset folder> <split> [fold] [smoke] [repeat]
#
#   <dataset folder>  folder that contains training/, validation/ and testing/
#   <split>           "grouped": all images cut from one weld radiograph are kept
#                     together, in one of N_FOLDS folds. Fold `fold` is the test
#                     set, the next fold is the validation set, and the rest are
#                     the training set. No weld is in more than one of the three.
#                     "official": the split provided with the dataset. Images cut
#                     from the same weld are in all three sets, so its test
#                     results overstate performance on welds not seen in training.
#   smoke             a quick check of the script on a small part of the data.
#   repeat            write to <run>_repeat/, to check that a run can be repeated.
#
# The result depends on SEED, on the package versions in Manifest.toml and on
# the number of threads. A run with the same three is repeatable on the same
# machine (see run_info.toml for the checksums to compare).
#
#############################################################

using Random, Statistics, Printf, Dates, SHA, LinearAlgebra
using Flux, Enzyme, JLD2, CSV, DataFrames
using PNGFiles, ImageCore, ImageTransformations

#############################################################
# Settings
#############################################################

const SEED = 231123
const N_FOLDS = 5
const IMAGE_SIZE = (128, 128)
const N_EPOCHS = 20
const BATCH_SIZE = 32
const LEARNING_RATE = 1.0f-3
const DROPOUT = 0.2

# Class order used in every output, and the dataset folder that holds each class.
# The folder names are numbered, not named. They are matched to the classes by the
# image counts published with the dataset: 6,000 with no defect, 7,635 with cracks,
# 6,320 with porosity and 4,452 with lack of penetration.
const CLASSES = ["no anomaly", "cracking", "porosity", "lack of penetration"]
const CLASS_FOLDERS = ["NoDifetto", "Difetto1", "Difetto2", "Difetto4"]
const EXPECTED_COUNTS = [6000, 7635, 6320, 4452]

#############################################################
# Dataset index and splits
#############################################################

# One row per image. The weld is the part of the file name before "_Img",
# for example "RRT-101R" in "RRT-101R_Img1_A80_S4_[16][1].png".
function index_dataset(dataset_dir)
    rows = NamedTuple[]
    for split in ("training", "validation", "testing"), (class, folder) in enumerate(CLASS_FOLDERS)
        dir = joinpath(dataset_dir, split, folder)
        for file in sort(filter(endswith(".png"), readdir(dir)))
            weld = match(r"^(.+?)_Img", file)
            isnothing(weld) && error("cannot read the weld from file name $file")
            push!(rows, (; split, class, weld = String(weld[1]), file,
                         path = joinpath(dir, file), duplicate = occursin(" - Copia", file)))
        end
    end
    index = DataFrame(rows)
    counts = [count(==(c), index.class) for c in eachindex(CLASSES)]
    counts == EXPECTED_COUNTS || error("images per class are $counts, expected $EXPECTED_COUNTS")
    return index
end

# Assign every weld to a fold. Welds are taken from the largest to the smallest, and each
# goes to the fold that keeps the number of images of each class most even across folds.
# The assignment depends only on the image counts, so it is the same on every run.
function assign_folds(index)
    welds = combine(groupby(index, :weld),
                    [:class => (c -> count(==(k), c)) => Symbol("n_", k) for k in eachindex(CLASSES)]...)
    welds.n = sum(eachcol(welds[:, r"^n_"]))
    sort!(welds, [order(:n, rev = true), :weld])
    class_totals = [sum(welds[!, Symbol("n_", k)]) for k in eachindex(CLASSES)]
    fold_counts = zeros(Int, N_FOLDS, length(CLASSES))
    welds.fold = zeros(Int, nrow(welds))
    for row in eachrow(welds)
        weld_counts = [row[Symbol("n_", k)] for k in eachindex(CLASSES)]
        imbalance = map(1:N_FOLDS) do f
            trial = copy(fold_counts)
            trial[f, :] .+= weld_counts
            sum(var(trial[:, k] ./ class_totals[k]) for k in eachindex(CLASSES))
        end
        row.fold = argmin(imbalance)
        fold_counts[row.fold, :] .+= weld_counts
    end
    return welds
end

# Add a :set column ("train", "validation", "test" or "unused") to the index.
function assign_sets!(index, split, fold)
    if split == "official"
        index.set = replace.(index.split, "training" => "train", "testing" => "test")
        return nothing
    end
    folds = assign_folds(index)
    weld_fold = Dict(zip(folds.weld, folds.fold))
    validation_fold = mod1(fold + 1, N_FOLDS)
    index.set = map(eachrow(index)) do row
        row.duplicate && return "unused"
        f = weld_fold[row.weld]
        f == fold ? "test" : f == validation_fold ? "validation" : "train"
    end
    return folds
end

#############################################################
# Images
#############################################################

# A radiograph as a Float32 matrix in [0, 1], resized to IMAGE_SIZE.
load_image(path) = Float32.(imresize(Gray.(PNGFiles.load(path)), IMAGE_SIZE))

# Images as an array of size (rows, columns, 1, number of images).
function load_images(paths)
    X = Array{Float32}(undef, IMAGE_SIZE..., 1, length(paths))
    Threads.@threads for i in eachindex(paths)
        X[:, :, 1, i] = load_image(paths[i])
    end
    return X
end

#############################################################
# Model
#############################################################

# Four convolutional blocks of increasing depth, then two dense layers with dropout.
function build_classifier()
    block(channels, pool) = (Conv((3, 3), channels, pad = 1), BatchNorm(last(channels), relu), pool((2, 2)))
    return Chain(
        block(1 => 32, MaxPool)...,
        block(32 => 64, MaxPool)...,
        block(64 => 128, MaxPool)...,
        block(128 => 256, MeanPool)...,
        Flux.flatten,
        Dropout(DROPOUT),
        Dense(8 * 8 * 256 => 512, relu),
        Dropout(DROPOUT),
        Dense(512 => length(CLASSES)),
    )
end

loss(model, x, y) = Flux.logitcrossentropy(model(x), Flux.onehotbatch(y, eachindex(CLASSES)))

# Class scores (before the softmax) for every image, with the model in test mode.
function class_scores(model, X; batch_size = 256)
    Flux.testmode!(model)
    scores = Matrix{Float32}(undef, length(CLASSES), size(X, 4))
    for batch in Iterators.partition(axes(X, 4), batch_size)
        scores[:, batch] = model(X[:, :, :, batch])
    end
    return scores
end

function evaluate(model, X, y)
    scores = class_scores(model, X)
    return (loss = Flux.logitcrossentropy(scores, Flux.onehotbatch(y, eachindex(CLASSES))),
            accuracy = mean(Flux.onecold(scores) .== y))
end

# Rows are the true class, columns the predicted class.
confusion_matrix(truth, predicted) =
    [count((truth .== t) .& (predicted .== p)) for t in eachindex(CLASSES), p in eachindex(CLASSES)]

function confusion_table(matrix)
    table = DataFrame(true_class = CLASSES)
    for (p, name) in enumerate(CLASSES)
        table[!, name] = matrix[:, p]
    end
    return table
end

sha256_hex(x) = bytes2hex(sha256(x))

#############################################################
# Run
#############################################################

function main(args)
    length(args) >= 2 || error("usage: train_classifier.jl <dataset folder> <grouped|official> [fold] [smoke] [repeat]")
    dataset_dir, split = args[1], args[2]
    split in ("grouped", "official") || error("split must be \"grouped\" or \"official\"")
    smoke = "smoke" in args
    fold = split == "grouped" ? parse(Int, get(args, 3, "1")) : 0
    run_name = (split == "grouped" ? "grouped_fold$fold" : "official") * (smoke ? "_smoke" : "") *
               ("repeat" in args ? "_repeat" : "")
    output_dir = joinpath(@__DIR__, "classifier", run_name)
    mkpath(output_dir)
    started = now()
    BLAS.set_num_threads(Threads.nthreads())   # so that --threads sets every thread count

    index = index_dataset(dataset_dir)
    folds = assign_sets!(index, split, fold)
    isnothing(folds) || CSV.write(joinpath(@__DIR__, "classifier", "weld_folds.csv"), folds)
    smoke && (index = index[1:40:end, :])
    n_epochs = smoke ? 2 : N_EPOCHS

    sets = Dict(s => index[index.set .== s, :] for s in ("train", "validation", "test"))
    for s in ("train", "validation", "test")
        @printf("%-10s %6d images from %2d welds, by class: %s\n", s, nrow(sets[s]),
                length(unique(sets[s].weld)), [count(==(k), sets[s].class) for k in eachindex(CLASSES)])
    end
    flush(stdout)
    isempty(intersect(sets["train"].weld, sets["test"].weld)) ||
        println("note: the training and test sets share welds (expected for the official split only)")

    X = Dict(s => load_images(sets[s].path) for s in keys(sets))
    y = Dict(s => sets[s].class for s in keys(sets))

    # Normalise with the mean and standard deviation of the training pixels
    pixel_mean = Float32(mean(Float64, X["train"]))
    pixel_std = Float32(std(Float64.(vec(X["train"]))))
    for s in keys(X)
        X[s] .= (X[s] .- pixel_mean) ./ pixel_std
    end

    Random.seed!(SEED)                 # model initialisation and dropout
    batch_rng = Xoshiro(SEED + 1)      # order of the training images
    model = build_classifier()
    optimiser = Flux.setup(Adam(LEARNING_RATE), model)
    history = DataFrame(epoch = Int[], train_loss = Float64[], validation_loss = Float64[],
                        validation_accuracy = Float64[])

    for epoch in 1:n_epochs
        Flux.trainmode!(model)
        batch_losses = Float64[]
        for batch in Iterators.partition(shuffle(batch_rng, axes(X["train"], 4)), BATCH_SIZE)
            x, labels = X["train"][:, :, :, batch], y["train"][batch]
            batch_loss, gradients = Flux.withgradient(m -> loss(m, x, labels), Duplicated(model))
            Flux.update!(optimiser, model, gradients[1])
            push!(batch_losses, batch_loss)
        end
        validation = evaluate(model, X["validation"], y["validation"])
        push!(history, (epoch, mean(batch_losses), validation.loss, validation.accuracy))
        @printf("epoch %2d/%d  train loss %.4f  validation loss %.4f  validation accuracy %.4f\n",
                epoch, n_epochs, mean(batch_losses), validation.loss, validation.accuracy)
        flush(stdout)
    end

    # Test set results
    scores = class_scores(model, X["test"])
    predicted = Flux.onecold(scores)
    matrix = confusion_matrix(y["test"], predicted)
    predictions = DataFrame(file = sets["test"].file, weld = sets["test"].weld,
                            true_class = CLASSES[y["test"]], predicted_class = CLASSES[predicted])
    for (k, name) in enumerate(CLASSES)
        predictions[!, "score: " * name] = scores[k, :]
    end

    CSV.write(joinpath(output_dir, "training_history.csv"), history)
    CSV.write(joinpath(output_dir, "predictions_test.csv"), predictions)
    CSV.write(joinpath(output_dir, "confusion_matrix_test.csv"), confusion_table(matrix))
    if split == "official"
        # Every tenth test image of each class, as used in earlier versions of the analysis
        subset = reduce(vcat, [findall(==(k), y["test"])[1:10:end] for k in eachindex(CLASSES)])
        CSV.write(joinpath(output_dir, "confusion_matrix_test_every_10th.csv"),
                  confusion_table(confusion_matrix(y["test"][subset], predicted[subset])))
    end
    Flux.testmode!(model)
    jldsave(joinpath(output_dir, "model_state.jld2"); model_state = Flux.state(model), pixel_mean, pixel_std,
            classes = CLASSES, image_size = IMAGE_SIZE)

    parameters, _ = Flux.destructure(model)
    info = [
        "run" => run_name, "split" => split, "fold" => fold, "seed" => SEED, "epochs" => n_epochs,
        "images_train" => nrow(sets["train"]), "images_validation" => nrow(sets["validation"]),
        "images_test" => nrow(sets["test"]),
        "test_accuracy" => mean(predicted .== y["test"]),
        "pixel_mean" => pixel_mean, "pixel_std" => pixel_std,
        "sha256_image_list" => sha256_hex(join(index.set .* "/" .* index.file, "\n")),
        "sha256_parameters" => sha256_hex(reinterpret(UInt8, parameters)),
        "sha256_test_scores" => sha256_hex(reinterpret(UInt8, vec(scores))),
        "julia" => string(VERSION), "flux" => string(pkgversion(Flux)), "enzyme" => string(pkgversion(Enzyme)),
        "julia_threads" => Threads.nthreads(), "blas_threads" => BLAS.get_num_threads(),
        "cpu" => Sys.cpu_info()[1].model,
        "minutes" => round(Dates.value(now() - started) / 60_000, digits = 1),
    ]
    open(joinpath(output_dir, "run_info.toml"), "w") do io
        for (key, value) in info
            println(io, key, " = ", value isa AbstractString ? repr(value) : value)
        end
    end

    println("\nTest set confusion matrix (rows: true class, columns: predicted class)")
    show(stdout, confusion_table(matrix); summary = false, eltypes = false, show_row_number = false)
    @printf("\n\ntest accuracy %.4f\nresults written to %s\n", mean(predicted .== y["test"]), output_dir)
end

# Run only when this file is the script being executed, so that other scripts can
# include it to use the model definition and the image loading.
abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
