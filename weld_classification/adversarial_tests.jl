#############################################################
#
# Weld radiograph classifier: counterfactual and saliency maps
#
# Takes a sample of the test images of lack of penetration that the classifier
# labels correctly, and for each one searches for a counterfactual: the image is
# changed, by gradient descent on the classifier's loss for the target class
# "no anomaly", until the classifier assigns the image to that class, or
# MAX_STEPS steps have been taken.
#
# For one of these images it also calculates two saliency maps for the true
# class: the absolute gradient of the class score with respect to each pixel,
# and Grad-CAM at the output of the last convolutional block.
#
# The classifier is the one saved by train_classifier.jl for the weld-grouped run
# RUN, so the images are of welds that this classifier was not trained on.
#
# Usage, from the repository root, after the classifier runs have finished
# (about ten minutes):
#
#   julia --project=weld_classification weld_classification/adversarial_tests.jl "data/RIAWELC/DB - Copy"
#
# Outputs, in weld_classification/adversarial/:
#   counterfactual_tests.csv    the result of the search for each image of the sample
#                               (largest_gradient_at_end is zero when the search can go no further)
#   image_maps.csv              for the image in the paper's figures, one row per pixel: the
#                               image, its counterfactual, their difference and the saliency maps
#   counterfactual_history.csv  class probabilities at each step of the search for that image
#   summary.csv                 the numbers quoted in the paper (sect:expl)
#
# Gradients are calculated with Enzyme, as in the training of the classifier.
# Nothing here is random: the results depend only on the saved classifier.
#
#############################################################

include(joinpath(@__DIR__, "train_classifier.jl"))

const RUN = "grouped_fold1"          # the run that was repeated to check reproducibility
const TRUE_CLASS = 4                 # lack of penetration
const TARGET_CLASS = 1               # no anomaly
const N_IMAGES = 24                  # images in the sample
const STEP_SIZE = 0.01f0             # in units of the normalised pixel values
const MAX_STEPS = 1_500
const GRADIENT_TOLERANCE = 1f-4      # the search can go no further when no element of the gradient is larger
const LAST_CONV_BLOCK = 11           # index in the model of the output of the last convolutional block

probabilities(model, z) = vec(Flux.softmax(model(z)))

# The sample: the test images of TRUE_CLASS that the classifier labels correctly are put in
# order of the probability that it gives to their true class, and N_IMAGES are taken at equal
# intervals, from the least to the most confidently classified.
function choose_sample(predictions)
    correct = predictions[(predictions.true_class .== CLASSES[TRUE_CLASS]) .&
                          (predictions.predicted_class .== CLASSES[TRUE_CLASS]), :]
    scores = Matrix(correct[:, ["score: " * name for name in CLASSES]])
    p_true = [Flux.softmax(scores[i, :])[TRUE_CLASS] for i in axes(scores, 1)]
    order = sortperm(p_true)
    return correct[order[round.(Int, range(1, length(order), length = N_IMAGES))], :]
end

# Gradient of f(model, x) with respect to the array x, with the model held constant
gradient_of(f, model, x) = Flux.gradient(f, Const(model), Duplicated(x, zero(x)))[2]

# Gradient descent on the image towards the target class, until the classifier assigns the
# image to that class. Returns the changed image, the class probabilities after each step, and
# the largest absolute element of the gradient at the changed image: when this is zero, no
# further step would change the image. The classifier is not changed.
function counterfactual(model, z_original)
    z = copy(z_original)
    target = Flux.onehotbatch([TARGET_CLASS], eachindex(CLASSES))
    target_loss(m, image) = Flux.logitcrossentropy(m(image), target)
    history = [probabilities(model, z)]
    while argmax(history[end]) != TARGET_CLASS && length(history) <= MAX_STEPS
        z .-= STEP_SIZE .* gradient_of(target_loss, model, z)
        push!(history, probabilities(model, z))
    end
    return z, history, maximum(abs, gradient_of(target_loss, model, z))
end

rescale(map) = (map .- minimum(map)) ./ (maximum(map) - minimum(map))

# Absolute gradient of the class score with respect to each pixel, rescaled to [0, 1]
saliency_map(model, z, class) =
    rescale(abs.(gradient_of((m, image) -> m(image)[class, 1], model, z)[:, :, 1, 1]))

# Grad-CAM: the feature maps of the last convolutional block, weighted by the mean gradient of
# the class score with respect to each, summed, set to zero where negative, resized to the
# image and rescaled to [0, 1]
function grad_cam_map(model, z, class)
    features = Chain(model.layers[1:LAST_CONV_BLOCK]...)(z)
    head = Chain(model.layers[LAST_CONV_BLOCK+1:end]...)
    gradient = gradient_of((h, f) -> h(f)[class, 1], head, features)
    weights = mean(gradient, dims = (1, 2))
    map = max.(dropdims(sum(weights .* features, dims = 3), dims = (3, 4)), 0)
    return rescale(imresize(map, IMAGE_SIZE))
end

function adversarial_tests(dataset_dir)
    run_dir = joinpath(@__DIR__, "classifier", RUN)
    output_dir = joinpath(@__DIR__, "adversarial")
    mkpath(output_dir)

    saved = load(joinpath(run_dir, "model_state.jld2"))
    model = build_classifier()
    Flux.loadmodel!(model, saved["model_state"])
    Flux.testmode!(model)
    pixel_mean, pixel_std = saved["pixel_mean"], saved["pixel_std"]
    # A unit of the last hidden layer is "active" for an image when its output for that image
    # is greater than zero. This is a property of the image: the classifier is the same throughout.
    hidden_layer = Chain(model.layers[1:end-1]...)        # the model up to its last hidden layer
    active_units(z) = count(>(0), hidden_layer(z))

    predictions = CSV.read(joinpath(run_dir, "predictions_test.csv"), DataFrame)
    n_correct = count((predictions.true_class .== CLASSES[TRUE_CLASS]) .& (predictions.predicted_class .== CLASSES[TRUE_CLASS]))
    sample = choose_sample(predictions)
    index = index_dataset(dataset_dir)

    # Counterfactual search for each image of the sample
    searches = map(eachrow(sample)) do image
        original = load_image(first(index.path[index.file .== image.file]))       # grey levels in [0, 1]
        z_original = reshape((original .- pixel_mean) ./ pixel_std, IMAGE_SIZE..., 1, 1)
        argmax(probabilities(model, z_original)) == TRUE_CLASS ||
            error("the saved classifier does not give $(image.file) its true class")
        z_changed, history, gradient_at_end = counterfactual(model, z_original)
        changed = z_changed[:, :, 1, 1] .* pixel_std .+ pixel_mean                 # back to grey levels
        println(rpad(image.file, 38), length(history) - 1, " steps, classified as ", CLASSES[argmax(history[end])])
        flush(stdout)
        (; file = image.file, weld = image.weld, original, z_original, changed, history, gradient_at_end,
           found = argmax(history[end]) == TARGET_CLASS,
           active_before = active_units(z_original), active_after = active_units(z_changed))
    end

    percent(x) = round(100 * x, digits = 2)
    tests = DataFrame(
        file = [s.file for s in searches], weld = [s.weld for s in searches],
        probability_true_class = [s.history[1][TRUE_CLASS] for s in searches],
        steps = [length(s.history) - 1 for s in searches],
        counterfactual_found = [s.found for s in searches],
        final_probability_target_class = [s.history[end][TARGET_CLASS] for s in searches],
        final_class = [CLASSES[argmax(s.history[end])] for s in searches],
        mean_change_percent_of_grey_scale = [percent(mean(abs.(s.changed .- s.original))) for s in searches],
        largest_change_percent_of_grey_scale = [percent(maximum(abs.(s.changed .- s.original))) for s in searches],
        hidden_units_active_before = [s.active_before for s in searches],
        hidden_units_active_after = [s.active_after for s in searches],
        largest_gradient_at_end = [s.gradient_at_end for s in searches])
    CSV.write(joinpath(output_dir, "counterfactual_tests.csv"), tests)

    # The image in the paper's figures: of the images for which a counterfactual was found,
    # the one that the classifier was most confident of (the first of them, if several are equal)
    found = findall(tests.counterfactual_found)
    isempty(found) && error("no counterfactual was found for any image of the sample")
    shown = searches[found[argmax(tests.probability_true_class[found])]]
    difference = shown.changed .- shown.original

    maps = DataFrame(row = repeat(1:IMAGE_SIZE[1], outer = IMAGE_SIZE[2]),
                     column = repeat(1:IMAGE_SIZE[2], inner = IMAGE_SIZE[1]),
                     original = vec(shown.original), counterfactual = vec(shown.changed), difference = vec(difference),
                     saliency = vec(saliency_map(model, shown.z_original, TRUE_CLASS)),
                     grad_cam = vec(grad_cam_map(model, shown.z_original, TRUE_CLASS)))
    CSV.write(joinpath(output_dir, "image_maps.csv"), maps)

    history_table = DataFrame(step = 0:length(shown.history)-1)
    for (k, name) in enumerate(CLASSES)
        history_table[!, name] = [p[k] for p in shown.history]
    end
    CSV.write(joinpath(output_dir, "counterfactual_history.csv"), history_table)

    # Rows of the image in which the saliency is concentrated, to compare with where the
    # counterfactual changed the image: the fewest adjacent rows that hold half of the saliency
    row_saliency = vec(sum(reshape(maps.saliency, IMAGE_SIZE), dims = 2)) ./ sum(maps.saliency)
    band = argmin(Dict((a, b) => b - a for a in 1:IMAGE_SIZE[1] for b in a:IMAGE_SIZE[1] if sum(row_saliency[a:b]) >= 0.5))
    band_share(map) = sum(abs.(map[band[1]:band[2], :])) / sum(abs.(map))

    not_found = tests[.!tests.counterfactual_found, :]
    found_tests = tests[tests.counterfactual_found, :]
    span(x) = "$(minimum(x)) to $(maximum(x))"
    default_output = Flux.softmax(model.layers[end].bias)
    class_percentages(p) = join(["$(CLASSES[k]) $(round(100 * p[k], digits = 1))" for k in eachindex(CLASSES)], ", ")
    summary = [
        "Classifier" => RUN,
        "Test images of lack of penetration that the classifier labels correctly (the sample is taken from these)" => n_correct,
        "Images in the sample, and the welds they are cut from" => "$(nrow(tests)), $(length(unique(tests.weld)))",
        "Step size (normalised pixel values) and largest number of steps" => "$STEP_SIZE, $MAX_STEPS",
        "Images for which a counterfactual was found" => nrow(found_tests),
        "For these: gradient steps" => span(found_tests.steps),
        "For these: mean absolute change in a pixel (% of the grey scale)" => span(found_tests.mean_change_percent_of_grey_scale),
        "For these: largest absolute change in a pixel (% of the grey scale)" => span(found_tests.largest_change_percent_of_grey_scale),
        "For these: units of the last hidden layer that are active, before the search" => span(found_tests.hidden_units_active_before),
        "For these: units of the last hidden layer that are active, after the search" => span(found_tests.hidden_units_active_after),
        "For these: images with fewer units active after the search than before" =>
            count(found_tests.hidden_units_active_after .< found_tests.hidden_units_active_before),
        "For these: highest probability of no anomaly after the search (%)" => percent(maximum(found_tests.final_probability_target_class)),
        "Images for which no counterfactual was found" => nrow(not_found),
        "For these: mean absolute change in a pixel (% of the grey scale)" => span(not_found.mean_change_percent_of_grey_scale),
        "For these: class given to the changed image" => join(["$(count(==(c), not_found.final_class)) $c" for c in unique(not_found.final_class)], ", "),
        "For these: units of the last hidden layer (of $(length(model.layers[end-2].bias))) that are active, before the search" => span(not_found.hidden_units_active_before),
        "For these: units of the last hidden layer that are active, after the search" => span(not_found.hidden_units_active_after),
        "For these: images for which no element of the gradient is larger than $GRADIENT_TOLERANCE at the end of the search" =>
            count(not_found.largest_gradient_at_end .<= GRADIENT_TOLERANCE),
        "For these: largest element of the gradient at the end of the search, for the other images" =>
            span(round.(not_found.largest_gradient_at_end[not_found.largest_gradient_at_end .> GRADIENT_TOLERANCE], digits = 4)),
        "Class probabilities when no unit of the last hidden layer is active (%)" => class_percentages(default_output),
        "Image in the figures" => shown.file,
        "Image in the figures: probability of lack of penetration (%)" => percent(shown.history[1][TRUE_CLASS]),
        "Image in the figures: probability of no anomaly after the search (%)" => percent(shown.history[end][TARGET_CLASS]),
        "Image in the figures: class probabilities before the search (%)" => class_percentages(shown.history[1]),
        "Image in the figures: class probabilities after the search (%)" => class_percentages(shown.history[end]),
        "Image in the figures: gradient steps" => length(shown.history) - 1,
        "Image in the figures: first step at which the probability of lack of penetration is below 50%" =>
            findfirst(p -> p[TRUE_CLASS] < 0.5, shown.history) - 1,
        "Image in the figures: units of the last hidden layer that are active, before and after the search" =>
            "$(shown.active_before), $(shown.active_after)",
        "Image in the figures: mean absolute change in a pixel (% of the grey scale)" => percent(mean(abs.(difference))),
        "Image in the figures: largest absolute change in a pixel (% of the grey scale)" => percent(maximum(abs.(difference))),
        "Image in the figures: rows that hold half of the saliency" => "$(band[1]) to $(band[2]) of $(IMAGE_SIZE[1])",
        "Image in the figures: share of the image in these rows (%)" => percent((band[2] - band[1] + 1) / IMAGE_SIZE[1]),
        "Image in the figures: share of the counterfactual change in these rows (%)" => percent(band_share(difference)),
        "Image in the figures: share of the Grad-CAM map in these rows (%)" => percent(band_share(reshape(maps.grad_cam, IMAGE_SIZE))),
    ]
    CSV.write(joinpath(output_dir, "summary.csv"), DataFrame(quantity = first.(summary), value = string.(last.(summary))))
    println()
    for (quantity, value) in summary
        println(rpad(quantity, 96), value)
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && adversarial_tests(ARGS[1])
