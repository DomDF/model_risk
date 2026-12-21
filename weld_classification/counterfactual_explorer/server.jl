#############################################################
#
# Counterfactual explorer: Julia server
#
# Runs in the background for explorer.py (the pygame window). It loads the saved
# classifier and answers requests from the window over a local socket: classify an
# image, take gradient steps towards a target class, and calculate saliency maps.
#
# The calculations are those of ../adversarial_tests.jl, which this file includes:
# the same classifier (grouped_fold1), the same gradient (Enzyme) and the same step.
# The images offered are the test images of that run, which the classifier was not
# trained on.
#
# It is started by explorer.py and is not meant to be run by hand. To do so anyway,
# from the repository root:
#
#   julia --project=weld_classification weld_classification/counterfactual_explorer/server.jl "data/RIAWELC/DB - Copy"
#
# It prints "STATUS ..." lines while it starts and then "READY <port>". It listens
# only on 127.0.0.1 and stops when the window disconnects or sends QUIT.
#
# Protocol. A request is one line of text, followed for some commands by images as
# raw Float32 values (IMAGE_SIZE values each, row by row, grey levels in [0, 1]).
# A reply is one line of text that starts with "OK" or "ERROR", followed by raw
# Float32 values as described for each command below.
#
#############################################################

println("STATUS Loading Julia packages"); flush(stdout)

include(joinpath(@__DIR__, "..", "adversarial_tests.jl"))
using Sockets

const N_PIXELS = prod(IMAGE_SIZE)

# Images cross the socket row by row; Julia stores them column by column
read_image(io) = permutedims(reshape(reinterpret(Float32, read(io, 4 * N_PIXELS)), reverse(IMAGE_SIZE)))
image_bytes(image) = reinterpret(UInt8, vec(permutedims(Float32.(image))))
float_bytes(values) = reinterpret(UInt8, Float32.(vec(values)))

struct Classifier
    model
    hidden_layer        # the model up to its last hidden layer
    pixel_mean::Float32
    pixel_std::Float32
end

normalise(c::Classifier, image) = reshape((image .- c.pixel_mean) ./ c.pixel_std, IMAGE_SIZE..., 1, 1)
grey_levels(c::Classifier, z) = z[:, :, 1, 1] .* c.pixel_std .+ c.pixel_mean

function load_classifier()
    saved = load(joinpath(@__DIR__, "..", "classifier", RUN, "model_state.jld2"))
    model = build_classifier()
    Flux.loadmodel!(model, saved["model_state"])
    Flux.testmode!(model)
    return Classifier(model, Chain(model.layers[1:end-1]...), saved["pixel_mean"], saved["pixel_std"])
end

# The test images of the run, with the class that the classifier gives each one
function load_catalogue(dataset_dir)
    predictions = CSV.read(joinpath(@__DIR__, "..", "classifier", RUN, "predictions_test.csv"), DataFrame)
    index = index_dataset(dataset_dir)
    path_of = Dict(zip(index.file, index.path))
    scores = Matrix(predictions[:, ["score: " * name for name in CLASSES]])
    predictions.path = [path_of[file] for file in predictions.file]
    predictions.true_index = [findfirst(==(c), CLASSES) for c in predictions.true_class]
    predictions.predicted_index = [findfirst(==(c), CLASSES) for c in predictions.predicted_class]
    predictions.p_true = [Flux.softmax(scores[i, :])[predictions.true_index[i]] for i in axes(scores, 1)]
    return predictions
end

# Class probabilities (4 values) and the outputs of the last hidden layer (512 values)
function evaluation(c::Classifier, z)
    hidden = c.hidden_layer(z)
    return vcat(vec(Flux.softmax(c.model.layers[end](hidden))), vec(hidden))
end

# Gradient steps towards the target class, as in counterfactual() of adversarial_tests.jl,
# with one addition for the window: the image is kept within the grey scale. Stops when
# the classifier assigns the image to the target class. Returns the changed image, the
# class probabilities after each step, and the largest element of the gradient.
function gradient_steps(c::Classifier, image, target_class, n_steps, step_size)
    z = normalise(c, image)
    lowest, highest = (0 - c.pixel_mean) / c.pixel_std, (1 - c.pixel_mean) / c.pixel_std
    target = Flux.onehotbatch([target_class], eachindex(CLASSES))
    target_loss(m, x) = Flux.logitcrossentropy(m(x), target)
    history = Vector{Float32}[]
    largest_gradient = 0f0
    for _ in 1:n_steps
        argmax(probabilities(c.model, z)) == target_class && break
        gradient = gradient_of(target_loss, c.model, z)
        largest_gradient = maximum(abs, gradient)
        z .= clamp.(z .- step_size .* gradient, lowest, highest)
        push!(history, probabilities(c.model, z))
    end
    return grey_levels(c, z), history, largest_gradient
end

function answer(io, c::Classifier, catalogue, line)
    words = split(line)
    command = words[1]
    if command == "CATALOGUE"
        # One line per image: true class, class given by the classifier, probability of the true class, weld, file
        println(io, "OK ", nrow(catalogue))
        for r in eachrow(catalogue)
            println(io, join((r.true_index, r.predicted_index, r.p_true, r.weld, r.file), '\t'))
        end
    elseif command == "LOAD"
        # LOAD i -> the image
        image = load_image(catalogue.path[parse(Int, words[2])])
        println(io, "OK")
        write(io, image_bytes(image))
    elseif command == "EVAL"
        # EVAL + image -> class probabilities, outputs of the last hidden layer
        image = read_image(io)
        println(io, "OK")
        write(io, float_bytes(evaluation(c, normalise(c, image))))
    elseif command == "STEPS"
        # STEPS target n step_size + image -> "OK steps_taken largest_gradient", the changed
        # image, the class probabilities after each step, then as for EVAL
        target, n_steps, step_size = parse(Int, words[2]), parse(Int, words[3]), parse(Float32, words[4])
        image = read_image(io)
        changed, history, largest_gradient = gradient_steps(c, image, target, n_steps, step_size)
        println(io, "OK ", length(history), " ", largest_gradient)
        write(io, image_bytes(changed))
        isempty(history) || write(io, float_bytes(reduce(vcat, history)))
        write(io, float_bytes(evaluation(c, normalise(c, changed))))
    elseif command == "SALIENCY"
        # SALIENCY class + image -> the saliency map and the Grad-CAM map, each scaled to [0, 1]
        class = parse(Int, words[2])
        z = normalise(c, read_image(io))
        println(io, "OK")
        write(io, image_bytes(saliency_map(c.model, z, class)))
        write(io, image_bytes(grad_cam_map(c.model, z, class)))
    else
        println(io, "ERROR unknown command ", command)
    end
    flush(io)
end

function serve(dataset_dir)
    println("STATUS Loading the classifier"); flush(stdout)
    c = load_classifier()
    catalogue = load_catalogue(dataset_dir)

    # The first use of each calculation compiles it, so each is used once before the window is told
    # that the server is ready
    println("STATUS Preparing the classifier"); flush(stdout)
    image = load_image(catalogue.path[1])
    evaluation(c, normalise(c, image))
    println("STATUS Preparing the gradients (the slow part: about a minute)"); flush(stdout)
    gradient_steps(c, image, TARGET_CLASS == catalogue.predicted_index[1] ? TRUE_CLASS : TARGET_CLASS, 1, STEP_SIZE)
    println("STATUS Preparing the saliency maps"); flush(stdout)
    z = normalise(c, image)
    saliency_map(c.model, z, 1)
    grad_cam_map(c.model, z, 1)

    port, server = listenany(Sockets.localhost, 8765)
    println("READY ", port); flush(stdout)
    io = accept(server)
    close(server)                       # one window only
    try
        while isopen(io)
            line = readline(io)
            (isempty(line) || line == "QUIT") && break
            try
                answer(io, c, catalogue, line)
            catch err
                println(io, "ERROR ", replace(sprint(showerror, err), '\n' => ' '))
                flush(io)
            end
        end
    finally
        close(io)
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && serve(ARGS[1])
