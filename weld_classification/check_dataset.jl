#############################################################
#
# Weld radiograph dataset: check for repeated images
#
# Compares the contents of every image file in the RIAWELC dataset, and reports
# which files are byte-for-byte copies of another, and in which folders.
#
# Usage, from the repository root:
#
#   julia --project=weld_classification weld_classification/check_dataset.jl "data/RIAWELC/DB - Copy"
#
# Output: weld_classification/classifier/dataset_check.csv
#
#############################################################

include(joinpath(@__DIR__, "train_classifier.jl"))

function check_dataset(dataset_dir)
    index = index_dataset(dataset_dir)
    index.contents = [sha256_hex(read(path)) for path in index.path]

    # the folders (training, validation, testing) in which each distinct image appears
    images = combine(groupby(index, :contents), :split => (s -> join(sort(unique(s)), " + ")) => :folders,
                     nrow => :files, :weld => first => :weld)
    testing = index[index.split .== "testing", :]
    training_contents = Set(index.contents[index.split .== "training"])

    results = [
        "Image files" => nrow(index),
        "Distinct images" => nrow(images),
        "Welds (the part of the file name before _Img)" => length(unique(index.weld)),
        "Files in testing/" => nrow(testing),
        "Files in testing/ that are a copy of a file in training/" => count(in(training_contents), testing.contents),
        "Distinct images that are in training/ and validation/" => count(==("training + validation"), images.folders),
        "Welds with images in testing/" => length(unique(testing.weld)),
        "Of these, welds that also have images in training/" =>
            length(intersect(testing.weld, index.weld[index.split .== "training"])),
        "Files named \"- Copia\" (left out of the weld-grouped runs)" => count(index.duplicate),
        "Distinct images among them that have no other copy" =>
            count(c -> all(index.duplicate[index.contents .== c]), unique(index.contents[index.duplicate])),
    ]
    CSV.write(joinpath(@__DIR__, "classifier", "dataset_check.csv"),
              DataFrame(quantity = first.(results), value = last.(results)))
    for (quantity, value) in results
        println(rpad(quantity, 66), value)
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && check_dataset(ARGS[1])
