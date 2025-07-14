using Pkg, OhMyREPL; cd(@__DIR__); Pkg.activate("."); Pkg.instantiate(); Pkg.build()

using Random, Distributions, Turing, LinearAlgebra
using DataFrames, DataFramesMeta, CSV

"""
Final Test Accuracy: 0.9390

Confusion Matrix:
----------------
True\Pred | no anomaly | anomaly type 1 | anomaly type 2 | anomaly type 3 |
---------------------------------------------------------------------------
no anomaly |         72 |          1 |          4 |          0 |
anomaly type 1 |          2 |         62 |          0 |          0 |
anomaly type 2 |          7 |          0 |         37 |          1 |
anomaly type 3 |          0 |          0 |          0 |         60 |
---------------------------------------------------------------------------
"""

# Load the confusion matrix data
confusion_matrix = [72 1 4 0;
                   2 62 0 0;
                   7 0 37 1;
                   0 0 0 60]

# Define the class names
class_names = ["no anomaly", "anomaly type 1", "anomaly type 2", "anomaly type 3"]

# Define the number of classes
num_classes = length(class_names)

# Define the Turing model
@model function classification_reliability(confusion_matrix, num_classes)
    # For each true class
    θ = Vector{Vector{Float64}}(undef, num_classes)
    
    for i in 1:num_classes
        # Dirichlet prior on classification probabilities for true class i
        θ[i] ~ Dirichlet(ones(num_classes))
        
        # Likelihood: multinomial distribution of classifications
        confusion_matrix[i,:] ~ Multinomial(sum(confusion_matrix[i,:]), θ[i])
    end
    
    return θ
end

n_draws = 25_000; n_warmup = 5_000; n_chains = 4
sampler = NUTS(n_warmup, 0.65)

model_reliability = classification_reliability(confusion_matrix, num_classes) |>
    model -> sample(MersenneTwister(231123), model, sampler, MCMCThreads(), n_draws, n_chains)

# Convert MCMC samples to DataFrame and filter for relevant columns
model_reliability_samples = DataFrame(model_reliability) |>
    df -> select(df,
    ["iteration", "chain", 
     names(df, r"θ")...])

# Create a new names vector
class_names = ["no anomaly", "cracking", "porosity", "lack of penetration"]
current_names = names(model_reliability_samples)
new_names = copy(current_names)

# Replace the theta column names with descriptive probability names
for i in 1:length(class_names)
    for j in 1:length(class_names)
        old_name = "θ[$i][$j]"
        if old_name in current_names
            idx = findfirst(==(old_name), current_names)
            new_names[idx] = "Pr($(class_names[j]) | $(class_names[i]))"
        end
    end
end

# Rename the columns
rename!(model_reliability_samples, Dict(zip(current_names, new_names)))

CSV.write("model_reliability_samples.csv", model_reliability_samples)

model_reliability_samples = CSV.read("model_reliability_samples.csv", DataFrame)

model_reliability_samples

#############################################################
#
# Decision analysis
#
###############################################################

using Printf

# --- Define States ---
states = [:no_anomaly, :lack_of_penetration, :cracking, :porosity]
n_states = length(states)
predictions = states

C_inspect = 1_000  # Not used, perhaps remove or keep

C_per_rg = 350
C_repair_crack = 1000
C_repair_lop = 3000  # Catastrophic if missed
C_repair_por = 500


weights_dist = Dirichlet([9, 3]); C_fail = Float64[]

for i ∈ 1:(n_draws*n_chains)
    # Sample weights from Dirichlet distribution
    mixing_weights = rand(MersenneTwister(i), weights_dist)

    # Create a MixtureModel with the sampled weights
    c_fail_dist = MixtureModel(
        [Normal(50000.0, 3000.0) |> d -> truncated(d, lower = 0),   # representing a minor failure (e.g. leak) with low safety consequences
         Gamma(6, 40_000)],                                         # representing a major failure (rupture/break) with greater safety consequences 
        mixing_weights
    )

    push!(C_fail, rand(MersenneTwister(i), c_fail_dist))
end

CSV.write("C_fail_samples.csv", DataFrame(:C_fail => C_fail))

# --- Function to generate probability column names ---
function prob_col_sym(predicted_state::Symbol, true_state::Symbol)
    predicted_str = replace(string(predicted_state), '_' => ' ')
    true_str = replace(string(true_state), '_' => ' ')
    return Symbol("Pr($(predicted_str) | $(true_str))")
end

# --- Helper for cost dictionary keys ---
true_state_abbrevs = Dict(
    :no_anomaly => "na",
    :lack_of_penetration => "lop",
    :cracking => "crack",
    :porosity => "por"
)

function cost_dict_key(predicted_state::Symbol, true_state_actual::Symbol)
    return Symbol(string(predicted_state) * "_" * true_state_abbrevs[true_state_actual])
end

# --- Calculate Costs for the Three Strategies for each Sample k ---
comparison_costs_list = []

# Iterate through each row (posterior sample k) of your DataFrame
for row in eachrow(model_reliability_samples)
    iteration_k = row.iteration
    chain_k = row.chain

    # Sample C_fail for this sample k
    # Calculate the linear index
    linear_index = (chain_k - 1) * n_draws + (iteration_k - 5000)  # assuming iterations start at 5001

    # Now you can index C_fail properly
    c_fail_k = C_fail[linear_index]

    # --- Cost Definitions using c_fail_k ---

    # Cost of following the model's prediction
    C_model_k = Dict(
        :no_anomaly_na => 0.0,
        :no_anomaly_lop => c_fail_k,
        :no_anomaly_crack => c_fail_k / 2,
        :no_anomaly_por => c_fail_k / 10,
        :lack_of_penetration_na => C_repair_lop,
        :lack_of_penetration_lop => C_repair_lop,
        :lack_of_penetration_crack => C_repair_lop + C_repair_crack,
        :lack_of_penetration_por => C_repair_lop + C_repair_por,
        :cracking_na => C_repair_crack,
        :cracking_lop => C_repair_crack + C_repair_lop,
        :cracking_crack => C_repair_crack,
        :cracking_por => C_repair_crack + C_repair_por,
        :porosity_na => C_repair_por,
        :porosity_lop => C_repair_por + C_repair_lop,
        :porosity_crack => C_repair_por + C_repair_crack,
        :porosity_por => C_repair_por
    )
    # Cost of manual inspection + follow up based on true state
    C_manual = Dict(
        :no_anomaly => C_per_rg,
        :lack_of_penetration => C_per_rg + C_repair_lop,
        :cracking => C_per_rg + C_repair_crack,
        :porosity => C_per_rg + C_repair_por
    )

    # hybrid approach
    C_hybrid_k = Dict(
        :no_anomaly_na => 0.0, 
        :no_anomaly_lop => c_fail_k,
        :no_anomaly_crack => c_fail_k / 2,
        :no_anomaly_por => c_fail_k / 10,
        :lack_of_penetration_na => C_per_rg,
        :lack_of_penetration_lop => C_per_rg + C_repair_lop,
        :lack_of_penetration_crack => C_per_rg + C_repair_crack,
        :lack_of_penetration_por => C_per_rg + C_repair_por,
        :cracking_na => C_per_rg,
        :cracking_lop => C_per_rg + C_repair_lop,
        :cracking_crack => C_per_rg + C_repair_crack,
        :cracking_por => C_per_rg + C_repair_por,
        :porosity_na => C_repair_por,
        :porosity_lop => C_repair_por + C_repair_lop,
        :porosity_crack => C_repair_por + C_repair_crack,
        :porosity_por => C_repair_por
    )

    # --- Calculate costs conditional on each true state s_t ---
    for true_state_s_t in states

        E_cost_Model_k_st = 0.0
        E_cost_Hybrid_k_st = 0.0

        is_valid = false  # to check if all probs valid

        # Strategy: Model-Based
        for predicted_state_s_p in predictions
            prob_col = prob_col_sym(predicted_state_s_p, true_state_s_t)
            if !hasproperty(row, prob_col)
                @error "Missing probability column: $(prob_col) for iteration $(iteration_k), chain $(chain_k). Skipping this true_state."
                E_cost_Model_k_st = NaN
                is_valid = true  # to skip
                break
            end

            prob_prediction_given_true = row[prob_col]

            if isnan(prob_prediction_given_true) || !isfinite(prob_prediction_given_true) || prob_prediction_given_true < 0.0 || prob_prediction_given_true > 1.0
                @warn "Sample $(iteration_k), Chain $(chain_k), True State $(true_state_s_t), Predicted $(predicted_state_s_p): Invalid probability $(prob_prediction_given_true). Skipping."
                E_cost_Model_k_st = NaN
                is_valid = true
                break
            end

            model_key = cost_dict_key(predicted_state_s_p, true_state_s_t
            ) 
            if !haskey(C_model_k, model_key)
                @error "Missing key in C_model_k: $(model_key). Cannot calculate."
                E_cost_Model_k_st = NaN
                is_valid = true
                break
            end

            cost_for_this = C_model_k[model_key]
            E_cost_Model_k_st += prob_prediction_given_true * cost_for_this
        end

        # Strategy: Hybrid 
        E_cost_Hybrid_k_st = 0.0

        if !is_valid
            for predicted_state_s_p in predictions
                prob_col = prob_col_sym(predicted_state_s_p, true_state_s_t)
                prob_prediction_given_true = row[prob_col]

                hybrid_key = cost_dict_key(predicted_state_s_p, true_state_s_t)
                if !haskey(C_hybrid_k, hybrid_key)
                    @error "Missing key in C_hybrid_k: $(hybrid_key). Cannot calculate hybrid cost."
                E_cost_Hybrid_k_st = NaN
                break
            end

            cost_for_this_hybrid = C_hybrid_k[hybrid_key]

            E_cost_Hybrid_k_st += prob_prediction_given_true * cost_for_this_hybrid
            end
        else
            E_cost_Hybrid_k_st = NaN
        end

        # Strategy: Manual Inspection ---
        E_cost_Manual_k_st = haskey(C_manual, true_state_s_t) ? C_manual[true_state_s_t] : NaN

        # Compute lowest cost for this sample and true state (among the three strategies)
        if all(isfinite, [E_cost_Model_k_st, E_cost_Hybrid_k_st, E_cost_Manual_k_st])
            lowest_cost = min(E_cost_Model_k_st, E_cost_Hybrid_k_st, E_cost_Manual_k_st)
        else
            lowest_cost = NaN
        end

        push!(comparison_costs_list, (
            iteration = iteration_k,
            chain = chain_k,
            true_state_scenario = true_state_s_t,
            cost_model = E_cost_Model_k_st,
            cost_hybrid = E_cost_Hybrid_k_st,
            cost_manual = E_cost_Manual_k_st,
            lowest_cost = lowest_cost
        ))
    end
end

# Convert to DataFrame
comparison_costs_df = DataFrame(comparison_costs_list)

CSV.write("comparison_costs_.csv", comparison_costs_df)

# --- Analyze Costs and Calculate EVPI ---

if nrow(comparison_costs_df) > 0
    println("\n--- Mean Expected Cost per Strategy | True State Scenario: ---")
    mean_costs = combine(groupby(comparison_costs_df, :true_state_scenario),
        :cost_model => mean => :mean_cost_model,
        :cost_hybrid => mean => :mean_cost_hybrid,
        :cost_manual => mean => :mean_cost_manual
    )

    show(mean_costs, allrows=true, allcols=true)

    # Calculate C_best_avg = min over strategies of mean costs
    mean_costs.C_best_avg = min.(mean_costs.mean_cost_model, mean_costs.mean_cost_hybrid, mean_costs.mean_cost_manual)

    # Calculate the strategy with the best avg
    function get_best_strategy(row)
        costs = [row.mean_cost_model, row.mean_cost_hybrid, row.mean_cost_manual]
        strategies = ["Model", "Hybrid", "Manual"]
        min_val, min_index = findmin(costs)  # Properly unpack the tuple
        # Handle ties: find all strategies with the min cost
        min_indices = findall(==(min_val), costs)
        if length(min_indices) > 1
            return join(strategies[min_indices], "/")  # e.g., "Model/Manual" if tied
        else
            return strategies[min_index]
        end
    end

    mean_costs.best_avg_strategy = get_best_strategy.(eachrow(mean_costs))

    # Calculate C_avg_min = mean(lowest_cost)
    avg_min_costs = combine(groupby(comparison_costs_df, :true_state_scenario),
        :lowest_cost => mean => :C_avg_min
    )

    # Join
    evpi_df = innerjoin(mean_costs, avg_min_costs, on=:true_state_scenario)

    # EVPI = C_best_avg - C_avg_min
    evpi_df.EVPI = evpi_df.C_best_avg .- evpi_df.C_avg_min

    println("\nEVPI Analysis (Model, Hybrid, C_fail uncertainty) Conditioned on True State:")
    println("EVPI = Cost(Best Avg Strategy) - Mean(Cost of Best Strategy per Sample)")
    @printf "%-25s %20s %15s %15s %15s\n" "True State Scenario" "Best Avg Strategy" "Cost(Best Avg)" "Cost(Avg Min)" "EVPI"
    println("-"^90)
    for row in eachrow(evpi_df)
        c_best = isfinite(row.C_best_avg) ? @sprintf("%.2f", row.C_best_avg) : "N/A"
        c_avg_min = isfinite(row.C_avg_min) ? @sprintf("%.2f", row.C_avg_min) : "N/A"
        evpi_val = isfinite(row.EVPI) ? @sprintf("%.2f", row.EVPI) : "N/A"
        @printf "%-25s %20s %15s %15s %15s\n" row.true_state_scenario row.best_avg_strategy c_best c_avg_min evpi_val
    end

else
    println("No valid strategy costs were calculated to perform analysis.")
end

costs = Dict(
    :no_anomaly => Dict(:manual => 350.0, :automated => 92.55, :hybrid => 43.82),
    :cracking => Dict(:manual => 1350.0, :automated => 3155.79, :hybrid => 3440.96),
    :porosity => Dict(:manual => 850.0, :automated => 2424.17, :hybrid => 2282.77),
    :lop => Dict(:manual => 3350.0, :automated => 4501.77, :hybrid => 4825.18)
)

# Function to find break-even point
function find_breakeven_percentage(cost_no_anomaly_hybrid, cost_defect_hybrid, 
                                  cost_no_anomaly_manual, cost_defect_manual)
    # Solve: p * cost_na_hybrid + (1-p) * cost_def_hybrid = p * cost_na_manual + (1-p) * cost_def_manual
    # Rearranging: p * (cost_na_hybrid - cost_na_manual) = (1-p) * (cost_def_manual - cost_def_hybrid)
    # p * (cost_na_hybrid - cost_na_manual) = cost_def_manual - cost_def_hybrid - p * (cost_def_manual - cost_def_hybrid)
    # p * (cost_na_hybrid - cost_na_manual + cost_def_manual - cost_def_hybrid) = cost_def_manual - cost_def_hybrid
    # p = (cost_def_manual - cost_def_hybrid) / (cost_na_hybrid - cost_na_manual + cost_def_manual - cost_def_hybrid)
    
    p = (cost_defect_manual - cost_defect_hybrid) / 
        (cost_no_anomaly_hybrid - cost_no_anomaly_manual + cost_defect_manual - cost_defect_hybrid)
    return p * 100  # Convert to percentage
end

# Calculate breakeven percentages
println("Breakeven percentages for Hybrid vs Manual strategy:\n")

# Porosity only
p_porosity = find_breakeven_percentage(
    costs[:no_anomaly][:hybrid], costs[:porosity][:hybrid],
    costs[:no_anomaly][:manual], costs[:porosity][:manual]
)
println("Porosity only: $(round(p_porosity, digits=1))%")

# Cracking only
p_cracking = find_breakeven_percentage(
    costs[:no_anomaly][:hybrid], costs[:cracking][:hybrid],
    costs[:no_anomaly][:manual], costs[:cracking][:manual]
)
println("Cracking only: $(round(p_cracking, digits=1))%")

# Equal distribution of all three defect types
avg_defect_hybrid = (costs[:cracking][:hybrid] + costs[:porosity][:hybrid] + costs[:lop][:hybrid]) / 3
avg_defect_manual = (costs[:cracking][:manual] + costs[:porosity][:manual] + costs[:lop][:manual]) / 3

p_equal = find_breakeven_percentage(
    costs[:no_anomaly][:hybrid], avg_defect_hybrid,
    costs[:no_anomaly][:manual], avg_defect_manual
)
println("Equal distribution of defects: $(round(p_equal, digits=1))%")

# Verify calculations by checking costs at breakeven points
println("\nVerification:")
for (name, p, def_costs) in [
    ("Porosity", p_porosity/100, (costs[:porosity][:manual], costs[:porosity][:hybrid])),
    ("Cracking", p_cracking/100, (costs[:cracking][:manual], costs[:cracking][:hybrid])),
    ("Equal dist", p_equal/100, (avg_defect_manual, avg_defect_hybrid))
]
    cost_manual = p * costs[:no_anomaly][:manual] + (1-p) * def_costs[1]
    cost_hybrid = p * costs[:no_anomaly][:hybrid] + (1-p) * def_costs[2]
    println("$name: Manual=£$(round(cost_manual, digits=2)), Hybrid=£$(round(cost_hybrid, digits=2))")
end

