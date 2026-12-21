# Decision analysis, value of information and sensitivity analysis for the weld
# radiograph classifier.
#
# Running this script recreates every table and number from the analysis that is quoted in
# the paper. They are printed, and written to paper_tables.md, under the LaTeX label of the
# table or section in which they appear.
#
# Dependencies: Distributions, DataFrames, CSV, PrettyTables (plus the Random, Statistics and
# Printf stdlibs).
#
# Input: classifier/confusion_by_weld.csv and classifier/official/confusion_matrix_test.csv,
# the test results of the classifier (written by train_classifier.jl and
# summarise_classifier.jl), and adversarial/summary.csv (written by adversarial_tests.jl).
#
# Outputs (written next to this script):
#   paper_tables.md                 the tables and numbers quoted in the paper
#   decision_summary.csv            expected cost and VoPI per radiograph, by true state
#   prevalence_curve.csv            project-level expected cost and VoPI against Pr(no anomaly)
#   sensitivity.csv                 one-at-a-time sensitivity cases
#   inspector_breakeven.csv         inspector miss rate at which manual evaluation stops being optimal
#   inspector_range.csv             project-level results with uncertain inspector performance
#   inspector_map.csv               expected costs at the corners of the map of the optimal strategy against
#                                   Pr(no anomaly) and the inspector miss probability
#   model_reliability_samples.csv   posterior samples of Pr(predicted | true)
#   C_fail_samples.csv              samples of the failure cost
#   comparison_costs_.csv           per-draw costs, by true state and strategy
#
# Notes on the calculation:
#   - The test images are overlapping crops of the radiographs of a small number of welds, so
#     the weld is the independent test, not the image. The reliability posterior is a Bayesian
#     bootstrap over welds (Rubin, 1981): the welds are given Dirichlet weights, and θ is the
#     weighted proportion of images assigned to each class. It is sampled directly.
#   - Expected costs are linear in θ, so they are computed from the posterior mean of θ. That
#     mean is taken over n_draws samples, and its Monte Carlo error is reported.
#   - The value of perfect model verification (VoPI) is for the reliability parameters θ only.
#     C_fail is averaged over before the minimum over strategies is taken, because testing the
#     classifier does not reveal the consequence of a future failure.
#   - At project level one strategy is chosen for all welds before the true state of any of them
#     is known, so the mix of true states Pr(s) goes inside the minimum over strategies.
#   - The baseline inspector makes no errors. A second analysis gives the inspector a miss
#     probability q and a false call probability f, each uniform over a range, sampled as a
#     Latin hypercube. Costs are linear in q and f, so expected costs need only their means;
#     the samples are needed for the value of information.

cd(@__DIR__)

using Random, Statistics, Printf
using Distributions, DataFrames, CSV, PrettyTables

#############################################################
#
# Inputs
#
#############################################################

# Test set confusion matrix: rows are the true class, columns the predicted class.
class_names = ["no anomaly", "cracking", "porosity", "lack of penetration"]
states = [:no_anomaly, :cracking, :porosity, :lack_of_penetration]
strategy_names = ["manual", "automated", "hybrid"]

n_classes = length(class_names)

# Test results of the classifier: one row per weld and true class, with the number of that
# weld's test images that the model assigned to each class. Every image was classified by a
# model that was trained without any image of the same weld.
weld_results = CSV.read(joinpath("classifier", "confusion_by_weld.csv"), DataFrame)
weld_results.true_class = String.(weld_results.true_class)
Set(weld_results.true_class) == Set(class_names) || error("unexpected classes in confusion_by_weld.csv")

# For each true class, a welds × predicted class matrix of image counts
weld_counts = [Matrix{Float64}(weld_results[weld_results.true_class .== name, class_names]) for name in class_names]

# Confusion matrix over all welds: rows are the true class, columns the predicted class
confusion_matrix = reduce(vcat, [round.(Int, sum(counts, dims = 1)) for counts in weld_counts])

# The same model design, trained and tested on the split provided with the dataset, in which
# every test image is also a training image. Quoted for comparison only.
official_matrix = Matrix(CSV.read(joinpath("classifier", "official", "confusion_matrix_test.csv"), DataFrame)[:, class_names])
NA, CRACK, POR, LOP = 1, 2, 3, 4

# Model outputs that the hybrid strategy sends to an inspector
hybrid_referrals = (CRACK, LOP)

# Failure cost (£): a minor failure (e.g. leak) or a major failure (e.g. rupture)
c_fail_weights = [0.75, 0.25]
c_fail_components = [truncated(Normal(50_000.0, 3_000.0), lower = 0), Gamma(6, 40_000)]
c_fail_dist = MixtureModel(c_fail_components, c_fail_weights)
E_c_fail = mean(c_fail_dist)

# All inputs that the sensitivity analysis varies. Costs are in £.
baseline = (
    C_per_rg = 350.0,                            # manual evaluation of one radiograph
    C_repair = [0.0, 1000.0, 500.0, 3000.0],     # repair cost, by class
    fail_fraction = [0, 1 // 2, 1 // 10, 1],     # failure cost of an unrepaired anomaly, as a fraction of C_fail
    E_c_fail = E_c_fail,                         # expected failure cost
    test_unit = :weld,                           # the independent test: a :weld, or an :image
    weld_weight = 1.0,                           # Dirichlet parameter of the weld weights; k is equivalent to k times as many welds with the same results
    q = 0.0,                                     # probability that an inspector misses an anomaly
    f = 0.0,                                     # probability that an inspector reports an anomaly in a weld that has none (a false call)
)

# Uncertain inspector performance: q and f are independent and uniform over these ranges
inspector_range = (q = (0.0, 0.30), f = (0.0, 0.20))
inspector_seed = 231123

equal_mix = fill(1 / 3, 3)    # proportions of (cracking, porosity, lack of penetration) among anomalies

n_draws = 1_000_000           # Monte Carlo draws of the reliability parameters and the failure cost
reliability_seed = 231123     # every set of reliability samples starts from this seed
n_save = 100_000              # draws written to csv (for plotting)
cost_axis_limit = 10_000      # upper limit of the cost axes in the decision_analysis figure (set in plots_decision_analysis.R)
rng = Xoshiro(231123)

#############################################################
#
# Decision rules and the cost of each (prediction, true state)
# outcome, by strategy
#
# Every cost is linear in C_fail: cost = fixed + coeff * C_fail
#
#############################################################

automated_action(pred::Int) = pred == NA ? "accept weld" : "repair " * class_names[pred]
hybrid_action(pred::Int) = pred in hybrid_referrals ? "manual evaluation" : automated_action(pred)

# An inspector evaluates the radiograph. With probability q an anomaly is missed (and
# leads to failure); otherwise the true state is identified and repaired. With probability f
# an anomaly is reported in a weld that has none, and the weld is repaired.
false_call_cost(inp) = mean(inp.C_repair[2:end])    # the mean repair cost of the anomaly types

function inspected_cost(truth::Int, inp)
    truth == NA && return (fixed = inp.C_per_rg + inp.f * false_call_cost(inp), coeff = 0.0)
    return (fixed = inp.C_per_rg + (1 - inp.q) * inp.C_repair[truth],
            coeff = inp.q * inp.fail_fraction[truth])
end

# manual: every radiograph is evaluated by an inspector
manual_cost(pred::Int, truth::Int, inp) = inspected_cost(truth, inp)

# fully automated: repair whatever is predicted; if a different anomaly is found
# during that repair, it is repaired too; a missed anomaly leads to failure
function automated_cost(pred::Int, truth::Int, inp)
    if pred == NA
        return (fixed = 0.0, coeff = float(inp.fail_fraction[truth]))
    end
    return (fixed = inp.C_repair[pred] + (pred == truth ? 0.0 : inp.C_repair[truth]), coeff = 0.0)
end

# hybrid: some predictions are sent to an inspector before any repair; the others are
# acted on as in the automated case
function hybrid_cost(pred::Int, truth::Int, inp)
    if pred in hybrid_referrals
        return inspected_cost(truth, inp)
    end
    return automated_cost(pred, truth, inp)
end

# cost matrices indexed [predicted, true], one pair per strategy (manual, automated, hybrid)
function cost_matrices(inp)
    return [(fixed = [f(p, t, inp).fixed for p in 1:n_classes, t in 1:n_classes],
             coeff = [f(p, t, inp).coeff for p in 1:n_classes, t in 1:n_classes])
            for f in (manual_cost, automated_cost, hybrid_cost)]
end

# Posterior samples of θ: for each true class, an n_classes × n_draws matrix whose rows are
# the predicted classes.
#   test_unit = :weld   Bayesian bootstrap over welds. With weights w ~ Dirichlet(weld_weight)
#                       over the welds that contain the class, θ = Σ w_g C_g / Σ w_g N_g, where
#                       C_g are the counts of weld g and N_g its number of images.
#   test_unit = :image  every image is an independent test: θ ~ Dirichlet(1 + C), the conjugate
#                       posterior of a multinomial model with a uniform prior.
function sample_reliability(inp)
    sample_rng = Xoshiro(reliability_seed)
    return map(1:n_classes) do s
        if inp.test_unit == :image
            return rand(sample_rng, Dirichlet(1.0 .+ confusion_matrix[s, :]), n_draws)
        end
        weighted = weld_counts[s]' * rand(sample_rng, Dirichlet(size(weld_counts[s], 1), inp.weld_weight), n_draws)
        weighted ./ sum(weighted, dims = 1)
    end
end

posterior_mean(θ) = [vec(mean(θ_s, dims = 2)) for θ_s in θ]

# Expected cost per radiograph: rows are true states, columns are strategies
function expected_costs(inp, E_θ)
    costs = cost_matrices(inp)
    return [sum(E_θ[s] .* (c.fixed[:, s] .+ c.coeff[:, s] .* inp.E_c_fail)) for s in 1:n_classes, c in costs]
end

# Per-draw cost per radiograph with C_fail equal to c (a scalar, or one value per draw).
# θ[s] is n_classes × n_draws, rows = predicted class. Returns one draws × true state matrix
# per strategy.
function sampled_costs(inp, θ, c)
    return [hcat([vec(m.fixed[:, s]' * θ[s]) .+ vec(m.coeff[:, s]' * θ[s]) .* c for s in 1:n_classes]...)
            for m in cost_matrices(inp)]
end

#############################################################
#
# Value of perfect information:  VoPI = min_m E[cost_m] - E[min_m cost_m]
#
#############################################################

# cost_draws: one vector of per-draw costs for each strategy
function vopi(cost_draws)
    best = argmin(mean.(cost_draws))
    gain = cost_draws[best] .- min.(cost_draws...)
    return (value = mean(gain), se = std(gain) / sqrt(length(gain)), prior_optimal = best)
end

project_mix(p_no_anomaly, defect_mix) = vcat(p_no_anomaly, (1 - p_no_anomaly) .* defect_mix)
project_vopi(costs, pr_s) = vopi([c * pr_s for c in costs])

# Smallest proportion of welds with no anomaly at which manual evaluation is no longer the
# cheapest strategy for a project, and the strategy that replaces it. Project costs are linear
# in that proportion. Returns 0 if manual evaluation is never the cheapest.
function manual_breakeven(E_cost, defect_mix)
    at_0 = vec(project_mix(0.0, defect_mix)' * E_cost)
    at_1 = vec(project_mix(1.0, defect_mix)' * E_cost)
    crossings = map(2:3) do m
        d0, d1 = at_0[m] - at_0[1], at_1[m] - at_1[1]
        d0 <= 0 ? 0.0 : (d1 >= 0 ? 1.0 : d0 / (d0 - d1))
    end
    p, m = findmin(crossings)
    p == 0 && (m = argmin(at_0[2:3]))    # manual evaluation is never the cheapest
    return (p = p, replaced_by = strategy_names[m + 1])
end

# Proportions of welds with no anomaly at which two strategies have the same expected cost for
# a project. Between two of these proportions the expected cost of the optimal strategy is
# linear in the proportion, and the expected cost with perfect information is concave in it, so
# the value of perfect information is convex. Its largest value is therefore at one of these
# proportions, or at 0 or 1.
function strategy_crossovers(E_cost, defect_mix)
    at_0 = vec(project_mix(0.0, defect_mix)' * E_cost)
    at_1 = vec(project_mix(1.0, defect_mix)' * E_cost)
    crossings = [(at_0[i] - at_0[j]) / ((at_0[i] - at_0[j]) - (at_1[i] - at_1[j]))
                 for i in eachindex(at_0) for j in (i + 1):lastindex(at_0)]
    return sort(filter(p -> 0 <= p <= 1, crossings))
end

#############################################################
#
# Baseline results
#
#############################################################

# Monte Carlo samples of model reliability and failure cost
θ = sample_reliability(baseline)
E_θ = posterior_mean(θ)
c_fail = rand(rng, c_fail_dist, n_draws)

E_cost = expected_costs(baseline, E_θ)

summary_df = DataFrame(true_state_scenario = states, manual = E_cost[:, 1],
                       automated = E_cost[:, 2], hybrid = E_cost[:, 3])
summary_df.optimal = [strategy_names[argmin(E_cost[s, :])] for s in 1:n_classes]

cost_θ = sampled_costs(baseline, θ, E_c_fail)      # uncertainty in θ only
cost_joint = sampled_costs(baseline, θ, c_fail)    # uncertainty in θ and C_fail

# VoPI(θ): perfect verification of model reliability, C_fail averaged over (reported in the paper)
# EVPI(θ, C_fail): perfect information on reliability and on the failure cost (not model verification)
vopi_θ = [vopi([c[:, s] for c in cost_θ]) for s in 1:n_classes]
evpi_joint = [vopi([c[:, s] for c in cost_joint]) for s in 1:n_classes]

summary_df.vopi_theta = [v.value for v in vopi_θ]
summary_df.vopi_theta_se = [v.se for v in vopi_θ]
summary_df.evpi_theta_and_c_fail = [v.value for v in evpi_joint]

# Project level: expected cost and VoPI against the proportion of welds with no anomaly
prevalence_df = DataFrame(map(0.0:0.01:1.0) do p
    pr_s = project_mix(p, equal_mix)
    v = project_vopi(cost_θ, pr_s)
    e = vec(pr_s' * E_cost)
    (pr_no_anomaly = p, manual = e[1], automated = e[2], hybrid = e[3],
     optimal = strategy_names[v.prior_optimal], vopi_theta = v.value, vopi_theta_se = v.se)
end)

#############################################################
#
# Sensitivity analysis (one input changed at a time)
#
#############################################################

reliability_inputs(inp) = (inp.test_unit, inp.weld_weight)

function sensitivity_case(group, label, inp)
    # the baseline samples are reused unless the case changes the reliability model
    θ_case = reliability_inputs(inp) == reliability_inputs(baseline) ? θ : sample_reliability(inp)
    E_θ_case = posterior_mean(θ_case)
    E = expected_costs(inp, E_θ_case)
    b = manual_breakeven(E, equal_mix)
    costs = sampled_costs(inp, θ_case, inp.E_c_fail)
    v = [vopi([c[:, s] for c in costs]) for s in 1:n_classes]
    # the largest value of verification to a project, over the proportion with no anomaly
    # (see strategy_crossovers)
    v_project = maximum(project_vopi(costs, project_mix(p, equal_mix)).value
                        for p in vcat(0.0, strategy_crossovers(E, equal_mix), 1.0))
    return (group = group, case = label,
            optimal_no_anomaly = strategy_names[argmin(E[NA, :])],
            optimal_cracking = strategy_names[argmin(E[CRACK, :])],
            optimal_porosity = strategy_names[argmin(E[POR, :])],
            optimal_lack_of_penetration = strategy_names[argmin(E[LOP, :])],
            manual_lop = E[LOP, 1], automated_lop = E[LOP, 2], hybrid_lop = E[LOP, 3],
            miss_cracking = E_θ_case[CRACK][NA], miss_porosity = E_θ_case[POR][NA],
            miss_lack_of_penetration = E_θ_case[LOP][NA],
            breakeven_no_anomaly = b.p, replaced_by = b.replaced_by,
            vopi_cracking = v[CRACK].value, vopi_porosity = v[POR].value,
            vopi_lack_of_penetration = v[LOP].value, max_project_vopi = v_project)
end

cases = [
    ("Baseline", "", baseline),
    ("Manual evaluation cost", "halved", merge(baseline, (C_per_rg = baseline.C_per_rg / 2,))),
    ("Manual evaluation cost", "doubled", merge(baseline, (C_per_rg = baseline.C_per_rg * 2,))),
    ("Repair costs", "halved", merge(baseline, (C_repair = baseline.C_repair ./ 2,))),
    ("Repair costs", "doubled", merge(baseline, (C_repair = baseline.C_repair .* 2,))),
    ("Expected failure cost", "halved", merge(baseline, (E_c_fail = E_c_fail / 2,))),
    ("Expected failure cost", "doubled", merge(baseline, (E_c_fail = E_c_fail * 2,))),
    ("Independent tests", "images", merge(baseline, (test_unit = :image,))),
    ("Number of test welds", "×2", merge(baseline, (weld_weight = 2.0,))),
    ("Number of test welds", "×4", merge(baseline, (weld_weight = 4.0,))),
    ("Inspector miss probability", "1%", merge(baseline, (q = 0.01,))),
    ("Inspector miss probability", "2%", merge(baseline, (q = 0.02,))),
    ("Inspector miss probability", "5%", merge(baseline, (q = 0.05,))),
]
cost_inputs = ("Manual evaluation cost", "Repair costs", "Expected failure cost")

sensitivity_df = DataFrame([sensitivity_case(c...) for c in cases])

#############################################################
#
# ALARP: gross disproportion
#
#############################################################

# A disproportion factor multiplies the safety consequences (the failure costs) before the
# strategies are compared. For each factor: the proportion of welds with no anomaly above which
# manual evaluation can be replaced, and the largest value of perfect model verification.
disproportion_factors = [1, 2, 3, 5, 10]
disproportion_df = DataFrame([sensitivity_case("Disproportion factor", string(k), merge(baseline, (E_c_fail = k * E_c_fail,)))
                              for k in disproportion_factors])

# The expected cost of each strategy in two parts: evaluation and repair, and failure (the safety part)
E_cost_no_failure = expected_costs(merge(baseline, (E_c_fail = 0.0,)), E_θ)
E_cost_failure = E_cost .- E_cost_no_failure

# For a project, the additional cost of manual evaluation over another strategy, divided by the
# safety benefit that manual evaluation provides (the expected failure cost that it avoids).
# The other strategy can replace manual evaluation only if this ratio exceeds the disproportion factor.
function disproportion_ratio(p, strategy)
    w = project_mix(p, equal_mix)
    additional_cost = w' * (E_cost_no_failure[:, 1] .- E_cost_no_failure[:, strategy])
    safety_benefit = w' * (E_cost_failure[:, strategy] .- E_cost_failure[:, 1])
    return additional_cost / safety_benefit
end

# Inspector miss rate above which manual evaluation is no longer the cheapest strategy,
# for each damage state (bisection on the difference in expected cost)
function inspector_breakeven(s)
    gap(q) = (E = expected_costs(merge(baseline, (q = q,)), E_θ); E[s, 1] - minimum(E[s, 2:3]))
    lo, hi = 0.0, 1.0
    for _ in 1:60
        mid = (lo + hi) / 2
        gap(mid) < 0 ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end

inspector_df = DataFrame(true_state_scenario = states[2:end],
                         inspector_miss_rate = [inspector_breakeven(s) for s in 2:n_classes],
                         model_miss_rate = [E_θ[s][NA] for s in 2:n_classes])

#############################################################
#
# Uncertain inspector performance
#
# The miss probability q and the false call probability f are independent and uniform over
# inspector_range. Model reliability θ keeps its posterior, and C_fail is at its mean.
#
#############################################################

# Latin hypercube sample: the range of each input is cut into n equal intervals, one value is
# drawn in each interval, and the values of each input are put in a random order
function latin_hypercube(sample_rng, n, ranges...)
    return [lo .+ (hi - lo) .* (shuffle(sample_rng, 1:n) .- rand(sample_rng, n)) ./ n for (lo, hi) in ranges]
end

q_draws, f_draws = latin_hypercube(Xoshiro(inspector_seed), n_draws, inspector_range.q, inspector_range.f)
E_q, E_f = mean(inspector_range.q), mean(inspector_range.f)

with_inspector(q, f) = merge(baseline, (q = q, f = f))

# Costs are linear in q and f, so cost(q, f) = cost(0, 0) + q × [cost(1, 0) - cost(0, 0)]
# + f × [cost(0, 1) - cost(0, 0)]. θ_ is a set of samples, or the posterior mean as one sample.
# q and f are scalars or one value per draw. Returns one draws × true state matrix per strategy.
function inspector_costs(θ_, q, f)
    at(q_, f_) = sampled_costs(with_inspector(q_, f_), θ_, E_c_fail)
    return [c .+ q .* (cq .- c) .+ f .* (cf .- c) for (c, cq, cf) in zip(at(0.0, 0.0), at(1.0, 0.0), at(0.0, 1.0))]
end

E_θ_sample = [reshape(E_θ_s, :, 1) for E_θ_s in E_θ]

E_cost_inspector = expected_costs(with_inspector(E_q, E_f), E_θ)       # at the means of q and f
cost_model_known = inspector_costs(θ, E_q, E_f)                         # uncertainty in θ only
cost_inspector_known = inspector_costs(E_θ_sample, q_draws, f_draws)    # uncertainty in q and f only
cost_both_known = inspector_costs(θ, q_draws, f_draws)                  # uncertainty in θ, q and f

# Project level, against the proportion of welds with no anomaly: expected costs, the value of
# perfect information on the model, on the inspector and on both, and the share of the
# inspector range in which each strategy is optimal (model reliability at its posterior mean)
#
# The value of information is largest where two strategies have the same expected cost (see
# strategy_crossovers), and it changes quickly above 95% of welds with no anomaly. The
# proportions are therefore in steps of 1%, in steps of 0.1% above 95%, and include the
# proportions at which two strategies have the same expected cost.
inspector_crossovers = strategy_crossovers(E_cost_inspector, equal_mix)
inspector_gap_0, inspector_gap_1 = [(e = vec(project_mix(p, equal_mix)' * E_cost_inspector); e[3] - e[2]) for p in (0.0, 1.0)]
inspector_crossover = inspector_gap_0 / (inspector_gap_0 - inspector_gap_1)    # hybrid replaces automated
inspector_proportions = sort(unique(round.(vcat(0.0:0.01:1.0, 0.95:0.001:1.0, inspector_crossovers); digits = 6)))

inspector_range_df = DataFrame(map(inspector_proportions) do p
    pr_s = project_mix(p, equal_mix)
    e = vec(pr_s' * E_cost_inspector)
    v_model, v_inspector, v_both = [project_vopi(c, pr_s) for c in (cost_model_known, cost_inspector_known, cost_both_known)]
    best = argmin.(eachrow(hcat([c * pr_s for c in cost_inspector_known]...)))
    (pr_no_anomaly = p, manual = e[1], automated = e[2], hybrid = e[3], optimal = strategy_names[argmin(e)],
     voi_model = v_model.value, voi_inspector = v_inspector.value, voi_both = v_both.value,
     voi_model_se = v_model.se, voi_inspector_se = v_inspector.se, voi_both_se = v_both.se,
     share_manual = mean(best .== 1), share_automated = mean(best .== 2), share_hybrid = mean(best .== 3))
end)

# Expected cost of each strategy for a project, with f and model reliability at their means,
# at the corners of the map of the optimal strategy against the proportion of welds with no
# anomaly and the inspector miss probability. The expected cost is linear in each of the two,
# so the four corners give it at every point of the map.
inspector_map_df = DataFrame([(; pr_no_anomaly = p, q = q,
                               (Symbol.(strategy_names) .=> vec(project_mix(p, equal_mix)' * expected_costs(with_inspector(q, E_f), E_θ)))...)
                              for p in (0.0, 1.0) for q in inspector_range.q])

# Inspector miss probability below which manual evaluation is optimal for a project with a
# proportion p of welds with no anomaly, and false call probability f (bisection; 0 if never)
function project_inspector_breakeven(p, f)
    gap(q) = (e = vec(project_mix(p, equal_mix)' * expected_costs(with_inspector(q, f), E_θ)); e[1] - minimum(e[2:3]))
    gap(0.0) >= 0 && return 0.0
    lo, hi = 0.0, 1.0
    for _ in 1:60
        mid = (lo + hi) / 2
        gap(mid) < 0 ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end

#############################################################
#
# Tables and numbers quoted in the paper
#
# Each table is headed by the LaTeX label of the table or section
# of paper/model_risk.tex in which its contents appear.
#
#############################################################

fixed(x, digits) = Printf.format(Printf.Format("%.$(digits)f"), x)
commas(n::Integer) = replace(string(n), r"(?<=\d)(?=(\d{3})+$)" => ",")
gbp(x) = "£" * commas(round(Int, x))
pct(x; digits = 1) = fixed(100x, digits) * "%"
sentence_case(s) = uppercasefirst(s)

report = open("paper_tables.md", "w")
println(report, "# Tables and numbers quoted in the paper\n")
println(report, "Generated by `model_reliability_probabilistic_costs.jl`. Do not edit by hand.\n")

# Print a table to the terminal, and write it to the report as markdown
function paper_table(title, df; alignment = :l)
    pretty_table(df; title = title, column_labels = [names(df)], alignment = alignment,
                 fit_table_in_display_horizontally = false, fit_table_in_display_vertically = false)
    println()
    println(report, "## ", title, "\n")
    pretty_table(report, df; backend = :markdown, column_labels = [names(df)], alignment = alignment)
    println(report)
end

# --- Decision rules -------------------------------------------------------------------------

rule_order = [NA, POR, CRACK, LOP]
paper_table("sect:decisions: decision rules for the fully automated and hybrid strategies (given in the text)", DataFrame(
    "Model output" => sentence_case.(class_names[rule_order]),
    "Fully automated" => automated_action.(rule_order),
    "Hybrid" => hybrid_action.(rule_order),
))

# --- Cost inputs ----------------------------------------------------------------------------

failure_cost_label(f) = f == 1 ? "C_fail" : "$(numerator(f))/$(denominator(f)) × C_fail"
paper_table("tab:fundamental_costs: cost inputs", DataFrame(
    "Activity description" => vcat("Manual evaluation of one radiograph",
                                   ["Repairing " * class_names[s] for s in (CRACK, LOP, POR)],
                                   ["Failure due to unrepaired " * class_names[s] for s in (LOP, CRACK, POR)]),
    "Cost (£)" => vcat(fixed(baseline.C_per_rg, 0),
                       [fixed(baseline.C_repair[s], 0) for s in (CRACK, LOP, POR)],
                       [failure_cost_label(baseline.fail_fraction[s]) for s in (LOP, CRACK, POR)]),
); alignment = [:l, :r])

# --- Failure cost ---------------------------------------------------------------------------

f1, f2 = c_fail_components
paper_table("sect:decisions: failure cost, C_fail (eq:c_fail_general, eq:c_fail_components)", DataFrame(
    "Quantity" => ["Probability of a minor failure", "Probability of a major failure",
                   "f_1: truncated normal, mean and standard deviation", "f_2: Gamma, shape and scale",
                   "Expected failure cost"],
    "Value" => [pct(c_fail_weights[1]; digits = 0), pct(c_fail_weights[2]; digits = 0),
                "$(commas(round(Int, f1.untruncated.μ))), $(commas(round(Int, f1.untruncated.σ)))",
                "$(round(Int, shape(f2))), $(commas(round(Int, scale(f2))))",
                gbp(E_c_fail)],
); alignment = [:l, :r])

# --- Confusion matrix -----------------------------------------------------------------------

confusion_df = DataFrame("True class" => sentence_case.(class_names))
for p in 1:n_classes
    confusion_df[!, "Predicted: " * class_names[p]] = confusion_matrix[:, p]
end
confusion_df[!, "Images"] = vec(sum(confusion_matrix, dims = 2))
confusion_df[!, "Welds"] = [size(counts, 1) for counts in weld_counts]
paper_table("tab:confusion_matrix: confusion matrix from $(sum(confusion_matrix)) test images of $(length(unique(weld_results.weld))) welds",
            confusion_df; alignment = vcat(:l, fill(:r, n_classes + 2)))

# --- Expected costs, by scenario -------------------------------------------------------------
# (the value of verification in each scenario is listed with the quoted numbers, but is not quoted in the paper)

paper_table("tab:decision_analysis_summary: expected cost (£ per radiograph)", DataFrame(
    "True state (scenario)" => sentence_case.(class_names),
    "Manual" => fixed.(summary_df.manual, 0),
    "Fully automated" => fixed.(summary_df.automated, 0),
    "Hybrid" => fixed.(summary_df.hybrid, 0),
    "Optimal (bold in paper)" => summary_df.optimal,
); alignment = [:l, :r, :r, :r, :l])

# --- Sensitivity ----------------------------------------------------------------------------

# The cases that change how the tests are treated are in the appendix of the paper, in its text
sensitivity_table(df) = DataFrame(
    "Input" => df.group,
    "Case" => df.case,
    "Threshold" => [p > 0 ? pct(p) : "–" for p in df.breakeven_no_anomaly],
    "Replaced by" => df.replaced_by,
    "Largest VoPI" => fixed.(df.max_project_vopi, 0),
)
test_inputs = ["Independent tests", "Number of test welds"]
paper_table("tab:sensitivity: sensitivity of project-level results to one input at a time",
            sensitivity_table(filter(r -> !(r.group in test_inputs), sensitivity_df)); alignment = [:l, :l, :r, :l, :r])
paper_table("sect:sensitivity and sect:alarp_example: the same results with other treatments of the tests (quoted in the text)",
            sensitivity_table(filter(r -> r.group in vcat("Baseline", test_inputs), sensitivity_df)); alignment = [:l, :l, :r, :l, :r])

paper_table("tab:alarp: proportion of welds with no anomaly above which manual evaluation can be replaced, by disproportion factor",
            DataFrame("Disproportion factor" => disproportion_df.case,
                      "Threshold" => pct.(disproportion_df.breakeven_no_anomaly),
                      "Replaced by" => disproportion_df.replaced_by,
                      "Largest VoPI" => fixed.(disproportion_df.max_project_vopi, 0)); alignment = [:l, :r, :l, :r])

# --- Numbers quoted in the text and captions ------------------------------------------------

sensitivity_row(group, case) = only(filter(r -> r.group == group && r.case == case, eachrow(sensitivity_df)))
prevalence_row(p) = only(filter(r -> isapprox(r.pr_no_anomaly, p; atol = 1e-8), eachrow(prevalence_df)))

# share of the plotted cost samples beyond the cost axis limit, over the three damage states
# and the automated and hybrid strategies
share_beyond_axis = [mean(c[1:n_save, s] .> cost_axis_limit) for c in cost_joint[2:3], s in (CRACK, POR, LOP)]

cost_cases = filter(r -> r.group in cost_inputs, sensitivity_df)
optimal_columns = [:optimal_no_anomaly, :optimal_cracking, :optimal_porosity, :optimal_lack_of_penetration]
baseline_case = sensitivity_row("Baseline", "")
ranking_unchanged = all(r -> all(r[c] == baseline_case[c] for c in optimal_columns), eachrow(cost_cases))

largest_vopi = prevalence_df[argmax(prevalence_df.vopi_theta), :]

interval(x) = (quantile(x, 0.05), quantile(x, 0.95))
pct_interval(x; digits = 1) = pct(mean(x); digits) * " (" * pct(interval(x)[1]; digits) * " to " * pct(interval(x)[2]; digits) * ")"

quoted = DataFrame("Where" => String[], "Quantity" => String[], "As quoted" => String[], "Unrounded" => String[])
quote_number(where_, quantity, as_quoted, unrounded = "") = push!(quoted, (where_, quantity, as_quoted, unrounded))

# test data and classifier
n_images, n_welds = sum(confusion_matrix), length(unique(weld_results.weld))
accuracy(m) = sum(m[i, i] for i in 1:n_classes) / sum(m)
fold_accuracy = [accuracy(reduce(vcat, [sum(Matrix(weld_results[(weld_results.fold .== f) .& (weld_results.true_class .== name), class_names]), dims = 1)
                                        for name in class_names])) for f in sort(unique(weld_results.fold))]
quote_number("sect:reliability_results", "Test images (and the welds they are cut from, which the paper does not give)", "$(commas(n_images)), $n_welds")
quote_number("sect:reliability_results", "Accuracy on welds not seen in training", pct(accuracy(confusion_matrix); digits = 0),
             pct(accuracy(confusion_matrix); digits = 2))
quote_number("not quoted in the paper", "Lowest and highest accuracy over the $(length(fold_accuracy)) groups of welds",
             pct(minimum(fold_accuracy); digits = 0) * ", " * pct(maximum(fold_accuracy); digits = 0),
             join(pct.(fold_accuracy; digits = 2), ", "))
quote_number("sect:reliability_results", "Accuracy on the split provided with the dataset ($(commas(sum(official_matrix))) images)",
             pct(accuracy(official_matrix); digits = 1), pct(accuracy(official_matrix); digits = 3))
θ_image = sample_reliability(merge(baseline, (test_unit = :image,)))
for s in (CRACK, POR, LOP)
    quote_number("sect:reliability_results", "Probability that $(class_names[s]) is classified as no anomaly: posterior mean (90% interval)",
                 pct_interval(θ[s][NA, :]), "images counted in the table: " * pct(confusion_matrix[s, NA] / sum(confusion_matrix[s, :]); digits = 2))
end
quote_number("not quoted in the paper", "Lack of penetration classified as no anomaly, if images were independent tests",
             pct_interval(θ_image[LOP][NA, :]))
quote_number("sect:reliability_results", "Probability that a weld with no anomaly is classified as anomalous",
             pct_interval(1 .- θ[NA][NA, :]))
worst = argmax(weld_counts[LOP][:, NA] ./ sum(weld_counts[LOP], dims = 2)[:])
quote_number("not quoted in the paper", "Largest share of one weld's lack of penetration images classified as no anomaly",
             "$(round(Int, weld_counts[LOP][worst, NA])) of $(round(Int, sum(weld_counts[LOP][worst, :])))",
             weld_results[weld_results.true_class .== class_names[LOP], :weld][worst])
quote_number("not quoted in the paper", "Welds with lack of penetration; of these, with no image classified as no anomaly",
             "$(size(weld_counts[LOP], 1)), $(count(==(0), weld_counts[LOP][:, NA]))")

quote_number("fig:decision_analysis (caption)", "Upper limit of the cost axes", gbp(cost_axis_limit))
for (column, s) in enumerate((CRACK, POR, LOP))
    quote_number("fig:decision_analysis (caption)", "Largest share of samples beyond this limit, $(class_names[s]) panel",
                 pct(maximum(share_beyond_axis[:, column]); digits = 0), pct(maximum(share_beyond_axis[:, column]); digits = 2))
end

for s in (CRACK, POR, LOP)
    miss_cost = E_θ[s][NA] * baseline.fail_fraction[s] * E_c_fail
    quote_number("sect:risk_quant", "$(sentence_case(class_names[s])): contribution of a miss to the automated and hybrid costs",
                 gbp(miss_cost), fixed(miss_cost, 2))
end
quote_number("sect:risk_quant", "Lack of penetration classified as cracking, and cracking as lack of penetration (posterior means)",
             pct(E_θ[LOP][CRACK]; digits = 0) * ", " * pct(E_θ[CRACK][LOP]; digits = 0),
             pct(E_θ[LOP][CRACK]; digits = 2) * ", " * pct(E_θ[CRACK][LOP]; digits = 2))
for (label, mix) in [("equal mix of anomaly types", equal_mix), ("all anomalies porosity", [0.0, 1.0, 0.0]),
                     ("all anomalies cracking", [1.0, 0.0, 0.0]), ("all anomalies lack of penetration", [0.0, 0.0, 1.0])]
    b = manual_breakeven(E_cost, mix)
    quote_number("sect:risk_quant", "Threshold proportion with no anomaly, $label (then $(b.replaced_by))",
                 pct(b.p), pct(b.p; digits = 3))
end

quote_number("not quoted in the paper", "VoPI per radiograph in each scenario (no anomaly, cracking, porosity, lack of penetration)",
             join(["£" * fixed(v, 2) for v in summary_df.vopi_theta], ", "),
             join([fixed(v, 4) * " (standard error " * fixed(se, 4) * ")" for (v, se) in zip(summary_df.vopi_theta, summary_df.vopi_theta_se)], ", "))
quote_number("sect:voi_results", "Proportion with no anomaly at which project VoPI is largest (1% grid)",
             pct(largest_vopi.pr_no_anomaly; digits = 0), "VoPI " * fixed(largest_vopi.vopi_theta, 2))
for p in (largest_vopi.pr_no_anomaly, 0.50, 0.70, 0.90)
    v = prevalence_row(p).vopi_theta
    quote_number("sect:voi_results", "Project VoPI per radiograph, $(pct(p; digits = 0)) of welds with no anomaly",
                 gbp(v), fixed(v, 2))
end

quote_number("sect:sensitivity", "Lowest threshold over the cost cases",
             pct(minimum(cost_cases.breakeven_no_anomaly); digits = 0), pct(minimum(cost_cases.breakeven_no_anomaly)))
quote_number("sect:sensitivity", "Highest threshold over the cost cases",
             pct(maximum(cost_cases.breakeven_no_anomaly); digits = 0), pct(maximum(cost_cases.breakeven_no_anomaly)))
quote_number("sect:sensitivity", "Optimal strategy in every scenario is the same in every cost case",
             ranking_unchanged ? "yes" : "no",
             join(["$(r.group) $(r.case): " * join([r[c] for c in optimal_columns], "/") for r in eachrow(cost_cases)], "; "))
double_fail = sensitivity_row("Expected failure cost", "doubled")
quote_number("tab:sensitivity and tab:alarp", "Threshold and largest project VoPI with the expected failure cost doubled",
             pct(double_fail.breakeven_no_anomaly) * ", " * gbp(double_fail.max_project_vopi))
for (group, case) in [("Independent tests", "images"), ("Number of test welds", "×2"), ("Number of test welds", "×4")]
    r = sensitivity_row(group, case)
    quote_number(group == "Independent tests" ? "sect:sensitivity" : "sect:alarp_example",
                 "Largest project VoPI per radiograph, $(lowercase(group)) $case (threshold $(pct(r.breakeven_no_anomaly)))",
                 gbp(r.max_project_vopi), fixed(r.max_project_vopi, 2))
end
quote_number("sect:sensitivity", "Largest project VoPI per radiograph, baseline",
             gbp(largest_vopi.vopi_theta), fixed(largest_vopi.vopi_theta, 2))

for s in (CRACK, POR, LOP)
    quote_number("sect:alarp_example", "$(sentence_case(class_names[s])): expected failure cost per radiograph (manual, automated, hybrid) with a perfect inspector",
                 join(gbp.(E_cost_failure[s, :]), ", "), join(fixed.(E_cost_failure[s, :], 2), ", "))
end
for p in (0.77, 0.9, 0.95, 0.99)
    quote_number("not quoted in the paper", "Additional cost of manual evaluation over hybrid, divided by its safety benefit, $(pct(p; digits = 0)) of welds with no anomaly",
                 fixed(disproportion_ratio(p, 3), 1), fixed(disproportion_ratio(p, 3), 3))
end
for r in eachrow(sort(inspector_df, :inspector_miss_rate))
    name = replace(string(r.true_state_scenario), "_" => " ")
    quote_number("sect:sensitivity", "Inspector miss probability above which manual is not optimal, $name",
                 pct(r.inspector_miss_rate), pct(r.inspector_miss_rate; digits = 3))
    quote_number("sect:sensitivity", "Posterior mean probability that the model misses $name",
                 pct(r.model_miss_rate), pct(r.model_miss_rate; digits = 3))
end
for r in eachrow(filter(r -> r.group == "Inspector miss probability", sensitivity_df))
    quote_number("sect:sensitivity", "Manual evaluation optimal at some proportion with a $(r.case) inspector miss probability",
                 r.breakeven_no_anomaly > 0 ? "yes" : "no")
end

# uncertain inspector performance
range_pct(r) = pct(r[1]; digits = 0) * " to " * pct(r[2]; digits = 0)
quote_number("sect:inspector", "Range of the inspector miss probability, and its mean", range_pct(inspector_range.q) * ", " * pct(E_q; digits = 0),
             "mean of the sample: " * pct(mean(q_draws); digits = 4))
quote_number("sect:inspector", "Range of the inspector false call probability, and its mean", range_pct(inspector_range.f) * ", " * pct(E_f; digits = 0),
             "mean of the sample: " * pct(mean(f_draws); digits = 4))
quote_number("sect:inspector", "Cost of the repair that follows a false call", gbp(false_call_cost(baseline)))
for s in (CRACK, LOP)
    quote_number("not quoted in the paper", "$(sentence_case(class_names[s])): expected cost of manual, automated and hybrid at the mean inspector performance",
                 join(gbp.(E_cost_inspector[s, :]), ", "), join(fixed.(E_cost_inspector[s, :], 2), ", "))
end
inspector_at(p) = only(filter(r -> isapprox(r.pr_no_anomaly, p; atol = 1e-9), eachrow(inspector_range_df)))
optimal_runs = [(strategy = inspector_range_df.optimal[i], from = inspector_range_df.pr_no_anomaly[i])
                for i in 1:nrow(inspector_range_df) if i == 1 || inspector_range_df.optimal[i] != inspector_range_df.optimal[i - 1]]
quote_number("sect:inspector", "Optimal strategy for a project at the mean inspector performance, by proportion of welds with no anomaly",
             join(["$(r.strategy) from $(pct(r.from; digits = 0))" for r in optimal_runs], ", "))
quote_number("sect:inspector", "Proportion with no anomaly above which hybrid costs less than automated", pct(inspector_crossover),
             pct(inspector_crossover; digits = 3))
for p in (0.0, 0.5)
    quote_number("not quoted in the paper", "Share of the inspector range in which manual evaluation is optimal, $(pct(p; digits = 0)) of welds with no anomaly",
                 pct(inspector_at(p).share_manual; digits = 0), pct(inspector_at(p).share_manual; digits = 2))
    quote_number("sect:inspector", "Miss probability below which manual evaluation is optimal, $(pct(p; digits = 0)) of welds with no anomaly (false call probability $(pct(inspector_range.f[1]; digits = 0)), $(pct(E_f; digits = 0)), $(pct(inspector_range.f[2]; digits = 0)))",
                 join([pct(project_inspector_breakeven(p, f_)) for f_ in (inspector_range.f[1], E_f, inspector_range.f[2])], ", "))
end
last_manual = findlast(>(0), inspector_range_df.share_manual)
quote_number("sect:inspector", "Largest proportion with no anomaly at which manual evaluation is optimal anywhere in the inspector range",
             pct(inspector_range_df.pr_no_anomaly[last_manual]; digits = 0),
             "the threshold with a perfect inspector is " * pct(only(filter(r -> r.group == "Baseline", sensitivity_df)).breakeven_no_anomaly))
for (column, name) in [(:voi_inspector, "inspector performance"), (:voi_model, "model reliability"), (:voi_both, "both")]
    i = argmax(inspector_range_df[!, column])
    quote_number("sect:inspector", "Largest value of perfect information on $name (£ per radiograph), and the proportion with no anomaly at which it occurs",
                 gbp(inspector_range_df[i, column]) * ", " * pct(inspector_range_df.pr_no_anomaly[i]),
                 fixed(inspector_range_df[i, column], 2) * " (standard error " * fixed(inspector_range_df[i, Symbol(column, :_se)], 2) * ")")
end
model_worth_more = filter(r -> r.voi_model > r.voi_inspector, inspector_range_df)
quote_number("sect:inspector", "Proportions with no anomaly at which perfect information on model reliability is worth more than on inspector performance (steps of 0.1% above 95%)",
             pct(minimum(model_worth_more.pr_no_anomaly)) * " to " * pct(maximum(model_worth_more.pr_no_anomaly)))
at_crossover = inspector_at(round(inspector_crossover; digits = 6))
quote_number("sect:inspector", "Value of perfect information on inspector performance, on model reliability and on both where hybrid replaces automated",
             join(gbp.([at_crossover.voi_inspector, at_crossover.voi_model, at_crossover.voi_both]), ", "),
             join(fixed.([at_crossover.voi_inspector, at_crossover.voi_model, at_crossover.voi_both], 2), ", "))
quote_number("sect:inspector", "Value of perfect information on both when no weld has an anomaly", gbp(inspector_at(1.0).voi_both),
             fixed(inspector_at(1.0).voi_both, 4))
below = filter(r -> r.pr_no_anomaly <= 0.9 + 1e-9, inspector_range_df)
quote_number("sect:inspector", "Largest value of perfect information on model reliability up to 90% of welds with no anomaly",
             gbp(maximum(below.voi_model)), fixed(maximum(below.voi_model), 3))
quote_number("sect:inspector", "Value of perfect information on inspector performance at 0%, 50% and 90% of welds with no anomaly",
             join([gbp(inspector_at(p).voi_inspector) for p in (0.0, 0.5, 0.9)], ", "),
             join([fixed(inspector_at(p).voi_inspector, 2) for p in (0.0, 0.5, 0.9)], ", "))

paper_table("Numbers quoted in the text and captions", quoted; alignment = [:l, :l, :r, :r])

paper_table("sect:inspector: expected cost per radiograph (£) at the mean inspector performance (miss $(pct(E_q; digits = 0)), false calls $(pct(E_f; digits = 0)))", DataFrame(
    "True state (scenario)" => sentence_case.(class_names),
    "Manual" => fixed.(E_cost_inspector[:, 1], 0),
    "Automated" => fixed.(E_cost_inspector[:, 2], 0),
    "Hybrid" => fixed.(E_cost_inspector[:, 3], 0),
    "Optimal" => [strategy_names[argmin(E_cost_inspector[s, :])] for s in 1:n_classes],
); alignment = [:l, :r, :r, :r, :l])

# --- Counterfactual and saliency tests ------------------------------------------------------

# calculated by adversarial_tests.jl, and repeated here so that this report is complete
adversarial_summary = joinpath("adversarial", "summary.csv")
if isfile(adversarial_summary)
    adversarial_df = CSV.read(adversarial_summary, DataFrame; types = String)
    paper_table("sect:expl: counterfactual and saliency tests (from adversarial_tests.jl)", DataFrame(
        "Quantity" => adversarial_df.quantity, "Value" => adversarial_df.value); alignment = [:l, :r])
else
    @warn "adversarial/summary.csv not found: run adversarial_tests.jl to add its numbers to paper_tables.md"
end

# --- Not quoted in the paper ----------------------------------------------------------------

paper_table("Not quoted in the paper: Monte Carlo error, and the value of perfect information on reliability and failure cost together (£ per radiograph)", DataFrame(
    "True state (scenario)" => sentence_case.(class_names),
    "VoPI(θ)" => fixed.(summary_df.vopi_theta, 2),
    "Standard error" => fixed.(summary_df.vopi_theta_se, 2),
    "EVPI(θ, C_fail)" => fixed.(summary_df.evpi_theta_and_c_fail, 2),
    "Standard error of the automated cost" => [fixed(std(cost_θ[2][:, s]) / sqrt(n_draws), 2) for s in 1:n_classes],
); alignment = [:l, :r, :r, :r, :r])

close(report)

#############################################################
#
# Outputs for plotting
#
#############################################################

CSV.write("decision_summary.csv", summary_df)
CSV.write("prevalence_curve.csv", prevalence_df)
CSV.write("sensitivity.csv", sensitivity_df)
CSV.write("inspector_breakeven.csv", inspector_df)
CSV.write("inspector_range.csv", inspector_range_df)
CSV.write("inspector_map.csv", inspector_map_df)

keep = 1:n_save

# posterior samples of Pr(predicted | true)
reliability_samples = DataFrame(iteration = collect(keep), chain = 1)
for s in 1:n_classes, p in 1:n_classes
    reliability_samples[!, "Pr($(class_names[p]) | $(class_names[s]))"] = θ[s][p, keep]
end
CSV.write("model_reliability_samples.csv", reliability_samples)

CSV.write("C_fail_samples.csv", DataFrame(:C_fail => c_fail[keep]))

# Per-draw costs, long format. cost_model, cost_hybrid and lowest_cost have C_fail sampled
# alongside θ. The *_theta columns hold C_fail at its mean, and are the ones the value of
# model verification is based on.
manual, automated_θ, hybrid_θ = cost_θ
_, automated_joint, hybrid_joint = cost_joint

comparison_costs_df = vcat([DataFrame(
    iteration = collect(keep),
    chain = 1,
    true_state_scenario = states[s],
    cost_model = automated_joint[keep, s],
    cost_hybrid = hybrid_joint[keep, s],
    cost_manual = manual[keep, s],
    lowest_cost = min.(automated_joint[keep, s], hybrid_joint[keep, s], manual[keep, s]),
    cost_model_theta = automated_θ[keep, s],
    cost_hybrid_theta = hybrid_θ[keep, s],
    lowest_cost_theta = min.(automated_θ[keep, s], hybrid_θ[keep, s], manual[keep, s]),
) for s in 1:n_classes]...)

CSV.write("comparison_costs_.csv", comparison_costs_df)
