# Generates the figures of the classifier and the decision analysis in the paper, from the
# outputs of train_classifier.jl and model_reliability_probabilistic_costs.jl:
#
#   paper/Figures/cnn_metrics.pdf         (from classifier/grouped_fold*/training_history.csv)
#   paper/Figures/model_reliability.pdf   (from model_reliability_samples.csv)
#   paper/Figures/decision_analysis.pdf   (from comparison_costs_.csv)
#   paper/Figures/prevalence.pdf          (from prevalence_curve.csv)
#   paper/Figures/inspector_range.pdf     (from inspector_map.csv and inspector_range.csv)
#   paper/Figures/counterfactual.pdf      (from adversarial/image_maps.csv and counterfactual_history.csv,
#                                          written by adversarial_tests.jl)
#   paper/Figures/counterfactual_sample.pdf  (from adversarial/counterfactual_tests.csv)
#   paper/Figures/saliency_maps.pdf       (from adversarial/image_maps.csv)
#
# Run from the repository root:  Rscript weld_classification/plots_decision_analysis.R
#
# Styling follows the plotting code in archive/2025-05-16_d7d560ec/plots.R.

library(tidyverse)

font <- "Atkinson Hyperlegible"
figure_dir <- "paper/Figures"
x_axis_limit <- 10000  # upper limit of the cost axis in the damage-state panels, £

paper_theme <- function() {
  ggthemes::theme_base(base_size = 10, base_family = font) +
    theme(plot.background = element_rect(fill = NA, color = NA),
          panel.background = element_rect(fill = NA, color = NA),
          legend.box.background = element_rect(fill = NA, color = NA),
          legend.text = element_text(size = 7.5),
          legend.key.spacing.x = unit(4, "pt"),
          legend.box.spacing = unit(4, "pt"),
          legend.position = "top",
          plot.margin = margin(t = 5, r = 15, b = 5, l = 5, unit = "pt"))
}

pounds <- scales::label_dollar(prefix = "£")

# The quartz device finds fonts installed on macOS. Elsewhere, cairo_pdf does.
pdf_device <- if (capabilities("aqua")) {
  function(filename, ...) grDevices::quartz(file = filename, type = "pdf", ...)
} else {
  grDevices::cairo_pdf
}

# geom_raster is not used in this script: the quartz pdf device draws raster images upside
# down (R 4.6.2). Tiles are drawn instead, outlined in their own colour so that no gaps show.
geom_cells <- function() geom_tile(mapping = aes(colour = after_scale(fill)), linewidth = 0.1)

save_figure <- function(name, plot) {
  ggsave(filename = file.path(figure_dir, name), plot = plot,
         width = 6, height = 4, device = pdf_device)
}

tidy_state <- function(x) gsub(pattern = "_", replacement = " ", x = x)

class_names <- c("no anomaly", "cracking", "porosity", "lack of penetration")

##########################################################
#
# Training of the classifier
#
##########################################################

# One line per training run. Each run holds out a different group of welds for testing,
# and its validation set is a further group of welds that it is not trained on.
training <- list.files("weld_classification/classifier", pattern = "^grouped_fold[0-9]+$", full.names = TRUE) |>
  map(\(dir) read_csv(file.path(dir, "training_history.csv"), show_col_types = FALSE) |>
        mutate(run = str_extract(dir, "[0-9]+$"))) |>
  list_rbind()

training_series <- list(
  geom_line(),
  geom_point(shape = 21, fill = "white", size = 1),
  scale_colour_viridis_d(end = 0.9))

training_loss_plot <- ggplot(data = training, mapping = aes(x = epoch, y = train_loss, colour = run)) +
  training_series +
  labs(x = NULL, y = "training loss\n(cross entropy)", colour = "training run") +
  paper_theme() +
  theme(axis.text.x = element_blank(), axis.ticks.x = element_blank())

validation_accuracy_plot <- ggplot(data = training, mapping = aes(x = epoch, y = validation_accuracy, colour = run)) +
  training_series +
  geom_hline(mapping = aes(yintercept = 1 / length(class_names), linetype = "random classification")) +
  scale_linetype_manual(values = c(2)) +
  scale_y_continuous(labels = scales::label_percent(), limits = c(0, 1)) +
  labs(x = "training epoch", y = "validation set\naccuracy", linetype = "") +
  guides(colour = "none") +
  paper_theme() +
  theme(legend.position = "inside", legend.position.inside = c(0.8, 0.12),
        legend.background = element_rect(fill = NA, color = NA))

ggsave(filename = file.path(figure_dir, "cnn_metrics.pdf"),
       plot = patchwork::wrap_plots(training_loss_plot, validation_accuracy_plot, ncol = 1),
       width = 6, height = 4.5, device = pdf_device)

##########################################################
#
# Posterior distributions of model reliability
#
##########################################################

reliability <- read_csv("weld_classification/model_reliability_samples.csv", show_col_types = FALSE) |>
  pivot_longer(cols = -c(iteration, chain), names_to = "probability", values_to = "value") |>
  mutate(predicted_class = str_match(probability, "^Pr\\((.+) \\| ")[, 2],
         true_class = str_match(probability, " \\| (.+)\\)$")[, 2]) |>
  mutate(outcome = if_else(true_class == predicted_class, "correct classification", "incorrect classification"),
         true_class = factor(true_class, levels = class_names),
         predicted_class = factor(predicted_class, levels = class_names))

reliability_plot <- ggplot(data = reliability) +
  geom_histogram(mapping = aes(x = value, y = after_stat(density), alpha = outcome),
                 binwidth = 0.025, boundary = 0, fill = "black") +
  scale_alpha_manual(values = c(4/5, 1/3)) +
  scale_x_continuous(breaks = c(0, 0.5, 1), labels = c("0", "0.5", "1")) +
  coord_cartesian(xlim = c(0, 1)) +
  facet_grid(true_class ~ predicted_class, scales = "free_y",
             labeller = labeller(true_class = \(x) paste("true:", str_wrap(x, 12)),
                                 predicted_class = \(x) paste("pred:", str_wrap(x, 12)))) +
  labs(alpha = "", x = "classification probability", y = "posterior density") +
  paper_theme() +
  theme(axis.text.y = element_blank(), axis.ticks.y = element_blank(),
        strip.text = element_text(size = 7))

ggsave(filename = file.path(figure_dir, "model_reliability.pdf"), plot = reliability_plot,
       width = 6, height = 5, device = pdf_device)

##########################################################
#
# Cost distributions by strategy and true damage state
#
##########################################################

# cost_model and cost_hybrid are one value per joint draw of the model
# reliability parameters and the failure cost.
scenarios <- read_csv("weld_classification/comparison_costs_.csv", show_col_types = FALSE) |>
  mutate(true_state_scenario = tidy_state(true_state_scenario))

method_labels <- c(
  cost_model = "automated classification \nusing complex model",
  cost_hybrid = "hybrid strategy, sending models \npredicted cracks and lack of \npenetration to a manual inspector"
)
manual_label <- "manual classification \nusing inspectors"

manual_tbl <- scenarios |>
  distinct(true_state_scenario, cost_manual) |>
  mutate(method = manual_label)

costs_long <- scenarios |>
  pivot_longer(cols = c(cost_model, cost_hybrid), names_to = "method", values_to = "cost") |>
  mutate(method = factor(method_labels[method], levels = method_labels))

# Histogram densities are computed by hand so that they are relative to all
# draws. The cost axis stops at x_axis_limit, and the draws beyond it are
# counted in the denominator rather than dropped, so the bars in a panel
# integrate to the share of draws that the panel shows.
n_bins <- 20

panel_range <- costs_long |>
  group_by(true_state_scenario) |>
  summarise(lower = min(cost, cost_manual),
            upper = min(x_axis_limit, max(cost, cost_manual)),
            .groups = "drop") |>
  mutate(bin_width = (upper - lower) / n_bins)

histogram_tbl <- costs_long |>
  left_join(panel_range, by = "true_state_scenario") |>
  group_by(true_state_scenario, method) |>
  mutate(n_draws = n()) |>
  filter(cost <= upper) |>
  mutate(bin = pmin(floor((cost - lower) / bin_width), n_bins - 1)) |>
  group_by(true_state_scenario, method, bin, lower, bin_width, n_draws) |>
  summarise(count = n(), .groups = "drop") |>
  mutate(xmin = lower + bin * bin_width,
         xmax = xmin + bin_width,
         density = count / (n_draws * bin_width))

share_beyond_axis <- costs_long |>
  left_join(panel_range, by = "true_state_scenario") |>
  group_by(true_state_scenario, method) |>
  summarise(share_beyond_axis = mean(cost > upper), .groups = "drop")
print(share_beyond_axis)

decision_analysis_plot <- ggplot() +
  geom_rect(data = histogram_tbl,
            mapping = aes(xmin = xmin, xmax = xmax, ymin = 0, ymax = density, fill = method),
            alpha = 2/5, col = "black", linewidth = 1/8) +
  geom_vline(data = manual_tbl,
             mapping = aes(xintercept = cost_manual, linetype = method)) +
  facet_wrap(facets = ~true_state_scenario, scales = "free") +
  labs(fill = "", linetype = "",
       x = "quality assurance cost per radiograph", y = "probability density") +
  scale_x_continuous(labels = pounds) +
  scale_y_continuous(labels = scales::label_scientific(digits = 2)) +
  scale_fill_viridis_d() +
  scale_linetype_manual(values = c(2)) +
  paper_theme()

save_figure("decision_analysis.pdf", decision_analysis_plot)

##########################################################
#
# Project level: expected cost and value of perfect model
# verification against the proportion of welds with no anomaly
#
##########################################################

strategy_labels <- c(manual = "manual", automated = "fully automated", hybrid = "hybrid")
# manual evaluation is dashed, as in the figure of the costs by damage state
strategy_linetypes <- setNames(c("dashed", "solid", "dotted"), strategy_labels)

prevalence <- read_csv("weld_classification/prevalence_curve.csv", show_col_types = FALSE) |>
  filter(pr_no_anomaly >= 0.5)

project_cost_tbl <- prevalence |>
  pivot_longer(cols = c(manual, automated, hybrid), names_to = "strategy", values_to = "cost") |>
  mutate(strategy = factor(strategy_labels[strategy], levels = strategy_labels))

project_cost_plot <- ggplot(data = project_cost_tbl,
                            mapping = aes(x = pr_no_anomaly, y = cost, linetype = strategy)) +
  geom_line(linewidth = 0.6) +
  scale_linetype_manual(values = strategy_linetypes) +
  scale_x_continuous(labels = scales::label_percent()) +
  scale_y_continuous(labels = pounds) +
  labs(linetype = "", x = NULL, y = "expected cost\nper radiograph") +
  paper_theme() +
  theme(axis.text.x = element_blank(), legend.key.width = unit(24, "pt"))

project_vopi_plot <- ggplot(data = prevalence, mapping = aes(x = pr_no_anomaly, y = vopi_theta)) +
  geom_area(fill = "grey90", col = "black", linewidth = 0.4) +
  scale_x_continuous(labels = scales::label_percent()) +
  scale_y_continuous(labels = pounds) +
  labs(x = "proportion of welds with no anomaly",
       y = "value of perfect model\nverification per radiograph") +
  paper_theme()

library(patchwork)

prevalence_plot <- project_cost_plot / project_vopi_plot

ggsave(filename = file.path(figure_dir, "prevalence.pdf"), plot = prevalence_plot,
       width = 6, height = 5, device = pdf_device)

##########################################################
#
# Uncertain inspector performance: the optimal strategy against
# the inspector miss probability, and the value of perfect
# information on the inspector and on the model
#
##########################################################

# The regions of the map are drawn with textures and not colours, so that the figure reads in
# black and white. The textures are built in the units of the page (map_aspect is the width of
# the panel over its height), so that the hatching is at 45 degrees.
strategy_textures <- c(manual = "none", automated = "dots", hybrid = "crosshatch")
texture_shapes <- c(none = 0, crosshatch = 4, dots = 16, hatch = 47)   # carries the texture to the legend key
map_aspect <- 1.98
hatch_spacing <- 0.035   # between hatching lines, as a fraction of the height of the panel
dot_spacing <- 0.07      # between dots, as a fraction of the height of the panel

# inspector_map.csv holds the expected cost of each strategy at the four corners of the map.
# The expected cost is linear in the proportion of welds with no anomaly and in the miss
# probability, so the costs on a fine grid follow from the corners.
map_corners <- read_csv("weld_classification/inspector_map.csv", show_col_types = FALSE) |>
  arrange(pr_no_anomaly, q)
max_q <- max(map_corners$q)
map_p <- seq(from = 0, to = 1, length.out = 1001)
map_q <- seq(from = 0, to = max_q, length.out = 601)

# rows are miss probabilities and columns are proportions of welds with no anomaly
map_cost <- function(strategy) {
  corner <- map_corners[[strategy]]   # in the order (p, q) = (0, 0), (0, max), (1, 0), (1, max)
  outer(X = map_q / max_q, Y = map_p, FUN = function(v, u) {
    (1 - u) * (1 - v) * corner[1] + (1 - u) * v * corner[2] + u * (1 - v) * corner[3] + u * v * corner[4]
  })
}
map_costs <- lapply(setNames(names(strategy_textures), names(strategy_textures)), map_cost)
map_lowest <- do.call(pmin, map_costs)

# the region in which a strategy is optimal, as a polygon in the units of the page
strategy_region <- function(strategy) {
  optimal <- 1 * (map_costs[[strategy]] == map_lowest)
  isoband::isobands(x = map_p * map_aspect, y = map_q / max_q, z = optimal, levels_low = 0.5, levels_high = 1.5) |>
    isoband::iso_to_sfg() |>
    sf::st_sfc() |>
    sf::st_make_valid()
}

hatch_lines <- function(direction) {
  offsets <- seq(from = -map_aspect, to = 1 + map_aspect, by = hatch_spacing * sqrt(2))
  lapply(offsets, function(offset) {
    sf::st_linestring(rbind(c(0, offset), c(map_aspect, offset + direction * map_aspect)))
  }) |> sf::st_sfc()
}

dot_grid <- function() {
  rows <- seq(from = dot_spacing / 2, to = 1, by = dot_spacing * sqrt(3) / 2)
  lapply(seq_along(rows), function(i) {
    tibble(x = seq(from = dot_spacing * (0.5 + 0.5 * (i %% 2)), to = map_aspect, by = dot_spacing), y = rows[i])
  }) |> bind_rows() |> sf::st_as_sf(coords = c("x", "y")) |> sf::st_geometry()
}

# the lines in a set of geometries, each as a single line (where a hatching line only touches
# a region, the intersection of the two is a point, which is left out)
line_list <- function(geometries) {
  unlist(lapply(geometries, function(geometry) {
    if (inherits(geometry, "LINESTRING")) list(geometry)
    else if (inherits(geometry, "MULTILINESTRING")) lapply(geometry, sf::st_linestring)
    else if (inherits(geometry, "GEOMETRYCOLLECTION")) line_list(geometry)
    else list()
  }), recursive = FALSE)
}

# coordinates of a set of geometries, in the units of the axes, with one "piece" per line or ring
page_to_axes <- function(geometry, strategy) {
  coordinates <- sf::st_coordinates(geometry)
  pieces <- coordinates[, setdiff(colnames(coordinates), c("X", "Y")), drop = FALSE]
  tibble(pr_no_anomaly = coordinates[, "X"] / map_aspect, q = coordinates[, "Y"] * max_q,
         piece = if (ncol(pieces) > 0) paste(strategy, do.call(paste, as.data.frame(pieces))) else strategy,
         strategy = strategy)
}

region_texture <- function(strategy) {
  region <- strategy_region(strategy)
  texture <- strategy_textures[[strategy]]
  directions <- switch(texture, crosshatch = c(1, -1), hatch = 1, numeric(0))
  lines <- lapply(directions, function(direction) {
    pieces <- sf::st_sfc(line_list(sf::st_intersection(hatch_lines(direction), region)))
    page_to_axes(pieces, strategy) |> mutate(piece = paste(piece, direction))
  }) |> bind_rows()
  dots <- if (texture == "dots") page_to_axes(sf::st_intersection(dot_grid(), region), strategy) else tibble()
  outline <- page_to_axes(sf::st_cast(sf::st_boundary(region), to = "MULTILINESTRING"), strategy)
  list(lines = lines, dots = dots, outline = outline)
}

map_textures <- lapply(names(strategy_textures), region_texture)
map_layer <- function(layer) bind_rows(lapply(map_textures, function(texture) texture[[layer]]))

# legend key showing the texture of a strategy
draw_key_texture <- function(data, params, size) {
  texture <- names(texture_shapes)[match(data$shape, texture_shapes)]
  line <- function(x0, y0, x1, y1) {
    grid::segmentsGrob(x0 = x0, y0 = y0, x1 = x1, y1 = y1, gp = grid::gpar(lwd = 0.6, lineend = "butt"))
  }
  rising <- line(x0 = c(0, 0, 0.5), y0 = c(0.5, 0, 0), x1 = c(0.5, 1, 1), y1 = c(1, 1, 0.5))
  falling <- line(x0 = c(0, 0, 0.5), y0 = c(0.5, 1, 1), x1 = c(0.5, 1, 1), y1 = c(0, 0, 0.5))
  dots <- grid::pointsGrob(x = c(0.25, 0.75, 0.5, 0.25, 0.75), y = c(0.2, 0.2, 0.5, 0.8, 0.8), pch = 16,
                           size = grid::unit(1.2, "pt"), default.units = "npc")
  marks <- switch(texture, crosshatch = grid::gList(rising, falling), hatch = grid::gList(rising),
                  dots = grid::gList(dots), grid::gList())
  grid::grobTree(marks, grid::rectGrob(gp = grid::gpar(col = "black", fill = NA, lwd = 0.8)))
}

# the legend labels are broken over two lines, to leave more width for the panels
map_legend <- tibble(strategy = factor(strategy_labels, levels = strategy_labels),
                     texture = strategy_textures[names(strategy_labels)])

inspector_map_plot <- ggplot(mapping = aes(x = pr_no_anomaly, y = q)) +
  geom_path(data = map_layer("lines"), mapping = aes(group = piece), linewidth = 0.25) +
  geom_point(data = map_layer("dots"), shape = 16, size = 0.4, stroke = 0) +
  geom_path(data = map_layer("outline"), mapping = aes(group = piece), linewidth = 0.4) +
  geom_point(data = map_legend, mapping = aes(x = 0.5, y = max_q / 2, shape = strategy), alpha = 0,
             key_glyph = draw_key_texture) +
  scale_shape_manual(values = setNames(texture_shapes[map_legend$texture], map_legend$strategy),
                     labels = function(label) sub(pattern = " ", replacement = "\n", x = label)) +
  scale_x_continuous(labels = scales::label_percent(), expand = c(0, 0), limits = c(0, 1)) +
  scale_y_continuous(labels = scales::label_percent(), breaks = c(0, 0.1, 0.2, 0.3), expand = c(0, 0),
                     limits = c(0, max_q)) +
  labs(title = "(a) optimal strategy", shape = NULL, x = NULL, y = "probability that an\ninspector misses an anomaly") +
  paper_theme() +
  theme(axis.text.x = element_blank(), legend.key.size = unit(12, "pt"), legend.key.spacing.y = unit(4, "pt"),
        legend.position = "right",
        plot.title = element_text(size = 9, face = "plain", hjust = 0))

information_labels <- c(voi_inspector = "inspector\nperformance", voi_model = "model\nreliability", voi_both = "both")

inspector_voi_tbl <- read_csv("weld_classification/inspector_range.csv", show_col_types = FALSE) |>
  pivot_longer(cols = all_of(names(information_labels)), names_to = "information", values_to = "value") |>
  mutate(information = factor(information_labels[information], levels = information_labels))

inspector_voi_plot <- ggplot(data = inspector_voi_tbl,
                             mapping = aes(x = pr_no_anomaly, y = value, linetype = information)) +
  geom_line(linewidth = 0.6) +
  scale_linetype_manual(values = setNames(c(1, 2, 3), information_labels)) +
  scale_x_continuous(labels = scales::label_percent(), expand = c(0, 0)) +
  scale_y_continuous(labels = pounds) +
  labs(title = "(b) value of information", linetype = "information on", x = "proportion of welds with no anomaly",
       y = "expected value of perfect\ninformation, per radiograph") +
  paper_theme() +
  theme(legend.position = "right", legend.key.width = unit(24, "pt"), legend.key.spacing.y = unit(4, "pt"),
        legend.title = element_text(size = 7.5),
        plot.title = element_text(size = 9, face = "plain", hjust = 0),
        legend.background = element_rect(fill = NA, color = NA))

ggsave(filename = file.path(figure_dir, "inspector_range.pdf"), plot = inspector_map_plot / inspector_voi_plot,
       width = 6, height = 5, device = pdf_device)

##########################################################
#
# Counterfactual and saliency tests
#
##########################################################

# one row per pixel of the image
image_maps <- read_csv("weld_classification/adversarial/image_maps.csv", show_col_types = FALSE)

map_panel <- function(value, title) {
  ggplot(data = image_maps, mapping = aes(x = column, y = row, fill = .data[[value]])) +
    geom_cells() +
    scale_y_reverse() +
    coord_fixed(expand = FALSE) +
    labs(title = title, fill = NULL) +
    theme_void(base_size = 9, base_family = font) +
    theme(plot.title = element_text(size = 8, margin = margin(b = 4)),
          plot.margin = margin(t = 2, r = 4, b = 2, l = 4, unit = "pt"),
          legend.position = "bottom", legend.key.height = unit(6, "pt"), legend.key.width = unit(22, "pt"),
          legend.text = element_text(size = 7))
}

# grey levels outside [0, 1], which a counterfactual can contain, are drawn as black or white
grey_scale <- scale_fill_gradient(low = "black", high = "white", limits = c(0, 1), oob = scales::squish, guide = "none")
saliency_scale <- scale_fill_viridis_c(limits = c(0, 1), breaks = c(0, 0.5, 1))

# the image in panels (a) to (c) is the one that adversarial_tests.jl wrote to image_maps.csv
figure_image <- read_csv("weld_classification/adversarial/summary.csv", show_col_types = FALSE) |>
  filter(quantity == "Image in the figures") |>
  pull(value)

# probabilities of the true class and the target class at each step of the search for that
# image (the file also holds the other two classes, which are not drawn)
search_classes <- c("lack of penetration", "no anomaly")
search_history <- read_csv("weld_classification/adversarial/counterfactual_history.csv", show_col_types = FALSE) |>
  pivot_longer(cols = -step, names_to = "class", values_to = "probability") |>
  filter(class %in% search_classes) |>
  mutate(class = factor(class, levels = search_classes))

# the search ends at the first step at which the target class has the highest probability
class_change <- search_history |> filter(step == max(step), class == "no anomaly")

class_linetypes <- setNames(c("dashed", "solid"), search_classes)

search_panel <- ggplot(data = search_history, mapping = aes(x = step, y = probability)) +
  geom_line(mapping = aes(linetype = class), linewidth = 0.6) +
  geom_point(data = class_change, shape = 21, fill = "white", size = 2.2) +
  annotate(geom = "segment", x = class_change$step, xend = class_change$step,
           y = class_change$probability + 0.04, yend = 0.62, linewidth = 0.3) +
  annotate(geom = "text", x = class_change$step, y = 0.64, hjust = 1, vjust = 0, size = 2.6, family = font,
           lineheight = 0.95,
           label = paste0("predicted class changes\nto 'no anomaly' (step ", class_change$step, ")")) +
  scale_linetype_manual(values = class_linetypes) +
  scale_x_continuous(expand = expansion(mult = c(0.01, 0.03))) +
  scale_y_continuous(labels = scales::label_percent(), limits = c(0, 1), breaks = c(0, 0.25, 0.5, 0.75, 1)) +
  labs(title = "(d) class probabilities during the search",
       x = "gradient step", y = "probability given\nby the model", linetype = NULL) +
  paper_theme() +
  theme(plot.title = element_text(size = 8, face = "plain", hjust = 0, margin = margin(b = 4)),
        axis.title = element_text(size = 8), axis.text = element_text(size = 7.5),
        legend.position = "bottom", legend.key.width = unit(26, "pt"))

counterfactual_plot <- patchwork::wrap_plots(
  patchwork::wrap_plots(
    map_panel("original", "(a) original image") + grey_scale,
    map_panel("counterfactual", "(b) counterfactual") + grey_scale,
    map_panel("difference", "(c) change in grey level, (b) - (a)") +
      scale_fill_gradient2(low = "firebrick", mid = "white", high = "forestgreen"),
    nrow = 1),
  search_panel,
  ncol = 1, heights = c(1, 0.7))

ggsave(filename = file.path(figure_dir, "counterfactual.pdf"), plot = counterfactual_plot,
       width = 6, height = 5, device = pdf_device)

# The sample of images that the search was applied to, one row per image: the units of the
# last hidden layer that are active (output greater than zero) for the original image and
# for the changed image. The classifier is the same for both: only the image differs.
unit_labels <- c(hidden_units_active_before = "original image", hidden_units_active_after = "image after the search")

counterfactual_tests <- read_csv("weld_classification/adversarial/counterfactual_tests.csv", show_col_types = FALSE) |>
  mutate(outcome = if_else(counterfactual_found, "counterfactual found", "no counterfactual found"),
         outcome = paste0(outcome, " (", n(), " images)"), .by = counterfactual_found) |>
  arrange(outcome, hidden_units_active_after, hidden_units_active_before) |>
  mutate(image = row_number(), .by = outcome)

sample_units <- counterfactual_tests |>
  pivot_longer(cols = all_of(names(unit_labels)), names_to = "when", values_to = "active_units") |>
  mutate(when = factor(unit_labels[when], levels = unit_labels))

sample_plot <- ggplot(data = counterfactual_tests, mapping = aes(y = image)) +
  geom_segment(mapping = aes(x = hidden_units_active_before, xend = hidden_units_active_after, yend = image),
               colour = "grey60", linewidth = 0.4) +
  geom_point(data = sample_units, mapping = aes(x = active_units, shape = when, fill = when, size = when)) +
  geom_text(data = counterfactual_tests |> filter(file == figure_image),
            mapping = aes(x = pmax(hidden_units_active_before, hidden_units_active_after) + 0.8),
            label = "*", size = 4, vjust = 0.75, family = font) +
  facet_wrap(facets = vars(outcome), nrow = 1, scales = "free_y") +
  scale_shape_manual(values = c(21, 21)) +
  scale_fill_manual(values = c("white", "black")) +
  scale_size_manual(values = c(2.6, 1.5)) +
  scale_x_continuous(limits = c(0, NA), breaks = scales::breaks_width(1)) +   # the counts are whole numbers
  scale_y_continuous(expand = expansion(add = 0.8)) +
  labs(x = "units of the last hidden layer that are active for the image (of 512)",
       y = "one row for each image", shape = NULL, fill = NULL, size = NULL) +
  paper_theme() +
  theme(axis.title = element_text(size = 8), axis.text.x = element_text(size = 6.5),
        axis.text.y = element_blank(), axis.ticks.y = element_blank(),
        strip.text = element_text(size = 8, hjust = 0),
        panel.grid.major.x = element_line(colour = "grey90", linewidth = 0.3),
        legend.position = "top")

ggsave(filename = file.path(figure_dir, "counterfactual_sample.pdf"), plot = sample_plot,
       width = 6, height = 3.2, device = pdf_device)

saliency_plot <- patchwork::wrap_plots(
  map_panel("original", "(a) original image") + grey_scale,
  map_panel("saliency", "(b) gradient of the class score") + saliency_scale,
  map_panel("grad_cam", "(c) Grad-CAM") + saliency_scale,
  nrow = 1)

ggsave(filename = file.path(figure_dir, "saliency_maps.pdf"), plot = saliency_plot,
       width = 6, height = 2.6, device = pdf_device)
