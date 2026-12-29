library(gllvmTMB)

args <- commandArgs(TRUE)
runtime <- normalizePath(args[[1L]])
stopifnot(identical(normalizePath(find.package("gllvmTMB")),
                    normalizePath(file.path(runtime, "R-4.5/gllvmTMB"))))
out <- args[[2L]]
dir.create(out, recursive = TRUE, showWarnings = FALSE)

gaussian_data <- read.csv(file.path(runtime, "layout-audit/matched-gaussian.csv"))
names(gaussian_data)[1L] <- "unit"
gaussian_model <- gllvmTMB(
  traits(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
  gaussian_data, unit = "unit", family = gaussian(),
  control = gllvmTMBcontrol(se = FALSE)
)

poisson_data <- read.csv(file.path(runtime, "poisson-training-frame-1229/pin/wide.csv"))
complete <- poisson_data[complete.cases(poisson_data), ]
complete$unit_weights <- 1
complete$near_unit_weights <- 1 + 1e-10
complete$active_weights <- ifelse(complete$unit %% 4L == 1L, 0, 1)
formula <- traits(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = FALSE)
control <- gllvmTMBcontrol(se = FALSE)
pois <- gllvmTMB(formula, complete, unit = "unit", family = poisson(), control = control)
masked <- gllvmTMB(formula, poisson_data, unit = "unit", family = poisson(), control = control,
                   missing = miss_control(response = "include"))
unit <- gllvmTMB(formula, complete, unit = "unit", family = poisson(), control = control,
                 weights = unit_weights)
near <- gllvmTMB(formula, complete, unit = "unit", family = poisson(), control = control,
                 weights = near_unit_weights)
active <- gllvmTMB(formula, complete, unit = "unit", family = poisson(), control = control,
                   weights = active_weights)
poisson_data$unit_weights <- 1
masked_unit <- gllvmTMB(formula, poisson_data, unit = "unit", family = poisson(),
                        control = control, weights = unit_weights,
                        missing = miss_control(response = "include"))
stopifnot(!masked_unit$likelihood_weights$active)
stopifnot(!near$likelihood_weights$active, !unit$likelihood_weights$active,
          active$likelihood_weights$active)

expected <- data.frame(trait = character(), cutpoint_index = integer(),
                       cutpoint_label = character(), tau_estimate = double(), tau_se = double())
for (fit in list(gaussian_model, pois, masked, masked_unit, unit, near)) {
  for (quiet in c(FALSE, TRUE)) {
    result <- withCallingHandlers(extract_cutpoints(fit, quiet = quiet),
                                   message = function(m) stop(conditionMessage(m)),
                                   warning = function(w) stop(conditionMessage(w)))
    stopifnot(identical(result, expected))
  }
}
err <- tryCatch(extract_cutpoints(active), error = identity)
stopifnot(inherits(err, "gllvmTMB_weighted_inference_unsupported"))

prior_data <- read.csv(file.path(runtime, "prior-replay/pin/panel.csv"))
names(prior_data)[names(prior_data) == "response"] <- "trait"
prior <- data.frame(prior = "normal(0,0.6)", class = "fixef", dpar = "mu",
                    coef = "traita", scale = "link")
prior_fit <- suppressWarnings(gllvmTMB(
  value ~ 0 + trait, prior_data, unit = "unit", trait = "trait", family = gaussian(),
  control = gllvmTMBcontrol(priors = prior, se = FALSE, n_init = 1L)
))
stopifnot(inherits(tryCatch(extract_cutpoints(prior_fit), error = identity),
                   "gllvmTMB_fixed_prior_inference_unsupported"))
stopifnot(inherits(tryCatch(extract_cutpoints(lm(value ~ unit, prior_data)), error = identity),
                   "error"))

aghq_data <- read.csv(file.path(runtime, "aghq-profile-paired-1229/counts.csv"))
aghq_control <- gllvmTMBcontrol(aghq = 15L, aghq_ridge = Inf, se = FALSE)
ordinary_aghq <- gllvmTMB(
  traits(t1, t2, t3) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
  aghq_data, unit = "unit", family = poisson(), control = aghq_control
)
nested_aghq <- gllvmTMB(
  traits(t1, t2, t3) ~ 1 + latent(1 | unit, d = 1, unique = TRUE),
  aghq_data, unit = "unit", family = poisson(), control = aghq_control
)
stopifnot(isTRUE(ordinary_aghq$aghq$converged),
          as.integer(ordinary_aghq$aghq$k) == 15L, as.integer(nested_aghq$aghq$k) == 15L,
          !isTRUE(ordinary_aghq$aghq$nested_poisson), isTRUE(ordinary_aghq$aghq$used),
          isTRUE(nested_aghq$aghq$converged), isTRUE(nested_aghq$aghq$nested_poisson),
          identical(extract_cutpoints(ordinary_aghq), expected))
nested_err <- tryCatch(extract_cutpoints(nested_aghq), error = identity)
stopifnot(inherits(nested_err, "gllvmTMB_aghq_inference_unsupported"))
cat("Ordinary Poisson AGHQ returns empty cutpoints; nested AGHQ refuses.
")

write.table(data.frame(name = names(expected), type = vapply(expected, typeof, "")),
            file.path(out, "r-schema.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
cat("Pinned R typed empty cutpoint table, weight and prior admission passed\n")
