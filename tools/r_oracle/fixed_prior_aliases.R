library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
preferred <- "--responses" %in% args
stopifnot(as.character(getRversion()) == "4.5.3")
emit <- function(rows, name) {
  write.table(rows, file.path(out, paste0(name, ".tsv")), sep = "\t", quote = FALSE, row.names = FALSE)
}

set.seed(122601L)
n <- 240L
response_names <- c("a", "b", "c")
levels <- c("open", "dense canopy", "scrub")
habitat <- factor(rep(levels, length.out = n), levels = levels)
x <- as.numeric(scale(rnorm(n))) * .5
d <- data.frame(unit = rep(seq_len(n), each = 3L),
                response = rep(response_names, n),
                habitat = rep(habitat, each = 3L), x = rep(x, each = 3L))
d$trait <- d$response
design <- model.matrix(~ 0 + response + habitat * x, d)
truth <- c(-.45, .25, -.15, .7, -.35, .4, .55, -.8)
stopifnot(identical(colnames(design), c("responsea", "responseb", "responsec",
          "habitatdense canopy", "habitatscrub", "x", "habitatdense canopy:x", "habitatscrub:x")))
d$value <- rbinom(nrow(d), 1L, plogis(design %*% truth))
targets <- c("habitatdense canopy", "habitatdense canopy:x", "habitatscrub:x")
priors <- fixed_effect_priors("logit", slopes = targets, standardized = TRUE, slope_scale = .85)
control <- gllvmTMBcontrol(fixed_effect_priors = priors, se = FALSE, n_init = 1L,
                          optimizer = "optim", optArgs = list(method = "BFGS", control = list(reltol = 1e-14)))
fit <- if (preferred) {
  gllvmTMB(value ~ 0 + response + habitat * x, data = d, response = "response", unit = "unit",
           family = binomial(), control = control)
} else {
  gllvmTMB(value ~ 0 + trait + habitat * x, data = d, trait = "trait", unit = "unit",
           family = binomial(), control = control)
}

estimated <- coef(fit)
names(estimated) <- sub("^trait", "response", names(estimated))
selected <- match(targets, names(estimated))
nll <- -sum(dnorm(estimated[selected], priors$mean, priors$sd, log = TRUE))
ll <- suppressWarnings(as.numeric(logLik(fit)))
stopifnot(fit$opt$convergence == 0L, identical(names(estimated), colnames(design)),
          abs(fit$objective_components$fixed_effect_prior_nll - nll) < 1e-10,
          abs(fit$opt$objective + ll - nll) < 1e-9)
emit(data.frame(coefficient = names(estimated), estimate = unname(estimated), truth), "fixed")
emit(data.frame(loglik = ll, prior_nll = nll, objective = fit$opt$objective), "objective")
emit(data.frame(unit = seq_len(n), x = sprintf("%.17g", x), habitat,
                as.data.frame(t(matrix(d$value, nrow = 3L)))), "data")
selected <- predict(fit, type = "response")
label <- if ("response" %in% names(selected)) selected$response else selected$trait
emit(data.frame(unit = selected$unit, response = label, probability = selected$est), "predict")
emit(priors, "prior")

for (target in c("all", " x ")) {
  bad <- data.frame(coefficient = target, mean = 0, sd = 1)
  bad_control <- gllvmTMBcontrol(fixed_effect_priors = bad, se = FALSE, n_init = 1L)
  outcome <- tryCatch(
    if (preferred) {
      gllvmTMB(value ~ 0 + response + habitat * x, data = d, response = "response", unit = "unit",
               family = binomial(), control = bad_control)
    } else {
      gllvmTMB(value ~ 0 + trait + habitat * x, data = d, trait = "trait", unit = "unit",
               family = binomial(), control = bad_control)
    },
    error = identity
  )
  stopifnot(inherits(outcome, "error"),
            grepl("distinct column", conditionMessage(outcome), fixed = TRUE))
}
