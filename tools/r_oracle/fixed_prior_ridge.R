library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
preferred <- "--responses" %in% args
stopifnot(as.character(getRversion()) == "4.5.3")
emit <- function(rows, name) {
  write.table(rows, file.path(out, paste0(name, ".tsv")), sep = "\t", quote = FALSE, row.names = FALSE)
}

set.seed(122602L)
n <- 220L
x <- as.numeric(scale(rnorm(n))) * .5
labels <- c("a", "b", "c")
intercepts <- c(-.45, .25, -.15)
continuous <- matrix(intercepts + rnorm(3L*n, sd = .6), nrow = 3L)
binary <- matrix(rbinom(3L*n, 1, plogis(intercepts + rep(.75*x, each = 3L))), nrow = 3L)
emit(data.frame(unit = seq_len(n), x = sprintf("%.17g", x),
                as.data.frame(t(apply(continuous, c(1L, 2L), function(y) sprintf("%.17g", y)))),
                as.data.frame(t(binary))), "data")

d <- data.frame(unit = rep(seq_len(n), each = 3L), response = rep(labels, n),
                gaussian = as.vector(continuous), binomial = as.vector(binary), x = rep(x, each = 3L))
d$trait <- d$response
intercept_names <- paste0(if (preferred) "response" else "trait", labels)
for (family_name in c("gaussian", "binomial")) {
  gaussian_model <- family_name == "gaussian"
  form <- if (preferred) {
    if (gaussian_model) gaussian ~ 0 + response else binomial ~ 0 + response + x
  } else {
    if (gaussian_model) gaussian ~ 0 + trait else binomial ~ 0 + trait + x
  }
  targets <- if (gaussian_model) intercept_names[c(2, 1, 3)] else c("x", intercept_names)
  priors <- data.frame(coefficient = targets,
                       mean = if (gaussian_model) c(0, -.3, .15) else c(0, -.3, .15, 0),
                       sd = if (gaussian_model) c(.65, 1.2, .8) else c(.65, 1.2, .8, Inf),
                       distribution = if (gaussian_model) c("ridge", "normal", "student_t") else
                         c("ridge", "normal", "student_t", "normal"),
                       df = if (gaussian_model) c(NA_real_, NA_real_, 5) else c(NA_real_, NA_real_, 5, NA_real_))
  fit_model <- function(table) {
    settings <- gllvmTMBcontrol(fixed_effect_priors = table, se = FALSE, n_init = 1L,
                 optimizer = "optim", optArgs = list(method = "BFGS", control = list(reltol = 1e-14)))
    family <- if (gaussian_model) gaussian() else binomial()
    if (preferred) {
      gllvmTMB(form, data = d, response = "response", unit = "unit", family = family, control = settings)
    } else {
      gllvmTMB(form, data = d, trait = "trait", unit = "unit", family = family, control = settings)
    }
  }
  fit <- suppressWarnings(fit_model(priors))
  normal_priors <- priors
  normal_priors$distribution[1L] <- "normal"
  normal_fit <- suppressWarnings(fit_model(normal_priors))
  co <- coef(fit)
  ridge_value <- .5*(co[targets[1L]]/.65)^2
  normal_value <- -dnorm(co[targets[2L]], priors$mean[2L], priors$sd[2L], log = TRUE)
  student_value <- log(priors$sd[3L]) - dt((co[targets[3L]]-priors$mean[3L])/priors$sd[3L], 5, log = TRUE)
  penalty <- ridge_value + normal_value + student_value
  ll <- suppressWarnings(as.numeric(logLik(fit)))
  objective_gap <- normal_fit$opt$objective - fit$opt$objective
  stopifnot(fit$opt$convergence == 0L, normal_fit$opt$convergence == 0L,
            abs(penalty-fit$objective_components$fixed_effect_prior_nll) < 1e-10,
            abs(penalty-ll-fit$opt$objective) < 1e-9,
            abs(objective_gap-(log(.65)+.5*log(2*pi))) < 1e-9,
            max(abs(co-coef(normal_fit))) < 2e-6)
  emit(data.frame(coefficient = sub("^trait", "response", names(co)),
                  estimate = unname(co)), paste0(family_name,"-coef"))
  emit(data.frame(loglik = ll, penalty = penalty, objective = fit$opt$objective, objective_gap),
       paste0(family_name,"-objective"))
  predictions <- predict(fit, type = "response")
  response_label <- if ("response" %in% names(predictions)) predictions$response else predictions$trait
  emit(data.frame(unit = predictions$unit, response = response_label, value = predictions$est),
       paste0(family_name,"-predict"))

  disabled <- data.frame(coefficient = targets[1L], mean = 0, sd = Inf)
  bare <- fit_model(NULL)
  for (inactive in list(disabled, disabled[0L, ])) {
    no_prior <- withCallingHandlers(fit_model(inactive), warning = function(w) stop(w))
    stopifnot(identical(coef(no_prior), coef(bare)), identical(AIC(no_prior), AIC(bare)))
  }
  refusals <- list(
    disabled_unknown = transform(disabled, coefficient = "unknown coefficient"),
    boolean_mean = transform(disabled, mean = FALSE),
    boolean_sd = transform(disabled, sd = TRUE),
    boolean_df = transform(disabled, distribution = "student_t", df = TRUE),
    uppercase = transform(disabled, distribution = "Normal", df = NA_real_),
    ridge_location = transform(disabled, distribution = "ridge", mean = 1, df = NA_real_))
  stopifnot(all(vapply(refusals, function(table) inherits(tryCatch(fit_model(table), error = identity),
                                                          "error"), logical(1))))
  emit(data.frame(loglik = as.numeric(logLik(bare)), aic = AIC(bare)),
       paste0(family_name,"-disabled"))
}

d$all <- d$x
literal <- data.frame(coefficient = "all", mean = 0, sd = .65, distribution = "ridge", df = NA_real_)
settings <- gllvmTMBcontrol(fixed_effect_priors = literal, se = FALSE, n_init = 1L,
              optimizer = "optim", optArgs = list(method = "BFGS", control = list(reltol = 1e-14)))
literal_fit <- suppressWarnings(if (preferred) {
  gllvmTMB(binomial ~ 0 + response + all, d, response = "response", unit = "unit",
           family = binomial(), control = settings)
} else {
  gllvmTMB(binomial ~ 0 + trait + all, d, trait = "trait", unit = "unit",
           family = binomial(), control = settings)
})
literal_coef <- coef(literal_fit)
literal_penalty <- literal_fit$objective_components$fixed_effect_prior_nll
stopifnot(literal_fit$opt$convergence == 0L, abs(literal_penalty - .5*(literal_coef["all"]/.65)^2) < 1e-10)
emit(data.frame(coefficient = sub("^trait", "response", names(literal_coef)), estimate = unname(literal_coef),
                penalty = literal_penalty), "literal-coef")
