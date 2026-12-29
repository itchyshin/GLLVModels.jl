# Run with counts.csv, output directory, and either pin or naming.
library(gllvmTMB)

args <- commandArgs(TRUE)
stopifnot(length(args) == 3L, args[3L] %in% c("pin", "naming"),
          packageVersion("gllvmTMB") == "0.9.3")
counts <- read.csv(args[1L])
out <- args[2L]
candidate <- args[3L] == "naming"
selector <- if (candidate) "response" else "trait"
wide_response <- if (candidate) "responses" else "traits"
dir.create(out, recursive = TRUE, showWarnings = FALSE)

key <- function(unit, response) paste(unit, response, sep = "/")
input_key <- key(counts$unit, counts$response)
stopifnot(nrow(counts) == 400L, !anyDuplicated(input_key),
          all(is.finite(counts$log_exposure)))

to_wide <- function(input) {
  levels <- unique(input$unit)
  output <- data.frame(unit = levels,
                       log_exposure = input$log_exposure[match(levels, input$unit)])
  for (response in c("a", "b", "c", "d")) {
    matches <- match(key(levels, response), key(input$unit, input$response))
    stopifnot(!anyNA(matches), identical(output$log_exposure, input$log_exposure[matches]))
    output[[response]] <- input$value[matches]
  }
  output
}

fit_for_layout <- function(input, layout) {
  if (layout == "wide") {
    formula <- as.formula(paste0(wide_response, "(a, b, c, d) ~ 1 + ",
                               "offset(log_exposure) + latent(1 | unit, d = 1, unique = FALSE)"))
    options <- list(formula = formula, data = to_wide(input), unit = "unit")
  } else {
    formula <- value ~ 0 + response + offset(log_exposure) +
      latent(0 + response | unit, d = 1, unique = FALSE)
    options <- list(formula = formula, data = input, unit = "unit")
    options[[selector]] <- "response"
  }
  do.call(gllvmTMB, c(options, list(family = poisson(),
                                  missing = miss_control(response = "include"))))
}

predict_key <- function(fit, prediction) {
  key(prediction[[fit$unit_col]], prediction[[fit$trait_col]])
}

training_report <- function(fit, input, dataset, layout) {
  conditional <- predict(fit, type = "link")
  population <- predict(fit, type = "link", re.form = ~0)
  mean <- predict(fit, type = "response")
  keys <- predict_key(fit, conditional)
  source <- match(keys, key(input$unit, input$response))
  stopifnot(length(source) == nrow(input), !anyNA(source), !anyDuplicated(source),
            identical(keys, predict_key(fit, population)),
            identical(keys, predict_key(fit, mean)),
            max(abs(exp(conditional$est) - mean$est)) < 1e-12)
  data.frame(dataset, layout, unit = input$unit[source],
             response = input$response[source], log_exposure = input$log_exposure[source],
             observed = input$value[source], conditional = conditional$est,
             population = population$est, response_mean = mean$est)
}

fresh_report <- function(fit, input, training, dataset, layout) {
  cases <- c("unchanged", "replaced", "duplicate", "unseen")
  source <- match(input_key[c(389, 17, 17, 12)], key(input$unit, input$response))
  grid <- input[source, c("unit", "response", "log_exposure")]
  grid$unit[4L] <- 104L
  changes <- c(0, -0.18, 0.52, 0.41)
  grid$log_exposure <- grid$log_exposure + changes
  newdata <- grid
  names(newdata)[2L] <- fit$trait_col
  conditional <- predict(fit, newdata = newdata, type = "link")
  population <- predict(fit, newdata = newdata, type = "link", re.form = ~0)
  mean <- predict(fit, newdata = newdata, type = "response")
  keys <- key(grid$unit, grid$response)
  known <- match(keys, key(training$unit, training$response))
  stopifnot(identical(keys, predict_key(fit, conditional)),
            identical(keys, predict_key(fit, population)),
            identical(keys, predict_key(fit, mean)),
            !anyNA(known[1:3]), is.na(known[4L]),
            max(abs(exp(conditional$est) - mean$est)) < 1e-12,
            max(abs(conditional$est[1:3] - training$conditional[known[1:3]] - changes[1:3])) < 1e-10,
            max(abs(population$est[1:3] - training$population[known[1:3]] - changes[1:3])) < 1e-10,
            abs(conditional$est[4L] - population$est[4L]) < 1e-12,
            abs(diff(conditional$est[2:3]) - diff(changes[2:3])) < 1e-12)
  refuse <- tryCatch(predict(fit, newdata = newdata[, 1:2]), error = identity)
  stopifnot(inherits(refuse, "error"), grepl("log_exposure", conditionMessage(refuse)))
  data.frame(dataset, layout, grid, observed = NA_integer_,
             conditional = conditional$est, population = population$est,
             response_mean = mean$est, case = cases)
}

simulation_report <- function(fit, training) {
  seed <- 73421L
  set.seed(1109L)
  caller_seed <- .Random.seed
  draws <- simulate(fit, nsim = 2L, seed = seed, condition_on_RE = TRUE)
  stopifnot(identical(.Random.seed, caller_seed), nrow(draws) == nrow(training))
  set.seed(seed)
  manual <- replicate(2L, rpois(nrow(training), training$response_mean))
  manual[is.na(training$observed), ] <- NA_integer_
  stopifnot(isTRUE(all.equal(unname(draws), manual, tolerance = 0)))
  data.frame(training[c("dataset", "layout", "unit", "response", "log_exposure", "observed")],
             seed_draw_1 = draws[, 1L], seed_draw_2 = draws[, 2L])
}

uncertainty_report <- function(fit, training, dataset, layout) {
  covariance <- vcov(fit)
  design <- as.matrix(fit$X_fix)
  stopifnot(nrow(design) == nrow(training), ncol(design) == 4L,
            identical(dim(covariance), c(4L, 4L)),
            identical(rownames(covariance), colnames(design)),
            all(design %in% c(0, 1)), all(rowSums(design) == 1))
  response_for_column <- vapply(seq_len(ncol(design)), function(j) {
    label <- unique(training$response[design[, j] != 0])
    stopifnot(length(label) == 1L)
    label
  }, character(1L))
  expected <- sqrt(rowSums((design %*% covariance) * design))
  link <- predict(fit, type = "link", se.fit = TRUE)
  response <- predict(fit, type = "response", se.fit = TRUE)
  population <- predict(fit, type = "link", se.fit = TRUE, re.form = ~0)
  keys <- key(training$unit, training$response)
  stopifnot(identical(keys, predict_key(fit, link)),
            identical(keys, predict_key(fit, response)),
            identical(keys, predict_key(fit, population)),
            max(abs(link$se.fit - expected)) < 1e-12,
            max(abs(response$se.fit - training$response_mean * expected)) < 1e-12,
            identical(link$se.fit, population$se.fit))
  rows <- data.frame(training[c("dataset", "layout", "unit", "response", "log_exposure", "observed")],
                     se_link = link$se.fit, se_response = response$se.fit)
  pairs <- expand.grid(response_1 = response_for_column, response_2 = response_for_column,
                       stringsAsFactors = FALSE)
  list(se = rows, covariance = data.frame(dataset, layout, pairs, covariance = as.vector(covariance)))
}

training <- fresh <- fits <- simulation <- uncertainty <- variance <- list()
for (dataset in c("complete", "masked")) {
  input <- counts
  if (dataset == "masked") input$value[c(17, 142, 396)] <- NA_integer_
  for (layout in c("wide", "long")) {
    fit <- fit_for_layout(input, layout)
    stopifnot(nobs(fit) == sum(!is.na(input$value)), identical(fit$convergence_status, "converged"))
    label <- paste(dataset, layout, sep = "-")
    training[[label]] <- training_report(fit, input, dataset, layout)
    fresh[[label]] <- fresh_report(fit, input, training[[label]], dataset, layout)
    fits[[label]] <- data.frame(dataset, layout, nobs = nobs(fit), loglik = as.numeric(logLik(fit)))
    simulation[[label]] <- simulation_report(fit, training[[label]])
    if (dataset == "complete") {
      inference <- uncertainty_report(fit, training[[label]], dataset, layout)
      uncertainty[[label]] <- inference$se
      variance[[label]] <- inference$covariance
    }
    cat(label, "training, fresh rows and conditional simulation passed\n")
  }
  wide <- training[[paste(dataset, "wide", sep = "-")]]
  long <- training[[paste(dataset, "long", sep = "-")]]
  wide_order <- match(key(long$unit, long$response), key(wide$unit, wide$response))
  stopifnot(!anyNA(wide_order), identical(long$observed, wide$observed[wide_order]),
            identical(long$log_exposure, wide$log_exposure[wide_order]),
            max(abs(long$conditional - wide$conditional[wide_order])) < 1e-4)
}

write.csv(do.call(rbind, training), file.path(out, "training.csv"), row.names = FALSE)
write.csv(do.call(rbind, fresh), file.path(out, "fresh.csv"), row.names = FALSE)
write.csv(do.call(rbind, fits), file.path(out, "fits.csv"), row.names = FALSE)
write.csv(do.call(rbind, simulation), file.path(out, "simulation.csv"), row.names = FALSE)
write.csv(do.call(rbind, uncertainty), file.path(out, "se.csv"), row.names = FALSE)
write.csv(do.call(rbind, variance), file.path(out, "vcov.csv"), row.names = FALSE)
