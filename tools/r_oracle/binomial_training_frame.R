library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
args <- commandArgs(TRUE)
out <- args[[1L]]
candidate <- "--candidate-names" %in% args[-1L]
marker <- if (candidate) "responses" else "traits"
selector <- if (candidate) "response" else "trait"

set.seed(1938L)
n <- 120L
labels <- c("a", "b", "c")
selected <- rev(labels)
means <- exp(outer(rnorm(n), c(.64, -.61, .55)) + rep(c(-.15, .6, 1.15), each = n))
trials <- matrix(3L + seq_along(means) %% 7L, n, 3L)

make_fixture <- function(paired) {
    totals <- if (paired) as.vector(trials) else 1L
    y <- matrix(rbinom(length(means), totals, as.vector(means / (1 + means))), n, 3L)
    y[2, 1] <- y[3, 2] <- NA
    y[23, ] <- NA
    y[22, 1] <- 0L
    wide <- data.frame(unit = seq_len(n), a = y[, 1], b = y[, 2], c = y[, 3])
    if (paired) {
        wide$af <- trials[, 1] - y[, 1]
        wide$bf <- trials[, 2] - y[, 2]
        wide$cf <- trials[, 3] - y[, 3]
        wide$a[1] <- NA_integer_
        wide$bf[8] <- NA_integer_
    }
    long <- do.call(rbind, lapply(labels, function(label) {
        rows <- data.frame(unit = wide$unit, response = label, value = wide[[label]])
        if (paired) rows$failure <- wide[[paste0(label, "f")]]
        rows
    }))
    long <- long[c(seq(3 * n, 2, -2), seq(1, 3 * n, 2)), ]
    wide <- wide[c(seq(17L, n), seq_len(16L)), ]
    list(long = long, wide = wide)
}

observed_frame <- function(data, layout, paired) {
    if (layout == "wide") {
        count <- data.frame(unit = rep(data$unit, each = 3L),
                            response = rep(selected, nrow(data)),
                            successes = as.vector(t(data[, selected])))
        count$failures <- if (paired) {
            as.vector(t(data[, paste0(selected, "f")]))
        } else {
            1 - count$successes
        }
    } else {
        count <- data.frame(unit = data$unit, response = data$response, successes = data$value)
        count$failures <- if (paired) data$failure else 1 - count$successes
    }
    count[complete.cases(count), ]
}

check_fit <- function(fixture, layout, policy, paired, rank, derived = FALSE) {
    data <- fixture[[layout]]
    if (derived) data$trials <- data$value + data$failure
    if (layout == "wide") {
        rhs <- if (rank == 1L) "1 + latent(1 | unit, d = 1, unique = FALSE)" else "1"
        lhs <- if (paired) "c = cbind(c,cf), b = cbind(b,bf), a = cbind(a,af)" else "c,b,a"
        formula <- as.formula(paste0(marker, "(", lhs, ") ~ ", rhs))
        factor_levels <- selected
    } else {
        rhs <- if (rank == 1L) {
            "0 + response + latent(0 + response | unit, d = 1, unique = FALSE)"
        } else {
            "0 + response"
        }
        lhs <- if (derived) "cbind(value, trials - value)" else if (paired) "cbind(value, failure)" else "value"
        formula <- as.formula(paste(lhs, "~", rhs))
        factor_levels <- labels
    }

    control <- gllvmTMBcontrol(
        n_init = 1L, laplace_auto_refit = FALSE, optimizer = "optim",
        optArgs = list(method = "BFGS", control = list(reltol = 1e-13, maxit = 1000))
    )
    opts <- list(formula = formula, data = data, unit = "unit", family = binomial(),
                 missing = miss_control(response = policy), control = control)
    if (layout == "long") opts[[selector]] <- "response"
    fit <- do.call(gllvmTMB, opts)
    frame <- model.frame(fit)
    design <- model.matrix(fit)
    response <- model.response(frame)
    t <- terms(fit)
    expected <- observed_frame(data, layout, paired)
    measured <- if (paired) 353L else 355L
    label_name <- if (layout == "wide") "trait" else "response"
    outcome_columns <- if (layout == "wide") c(".succ_wide_", ".fail_wide_") else c("value", "failure")
    outcome_name <- if (derived) {
        "cbind(value, trials - value)"
    } else if (paired) {
        paste0("cbind(", paste(outcome_columns, collapse = ", "), ")")
    } else if (layout == "wide") {
        ".y_wide_"
    } else {
        "value"
    }

    # model.frame subsets the stored long data by this likelihood mask.
    # Its regenerated row names are not original data row identifiers.
    observed <- fit$tmb_data$is_y_observed
    fit_rows <- if (is.null(observed)) seq_len(nrow(fit$data)) else which(observed == 1L)
    fit_units <- as.integer(as.character(fit$data$unit[fit_rows]))
    term_vars <- if (derived) c("value", "trials") else if (paired) outcome_columns else outcome_name
    response_names <- if (derived) c("value", "") else outcome_columns
    stopifnot(identical(fit_units, expected$unit),
              identical(names(frame), c(outcome_name, label_name)),
              identical(as.character(frame[[2L]]), expected$response),
              identical(levels(frame[[2L]]), factor_levels),
              nrow(frame) == measured, nrow(design) == measured, nobs(fit) == measured,
              identical(colnames(design), paste0(label_name, factor_levels)),
              identical(attr(t, "intercept"), 0L),
              identical(all.vars(t), c(term_vars, label_name)),
              identical(fit$convergence_status, "converged"))
    stopifnot(all(design == outer(expected$response, factor_levels, "==")))
    if (paired) {
        stopifnot(is.matrix(response), identical(dim(response), c(measured, 2L)),
                  identical(colnames(response), response_names),
                  all(response[, 1L] == expected$successes), all(response[, 2L] == expected$failures))
    } else {
        stopifnot(is.numeric(response), is.null(dim(response)), length(response) == measured,
                  all(response == expected$successes))
    }

    suffix <- if (derived) "-total" else if (rank == 1L) "-rank-one" else ""
    prefix <- paste0(if (paired) "" else "bernoulli-", layout, suffix, "-", policy)
    path <- file.path(out, prefix)
    frame_output <- data.frame(row = seq_len(measured), unit = fit_units,
                               response = as.character(frame[[2L]]),
                               successes = if (paired) response[, 1L] else response,
                               failures = if (paired) response[, 2L] else 1 - response)
    write.csv(frame_output, paste0(path, "-frame.csv"), row.names = FALSE)
    write.csv(design, paste0(path, "-matrix.csv"), row.names = FALSE)
    writeLines(c(all.vars(t), attr(t, "intercept"), colnames(design)), paste0(path, "-terms.txt"))
    writeLines(names(frame), paste0(path, "-frame-names.txt"))
    ll <- as.numeric(logLik(fit))
    write.csv(data.frame(loglik = ll, nobs = nobs(fit), status = fit$convergence_status),
              paste0(path, "-fit.csv"), row.names = FALSE)
    cat(prefix, measured, ncol(design), fit$convergence_status, "\n")
    invisible(list(frame = frame_output, design = design, loglik = ll))
}

for (paired in c(TRUE, FALSE)) {
    fixture <- make_fixture(paired)
    input_prefix <- if (paired) "" else "bernoulli-"
    for (layout in c("wide", "long")) {
        write.csv(fixture[[layout]], file.path(out, paste0(input_prefix, layout, ".csv")), row.names = FALSE)
        included <- check_fit(fixture, layout, "include", paired, 0L)
        check_fit(fixture, layout, "drop", paired, 0L)
        if (paired) check_fit(fixture, layout, "include", paired, 1L)
        if (paired && layout == "long") {
            derived <- check_fit(fixture, layout, "include", paired, 0L, derived = TRUE)
            stopifnot(identical(derived$frame, included$frame),
                      identical(unname(derived$design), unname(included$design)),
                      identical(derived$loglik, included$loglik))
        }
    }
}
