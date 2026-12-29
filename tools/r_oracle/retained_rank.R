# Args: output, scalar/Poisson/Binomial fixture directories, rank-two NB2 CSV,
# and optional --candidate-names. Run from the Julia parity worktree.
options(digits = 17)
script <- readLines("tools/r_oracle/retained_getlv.R")
recipe_end <- grep("^write_keyed <-", script)[1L] - 1L
eval(parse(text = script[seq_len(recipe_end)]))
simulation_receipts <- file.path("../gllvm-runtime/retained-native-sim-1229",
                                 if (candidate) "candidate" else "")
seed <- 4371L
rank_count <- 3L
selected_response <- "b"
family_labels <- c("1" = "binomial", "2" = "poisson", "4" = "Gamma",
                   "5" = "nbinom2", "15" = "nbinom1")

emit <- function(table, file) {
    columns <- lapply(table, function(x) {
        if (is.double(x)) {
            out <- sprintf("%.17g", x)
            out[is.na(x)] <- NA_character_
            out
        } else x
    })
    write.csv(as.data.frame(columns, check.names = FALSE), file.path(out, file), row.names = FALSE)
}

close_numeric <- function(a, b, tolerance = 8 * .Machine$double.eps) {
    stopifnot(identical(is.na(a), is.na(b)))
    active <- !is.na(a)
    all(abs(a[active] - b[active]) <= tolerance * pmax(1, abs(b[active])))
}

manual_rank <- function(values, simulation, measured, rows, seed) {
    set.seed(seed + 1L)
    uniforms <- rep(NA_real_, length(rows))
    uniforms[measured[rows]] <- runif(sum(measured[rows]))
    less <- ties <- rep(NA_integer_, length(rows))
    u <- rep(NA_real_, length(rows))
    for (i in which(measured[rows])) {
        row <- rows[i]
        draws <- sort(simulation[row, ])
        stopifnot(all(is.finite(draws)))
        less[i] <- sum(draws < values[row])
        ties[i] <- sum(draws == values[row])
        empirical <- (less[i] + uniforms[i] * (1L + ties[i])) / (length(draws) + 1L)
        eps <- .Machine$double.eps
        u[i] <- min(max(empirical, eps), 1 - eps)
    }
    list(tie_uniform = uniforms, n_less = less, n_tied = ties, u = u)
}

check_report <- function(fit, result, manual, rows, observed, measured, labels,
                         conditional, draws, scale) {
    td <- fit$tmb_data
    expected_names <- c(".row", "trait", "trait_id", "family_id", "family", "link_id",
                        "observed", "cdf_lower", "cdf_upper", "u", "residual",
                        "status", "scale", "method", "nsim", "seed", "condition_on_RE")
    statuses <- ifelse(measured[rows], "ok", "missing_response")
    stopifnot(
        identical(names(result), expected_names),
        identical(result$.row, rows),
        identical(result$trait, labels[rows]),
        identical(result$trait_id, td$trait_id[rows] + 1L),
        identical(result$family_id, td$family_id_vec[rows]),
        identical(result$family, unname(family_labels[as.character(td$family_id_vec[rows])])),
        identical(result$link_id, td$link_id_vec[rows]),
        identical(result$observed, observed[rows]),
        all(is.na(result$cdf_lower)),
        all(is.na(result$cdf_upper)),
        close_numeric(result$u, manual$u),
        close_numeric(result$residual, if (scale == "normal") qnorm(manual$u) else manual$u),
        identical(result$status, statuses),
        all(result$scale == scale), all(result$method == "simulation_rank_residuals"),
        all(result$nsim == draws), all(result$seed == seed),
        all(result$condition_on_RE == conditional),
        identical(attr(result, "method"), "simulation_rank_residuals")
    )
}

summary_rows <- list()
verify <- function(fit, prefix, rank) {
    td <- fit$tmb_data
    units <- as.character(fit$data[[fit$unit_col]])
    labels <- as.character(fit$data[[fit$trait_col]])
    observed <- as.numeric(td$y)
    measured <- td$is_y_observed == 1L
    all_rows <- seq_along(observed)
    selected_rows <- which(labels == selected_response)
    recorded_rows <- read.csv(file.path(simulation_receipts, paste0(prefix, "-rows.csv")))
    stopifnot(td$d_B == rank, !inherits(fit, "gllvmTMB_julia"), fit$convergence_status == "converged",
              identical(as.character(recorded_rows$unit), units),
              identical(as.character(recorded_rows$response), labels),
              identical(recorded_rows$observed, measured),
              close_numeric(recorded_rows$y, observed), sum(measured) == nobs(fit),
              all(observed[!measured] == 0), length(selected_rows) > 0L)
    for (conditional in c(TRUE, FALSE)) {
        mode <- if (conditional) "conditional" else "marginal"
        file <- paste0(prefix, "-", mode, "-draws.csv")
        recorded <- read.csv(file.path(simulation_receipts, file))
        draws <- simulate(fit, nsim = rank_count, seed = seed, condition_on_RE = conditional)
        stopifnot(is.matrix(draws), identical(dim(draws), c(length(observed), rank_count)),
                  close_numeric(unname(draws), unname(as.matrix(recorded[paste0("sim", 1:rank_count)]))),
                  identical(which(is.na(draws[, 1L])), which(!measured)))
        result_by_selection <- list()
        for (selection in c("full", "selected")) {
            rows <- if (selection == "full") all_rows else selected_rows
            request <- if (selection == "full") NULL else selected_response
            manual <- manual_rank(observed, draws, measured, rows, seed)
            before <- .Random.seed
            normal <- residuals(fit, type = "simulation_rank", scale = "normal", nsim = rank_count,
                                seed = seed, trait = request, condition_on_RE = conditional)
            stopifnot(identical(before, .Random.seed))
            uniform <- residuals(fit, type = "simulation_rank", scale = "uniform", ndraws = rank_count,
                                 seed = seed, trait = request, condition_on_RE = conditional)
            stopifnot(identical(before, .Random.seed), identical(normal$u, uniform$u))
            check_report(fit, normal, manual, rows, observed, measured, labels, conditional, rank_count, "normal")
            check_report(fit, uniform, manual, rows, observed, measured, labels, conditional, rank_count, "uniform")
            table <- cbind(normal, data.frame(unit = units[rows], tie_uniform = manual$tie_uniform,
                                              n_less = manual$n_less, n_tied = manual$n_tied))
            emit(table, paste(prefix, mode, selection, "ranks.csv", sep = "-"))
            result_by_selection[[selection]] <- normal
            summary_rows[[length(summary_rows) + 1L]] <<- data.frame(
                case = prefix, mode, selection, model_rows = nrow(normal),
                measured_rows = sum(measured[rows]), tie_rows = sum(manual$n_tied > 0L, na.rm = TRUE),
                masked_rows = sum(!measured[rows]))
        }
        kept_full <- result_by_selection$full$u[selected_rows]
        kept_selected <- result_by_selection$selected$u
        stopifnot(any(kept_full != kept_selected, na.rm = TRUE))
    }
    cat(prefix, "slots", length(observed), "measured", sum(measured),
        "selected", length(selected_rows), "rank", rank, "four report variants passed\n")
}

for (tag in names(families)) {
    for (layout in c("wide", "long")) {
        for (policy in c("include", "drop")) {
            fit <- controlled_fit(tag, layout, policy)$fit
            verify(fit, paste(tag, layout, policy, sep = "-"), 1L)
        }
    }
}
rank_text <- script[grep("data <- read.csv(args[[5L]])", script, fixed = TRUE):
    (grep("extract_scores(list(fit = rank_two", script, fixed = TRUE) - 1L)]
eval(parse(text = rank_text))
verify(rank_two, "nb2-rank-two-long-include", 2L)

set.seed(61991L)
before <- .Random.seed
defaults <- residuals(rank_two, type = "simulation_rank", seed = seed)
default_draws <- simulate(rank_two, nsim = 50L, seed = seed, condition_on_RE = TRUE)
stopifnot(identical(before, .Random.seed))
emit(as.data.frame(default_draws), "nb2-rank-two-default-draws.csv")
all_rows <- seq_along(rank_two$tmb_data$y)
observed <- as.numeric(rank_two$tmb_data$y)
measured <- rank_two$tmb_data$is_y_observed == 1L
labels <- as.character(rank_two$data[[rank_two$trait_col]])
manual <- manual_rank(observed, default_draws, measured, all_rows, seed)
check_report(rank_two, defaults, manual, all_rows, observed, measured, labels, TRUE, 50L, "normal")
resolved <- residuals(rank_two, type = "sim", scale = "uni", seed = seed, nsim = 3L,
                      ndraws = 3L, trait = c(selected_response, "unknown", selected_response))
stopifnot(identical(resolved$.row, which(labels == selected_response)),
          identical(resolved$u, resolved$residual))
refusal <- function(...) conditionMessage(tryCatch(residuals(rank_two, type = "simulation_rank", ...),
                                                   error = identity))
stopifnot(grepl("must be a single integer", refusal(nsim = 1L), fixed = TRUE),
          grepl("give them the same value", refusal(nsim = 2L, ndraws = 3L), fixed = TRUE),
          grepl("No rows matched", refusal(trait = "unknown"), fixed = TRUE))
emit(cbind(defaults, data.frame(unit = rank_two$data[[rank_two$unit_col]], tie_uniform = manual$tie_uniform,
                               n_less = manual$n_less, n_tied = manual$n_tied)),
     "nb2-rank-two-default-ranks.csv")
receipt <- do.call(rbind, summary_rows)
emit(receipt, "summary.csv")
cat("DEFAULT_ALIASES_REFUSALS_OK\n")
cat("RETAINED_SIMULATION_RANK_OK cases", length(unique(receipt$case)), "tables", nrow(receipt),
    "rows", sum(receipt$model_rows), "measured", sum(receipt$measured_rows),
    "masked", sum(receipt$masked_rows), "tied", sum(receipt$tie_rows), "\n")
