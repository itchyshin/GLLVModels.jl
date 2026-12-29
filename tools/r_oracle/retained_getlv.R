# Public latent scores on pinned retained-response fixtures.
# Args: output directory, scalar, Poisson and Binomial fixture directories,
# NB2 rank-two counts CSV, and optional --candidate-names.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
args <- commandArgs(TRUE)
out <- args[[1L]]
candidate <- "--candidate-names" %in% args[-(1:5)]
marker <- if (candidate) "responses" else "traits"
selector <- if (candidate) "response" else "trait"
families <- list(nb1 = nbinom1(), gamma = Gamma(link = "log"),
                 poisson = poisson(), "grouped-binomial" = binomial())
fixtures <- list(nb1 = args[[2L]], gamma = args[[2L]],
                 poisson = args[[3L]], "grouped-binomial" = args[[4L]])

controlled_fit <- function(tag, layout, policy, rank = 1L) {
    input <- if (tag %in% c("nb1", "gamma")) {
        paste(tag, layout, "input.csv", sep = "-")
    } else {
        paste0(layout, ".csv")
    }
    data <- read.csv(file.path(fixtures[[tag]], input))
    paired <- tag == "grouped-binomial"
    if (layout == "wide") {
        lhs <- if (paired) "c = cbind(c,cf), b = cbind(b,bf), a = cbind(a,af)" else "c,b,a"
        rhs <- if (rank == 0L) "1" else "1 + latent(1 | unit, d = 1, unique = FALSE)"
        formula <- as.formula(paste0(marker, "(", lhs, ") ~ ", rhs))
        observed <- !is.na(data[c("c", "b", "a")])
        if (paired) observed <- observed & !is.na(data[c("cf", "bf", "af")])
        measured_rows <- rowSums(observed) > 0L
    } else {
        lhs <- if (paired) "cbind(value, failure)" else if (tag == "poisson") "count" else "value"
        rhs <- if (rank == 0L) "0 + response" else "0 + response + latent(0 + response | unit, d = 1, unique = FALSE)"
        formula <- as.formula(paste(lhs, "~", rhs))
        measured_rows <- if (paired) complete.cases(data[c("value", "failure")]) else !is.na(data[[lhs]])
    }
    control <- gllvmTMBcontrol(
        n_init = 1L, laplace_auto_refit = FALSE, optimizer = "optim",
        optArgs = list(method = "BFGS", control = list(reltol = 1e-13, maxit = 1000))
    )
    opts <- list(formula = formula, data = data, unit = "unit", family = families[[tag]],
                 missing = miss_control(response = policy), control = control)
    if (layout == "long") opts[[selector]] <- "response"
    fit <- do.call(gllvmTMB, opts)

    empty <- setdiff(data$unit, unique(data$unit[measured_rows]))
    units <- sort(unique(data$unit))
    drop_unit <- layout == "wide" && policy == "drop"
    stopifnot(identical(empty, 23L), identical(fit$convergence_status, "converged"),
              nobs(fit) == if (paired) 353L else 355L)
    fits_empty_rows <- empty %in% fit$data[[fit$unit_col]]
    stopifnot(identical(fits_empty_rows, policy == "include"))
    if (drop_unit) units <- setdiff(units, empty)
    list(fit = fit, units = as.character(units), empty = as.character(empty),
         responses = if (layout == "wide") c("c", "b", "a") else c("a", "b", "c"))
}

write_keyed <- function(matrix, key, filename) {
    data <- data.frame(rownames(matrix), matrix, check.names = FALSE)
    names(data)[[1L]] <- key
    write.csv(data, filename, row.names = FALSE)
}

extract_scores <- function(fixture, prefix, rank) {
    fit <- fixture$fit
    scores <- getLV(fit)
    loadings <- getLoadings(fit)
    ord <- extract_ordination(fit)
    mean_scores <- extract_ordination(fit, component = "mean")
    raw <- fit$tmb_obj$env$last.par.best
    modes <- t(matrix(raw[names(raw) == "z_B"], nrow = rank))
    units <- fixture$units
    responses <- fixture$responses
    response_axis <- paste0("LV", seq_len(rank))
    stopifnot(identical(rownames(scores), units), identical(colnames(scores), response_axis),
              identical(rownames(loadings), responses), identical(colnames(loadings), response_axis),
              identical(ord$row_id, units), identical(ord$scores, scores),
              identical(ord$loadings, loadings), identical(unname(scores), unname(modes)),
              identical(scores, extract_ordination(fit, component = "innovation")$scores),
              identical(dimnames(mean_scores$scores), dimnames(scores)),
              all(mean_scores$scores == 0), is.null(getLV(fit, level = "unit_obs")),
              is.null(getLoadings(fit, level = "unit_obs")))
    if (length(fixture$empty) > 0L && fixture$empty %in% units) {
        stopifnot(all(scores[fixture$empty, ] == 0))
    }
    file <- function(suffix) file.path(out, paste0(prefix, "-", suffix))
    write_keyed(scores, "unit", file("scores.csv"))
    write_keyed(loadings, "response", file("loadings.csv"))
    write_keyed(mean_scores$scores, "unit", file("mean-scores.csv"))

    for (method in c("varimax", "promax")) {
        z <- getLV(fit, rotate = method)
        lambda <- getLoadings(fit, rotate = method)
        stopifnot(identical(dimnames(z), dimnames(scores)), identical(dimnames(lambda), dimnames(loadings)),
                  max(abs(z %*% t(lambda) - scores %*% t(loadings))) < 1e-10)
        if (rank == 1L) {
            sign_anchor <- sign(loadings[which.max(abs(loadings[, 1L])), 1L])
            stopifnot(all(z == sign_anchor * scores), all(lambda == sign_anchor * loadings))
        }
        write_keyed(z, "unit", file(paste0(method, "-scores.csv")))
        write_keyed(lambda, "response", file(paste0(method, "-loadings.csv")))
    }
    if (rank > 1L) {
        stopifnot(max(abs(getLV(fit, rotate = "varimax") - getLV(fit, rotate = "promax"))) > 1e-4)
    }

    wald <- getLV(fit, se = TRUE)
    stopifnot(identical(wald$scores, scores), identical(dimnames(wald$se), dimnames(scores)))
    write_keyed(wald$se, "unit", file("se.csv"))
    write.csv(data.frame(loglik = as.numeric(logLik(fit)), nobs = nobs(fit),
                         status = fit$convergence_status, n_units = length(units), rank = rank),
              file("fit.csv"), row.names = FALSE)
    cat(prefix, nobs(fit), length(units), rank, fit$convergence_status, "\n")
}

for (tag in names(families)) {
    for (layout in c("wide", "long")) {
        for (policy in c("include", "drop")) {
            extract_scores(controlled_fit(tag, layout, policy), paste(tag, layout, policy, sep = "-"), rank = 1L)
        }
    }
}
rank_zero <- controlled_fit("nb1", "wide", "include", rank = 0L)$fit
stopifnot(is.null(getLV(rank_zero)), is.null(getLoadings(rank_zero)), is.null(extract_ordination(rank_zero)))
writeLines(c("rank-zero unit scores NULL", "rank-zero loadings NULL", "rank-zero ordination NULL",
             "rank-one absent tier scores NULL", "rank-one absent tier loadings NULL"),
           file.path(out, "unavailable-tiers.txt"))

# The complete, interior-dispersion rank-two NB2 fit from nb2_checkpoint.R.
data <- read.csv(args[[5L]])
opts <- list(formula = value ~ 0 + trait + latent(0 + trait | unit, d = 2, unique = FALSE),
             data = data, unit = "unit", family = nbinom2())
if (candidate) {
    opts$formula <- value ~ 0 + response + latent(0 + response | unit, d = 2, unique = FALSE)
    opts$data$response <- opts$data$trait
}
opts[[selector]] <- if (candidate) "response" else "trait"
rank_two <- do.call(gllvmTMB, opts)
stopifnot(identical(rank_two$convergence_status, "converged"))
extract_scores(list(fit = rank_two, units = as.character(sort(unique(data$unit))), empty = character(),
                    responses = sort(unique(data$trait))), "nb2-rank-two-long-include", rank = 2L)
