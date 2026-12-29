# Args: output, scalar/Poisson/Binomial fixture directories, rank-two NB2 CSV,
# and optional --candidate-names. This verifies the native TMB stream.
options(digits = 17)
args <- commandArgs(TRUE)
script <- readLines("tools/r_oracle/retained_getlv.R")
recipe_end <- grep("^write_keyed <-", script)[1] - 1L
eval(parse(text = script[seq_len(recipe_end)]))
seed <- 4371L
write_full <- function(tab, name) {
    formatted <- lapply(tab, function(v) if (is.double(v)) sprintf("%.17g", v) else v)
    write.csv(as.data.frame(formatted, check.names = FALSE), file.path(out, name), row.names = FALSE)
}
row_draw <- function(fid, eta, trials, phi) {
    mu <- exp(eta)
    switch(as.character(fid),
        "1" = rbinom(1L, max(1L, as.integer(round(trials))), plogis(eta)),
        "2" = rpois(1L, mu),
        "4" = rgamma(1L, phi, scale = mu / phi),
        "5" = rnbinom(1L, mu = mu, size = phi),
        "15" = if (mu > 0 && phi > 0) rnbinom(1L, mu = mu, size = mu / phi) else rpois(1L, mu))
}
verify <- function(fit, prefix, rank, expected_input, policy) {
    td <- fit$tmb_data
    rr <- fit$report
    n <- nrow(fit$data)
    observed <- td$is_y_observed == 1L
    site <- td$site_id + 1L
    traits <- td$trait_id + 1L
    units <- as.character(fit$data[[fit$unit_col]])
    responses <- as.character(fit$data[[fit$trait_col]])
    fit_units <- as.character(rownames(getLV(fit)))
    fit_responses <- as.character(rownames(getLoadings(fit)))
    stopifnot(identical(units, fit_units[site]), identical(responses, fit_responses[traits]),
              fit$engine == "tmb" || is.null(fit$engine),
              !inherits(fit, "gllvmTMB_julia"), td$d_B == rank,
              identical(as.integer(td$is_y_observed), td$is_y_observed),
              sum(observed) == nobs(fit))
    expected <- expected_input
    if (policy == "drop") expected <- expected[expected$observed, ]
    stopifnot(identical(units, as.character(expected$unit)),
              identical(responses, as.character(expected$response)),
              identical(observed, expected$observed))
    L <- as.matrix(getLoadings(fit))
    stored_scores <- t(getLV(fit))
    beta <- as.vector(fit$opt$par[names(fit$opt$par) == "b_fix"])
    fixed_eta <- as.numeric(td$X_fix %*% beta)
    conditional_eta <- as.numeric(rr$eta)
    map <- function(z) fixed_eta + rowSums(L[traits, , drop = FALSE] * t(z[, site, drop = FALSE]))
    stopifnot(max(abs(map(stored_scores) - conditional_eta)) < 3e-13)
    fid <- unique(td$family_id_vec)
    stopifnot(length(fid) == 1L)
    phi <- switch(as.character(fid), "4" = rr$phi_gamma, "5" = rr$phi_nbinom2,
                  "15" = rr$phi_nbinom1, rep(NA_real_, td$n_traits))[traits]
    trials <- td$n_trials
    replay <- function(conditional, skip_mask = FALSE, axis_byrow = FALSE) {
        set.seed(seed)
        innovations <- vector("list", 3L)
        eta <- matrix(NA_real_, n, 3L)
        raw <- matrix(NA_real_, n, 3L)
        for (replicate in seq_len(3L)) {
            eta[, replicate] <- conditional_eta
            if (!conditional) {
                z <- matrix(rnorm(rank * length(fit_units)), rank, length(fit_units), byrow = axis_byrow)
                innovations[[replicate]] <- data.frame(replicate, site_id = rep(seq_along(fit_units)-1L, each = rank),
                    unit = rep(fit_units, each = rank), axis = rep(seq_len(rank), length(fit_units)), z = as.vector(z))
                eta[, replicate] <- map(z)
            }
            for (i in seq_len(n)) {
                if (!skip_mask || observed[i]) {
                    raw[i, replicate] <- row_draw(fid, eta[i, replicate], trials[i], phi[i])
                }
            }
        }
        masked <- raw
        masked[!observed, ] <- NA_real_
        list(eta = eta, raw = raw, masked = masked, innovations = do.call(rbind, innovations), rng = .Random.seed)
    }
    max_error <- 0
    changed <- c(conditional = 0L, marginal = 0L)
    for (conditional in c(TRUE, FALSE)) {
        check <- replay(conditional)
        before <- .Random.seed
        actual <- simulate(fit, nsim = 3L, seed = seed, condition_on_RE = conditional)
        stopifnot(identical(before, .Random.seed),
                  is.matrix(actual), identical(dim(actual), c(n, 3L)),
                  identical(unname(actual), check$masked),
                  identical(which(is.na(actual[, 1L])), which(!observed)))
        for (nsim in 1:2) {
            shorter <- simulate(fit, nsim = nsim, seed = seed, condition_on_RE = conditional)
            stopifnot(is.matrix(shorter), identical(unname(shorter), check$masked[, seq_len(nsim), drop = FALSE]))
        }
        set.seed(seed)
        state_call <- simulate(fit, nsim = 3L, condition_on_RE = conditional)
        stopifnot(identical(.Random.seed, check$rng), identical(actual, state_call))
        mode <- if (conditional) "conditional" else "marginal"
        if (any(!observed)) {
            no_draw <- replay(conditional, skip_mask = TRUE)
            changed[mode] <- sum(check$masked[observed, ] != no_draw$masked[observed, ])
            stopifnot(changed[mode] > 0L)
        }
        if (!conditional) {
            stopifnot(identical(actual, simulate(fit, nsim = 3L, seed = seed)))
            if (rank > 1L) {
                wrong <- replay(FALSE, axis_byrow = TRUE)
                stopifnot(any(actual != wrong$masked, na.rm = TRUE))
            }
            write_full(check$innovations, paste0(prefix, "-innovations.csv"))
        }
        report <- data.frame(row = seq_len(n), unit = units, response = responses, observed)
        for (i in 1:3) {
            report[[paste0("sim", i)]] <- actual[, i]
            report[[paste0("eta", i)]] <- check$eta[, i]
            report[[paste0("raw", i)]] <- check$raw[, i]
        }
        write_full(report, paste0(prefix, "-", mode, "-draws.csv"))
        max_error <- max(max_error, abs(actual - check$masked), na.rm = TRUE)
    }
    write_full(data.frame(row = seq_len(n), unit = units, response = responses,
        site_id = td$site_id, trait_id = td$trait_id, observed, y = td$y,
        eta_conditional = conditional_eta, eta_fixed = fixed_eta, n_trials = trials,
        dispersion = phi), paste0(prefix, "-rows.csv"))
    write_full(data.frame(row = seq_along(beta), response = fit_responses, beta, L),
               paste0(prefix, "-parameters.csv"))
    cat(prefix, "slots", n, "measured", sum(observed), "sites", length(fit_units), "rank", rank,
        "exact", max_error == 0, "changes-if-skipping-mask", paste(changed, collapse = ","), "\n")
}
source_rows <- function(tag, layout, rank_path = NULL) {
    if (tag == "nb2") {
        data <- read.csv(rank_path)
        return(data.frame(unit = data$unit, response = data$trait, observed = !is.na(data$value)))
    }
    scalar <- tag %in% c("nb1", "gamma")
    path <- if (scalar) paste(tag, layout, "input.csv", sep = "-") else paste0(layout, ".csv")
    data <- read.csv(file.path(fixtures[[tag]], path))
    grouped <- tag == "grouped-binomial"
    if (layout == "long") {
        outcome <- if (tag == "poisson") "count" else "value"
        observed <- !is.na(data[[outcome]])
        if (grouped) observed <- observed & !is.na(data$failure)
        return(data.frame(unit = data$unit, response = data$response, observed))
    }
    labels <- c("c", "b", "a")
    observed <- !is.na(data[labels])
    if (grouped) observed <- observed & !is.na(data[paste0(labels, "f")])
    data.frame(unit = rep(data$unit, each = 3L), response = rep(labels, nrow(data)),
               observed = as.vector(t(observed)))
}
for (tag in names(families)) {
    for (layout in c("wide", "long")) {
        for (policy in c("include", "drop")) {
            fit <- controlled_fit(tag, layout, policy)$fit
            verify(fit, paste(tag, layout, policy, sep = "-"), 1L, source_rows(tag, layout), policy)
        }
    }
}
rank_text <- script[grep("data <- read.csv(args[[5L]])", script, fixed = TRUE):
    (grep("extract_scores(list(fit = rank_two", script, fixed = TRUE) - 1L)]
eval(parse(text = rank_text))
verify(rank_two, "nb2-rank-two-long-include", 2L, source_rows("nb2", "long", args[[5L]]), "include")

rows <- list()
for (tag in c("poisson", "grouped-binomial")) {
    layout <- if (tag == "poisson") "wide" else "long"
    data <- read.csv(file.path(fixtures[[tag]], paste0(layout, ".csv")))
    fit <- controlled_fit(tag, layout, "include")$fit
    for (deferred in c(FALSE, TRUE)) {
        result <- tryCatch(if (deferred) update(fit, data = data, evaluate = FALSE) else update(fit),
                           error = identity)
        stopifnot(inherits(result, "error"))
        rows[[length(rows) + 1L]] <- data.frame(family = tag, layout, deferred,
            class = class(result)[1], message = gsub("[\n\r]+", " ", conditionMessage(result)))
    }
}
records <- do.call(rbind, rows)
write.csv(records, file.path(out, "update-refusals.csv"), row.names = FALSE)
print(records, row.names = FALSE)
