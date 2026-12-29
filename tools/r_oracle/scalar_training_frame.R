library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
args <- commandArgs(TRUE)
out <- args[[1L]]
candidate <- "--candidate-names" %in% args[-1L]
marker <- if (candidate) "responses" else "traits"
selector <- if (candidate) "response" else "trait"
labels <- c("a", "b", "c")
selected <- rev(labels)

make_fixture <- function(tag) {
    set.seed(1938L)
    n <- 120L
    mu <- as.vector(exp(outer(rnorm(n), c(.64, -.61, .55)) + rep(c(-.15, .6, 1.15), each = n)))
    shape <- rep(c(2, 4, 6), each = n)
    counts <- switch(tag,
        nb1 = rnbinom(length(mu), size = mu / rep(c(.7, 1.3, 2.2), each = n), mu = mu),
        nb2 = rnbinom(length(mu), size = shape, mu = mu),
        gamma = rgamma(length(mu), shape = shape, scale = mu / shape),
        beta = rbeta(length(mu), shape1 = plogis(log(mu)) * shape,
                     shape2 = (1 - plogis(log(mu))) * shape)
    )
    y <- matrix(counts, n, 3L)
    y[2, 1] <- y[3, 2] <- NA
    y[23, ] <- NA
    y[22, 1] <- switch(tag, gamma = 1, beta = 0.5, 0L)
    wide <- data.frame(unit = seq_len(n), a = y[, 1L], b = y[, 2L], c = y[, 3L])
    long <- do.call(rbind, lapply(labels, function(label) {
        data.frame(unit = wide$unit, response = label, value = wide[[label]])
    }))
    long <- long[c(seq(3L * n, 2L, -2L), seq(1L, 3L * n, 2L)), ]
    wide <- wide[c(seq(17L, n), seq_len(16L)), ]
    list(wide = wide, long = long)
}

check_fit <- function(tag, family, fixture, layout, policy, rank) {
    data <- fixture[[layout]]
    if (layout == "wide") {
        rhs <- if (rank == 1L) "1 + latent(1 | unit, d = 1, unique = FALSE)" else "1"
        f <- as.formula(paste0(marker, "(c, b, a) ~ ", rhs))
        factor_levels <- selected
        response_name <- ".y_wide_"
        label_name <- "trait"
        expected <- data.frame(unit = rep(data$unit, each = 3L),
                               response = rep(selected, nrow(data)),
                               value = as.vector(t(data[selected])))
    } else {
        rhs <- if (rank == 1L) {
            "0 + response + latent(0 + response | unit, d = 1, unique = FALSE)"
        } else {
            "0 + response"
        }
        f <- as.formula(paste("value ~", rhs))
        factor_levels <- labels
        response_name <- "value"
        label_name <- "response"
        expected <- data
    }
    expected <- expected[!is.na(expected$value), ]
    control <- gllvmTMBcontrol(n_init = 1L, laplace_auto_refit = FALSE, optimizer = "optim",
                               optArgs = list(method = "BFGS", control = list(reltol = 1e-13, maxit = 1000)))
    opts <- list(formula = f, data = data, unit = "unit", family = family,
                 missing = miss_control(response = policy), control = control)
    if (layout == "long") opts[[selector]] <- "response"
    fit <- do.call(gllvmTMB, opts)
    frame <- model.frame(fit)
    design <- model.matrix(fit)
    term <- terms(fit)
    outcome <- unname(model.response(frame))
    mask <- fit$tmb_data$is_y_observed
    kept <- if (is.null(mask)) seq_len(nrow(fit$data)) else which(mask == 1L)
    keys <- as.integer(as.character(fit$data$unit[kept]))

    # Both rank-one NB2 starts land on the R boundary. The frame and
    # design still describe their observed inputs; their likelihoods
    # are diagnostic values, not numerical fit references.
    expected_status <- if (tag == "nb2" && rank == 1L) "boundary" else "converged"
    stopifnot(is.numeric(outcome), is.null(dim(outcome)),
              identical(names(frame), c(response_name, label_name)),
              identical(keys, expected$unit),
              identical(as.character(frame[[2L]]), expected$response),
              identical(levels(frame[[2L]]), factor_levels),
              isTRUE(all.equal(as.numeric(outcome), as.numeric(expected$value), tolerance = 0)),
              nrow(frame) == nrow(expected), nrow(design) == nobs(fit), nrow(frame) == nobs(fit),
              nobs(fit) == 355L, identical(fit$convergence_status, expected_status),
              identical(colnames(design), paste0(label_name, factor_levels)),
              identical(attr(term, "intercept"), 0L),
              identical(all.vars(term), c(response_name, label_name)),
              all(design == outer(expected$response, factor_levels, "==")))
    suffix <- if (rank == 1L) "-rank-one" else ""
    prefix <- paste0(tag, "-", layout, suffix, "-", policy)
    path <- file.path(out, prefix)
    write.csv(data.frame(row = seq_len(nobs(fit)), unit = keys,
                         response = as.character(frame[[2L]]), value = outcome),
              paste0(path, "-frame.csv"), row.names = FALSE)
    write.csv(design, paste0(path, "-matrix.csv"), row.names = FALSE)
    writeLines(c(all.vars(term), attr(term, "intercept"), colnames(design)), paste0(path, "-terms.txt"))
    writeLines(names(frame), paste0(path, "-frame-names.txt"))
    ll <- as.numeric(logLik(fit))
    write.csv(data.frame(loglik = ll, nobs = nobs(fit), status = fit$convergence_status),
              paste0(path, "-fit.csv"), row.names = FALSE)
    cat(prefix, "nobs", nobs(fit), "design", paste(dim(design), collapse = "x"),
        "response", typeof(outcome), "names", paste(names(frame), collapse = ","),
        "unit_first", keys[[1L]], "status", fit$convergence_status,
        "loglik", format(ll, digits = 17), "\n")
}

families <- if ("--beta-only" %in% args[-1L]) {
    list(beta = Beta())
} else {
    list(nb1 = nbinom1(), nb2 = nbinom2(), gamma = Gamma(link = "log"))
}
for (tag in names(families)) {
    fixture <- make_fixture(tag)
    for (layout in c("wide", "long")) {
        write.csv(fixture[[layout]], file.path(out, paste(tag, layout, "input.csv", sep = "-")), row.names = FALSE)
        for (policy in c("include", "drop")) check_fit(tag, families[[tag]], fixture, layout, policy, 0L)
        check_fit(tag, families[[tag]], fixture, layout, "include", 1L)
    }
}
