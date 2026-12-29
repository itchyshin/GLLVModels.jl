library(gllvmTMB)
args <- commandArgs(TRUE)
input <- args[[1L]]
out <- args[[2L]]
named <- args[[3L]] == "naming"
stopifnot(packageVersion("gllvmTMB") == "0.9.3",
          identical("responses" %in% getNamespaceExports("gllvmTMB"), named))
options(digits = 17)
control <- gllvmTMBcontrol(n_init = 1L, laplace_auto_refit = FALSE, optimizer = "optim",
    optArgs = list(method = "BFGS", control = list(reltol = 1e-13, maxit = 1000)))
for (layout in c("wide", "long")) {
    data <- read.csv(file.path(input, paste0(layout, ".csv")))
    formula <- if (layout == "long") {
        cbind(value, failure) ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE)
    } else {
        marker <- if (named) "responses" else "traits"
        as.formula(paste0(marker, "(c = cbind(c,cf), b = cbind(b,bf), a = cbind(a,af))",
                          " ~ 1 + latent(1 | unit, d = 1, unique = FALSE)"))
    }
    for (policy in c("include", "drop")) {
        opts <- list(formula = formula, data = data, unit = "unit", family = binomial(),
                     missing = miss_control(response = policy), control = control)
        if (layout == "long") opts[[if (named) "response" else "trait"]] <- "response"
        fit <- do.call(gllvmTMB, opts)
        stopifnot(nobs(fit) == 353L, identical(fit$convergence_status, "converged"))
        id <- paste(layout, policy, sep = "-")
        for (scale in c("normal", "uniform")) {
            subset <- if (scale == "uniform") c("a","c") else NULL
            set.seed(4313)
            before <- .Random.seed
            object <- residuals(fit, type = "randomized_quantile", trait = subset, seed = 4371L,
                                scale = scale)
            stopifnot(identical(before, .Random.seed))
            tab <- diagnostic_table(object)
            rows <- tab[[".row"]]
            tab$unit <- as.character(fit$data[[fit$unit_col]])[rows]
            tab$trials <- fit$tmb_data$n_trials[rows]
            tab$prob <- plogis(gllvmTMB:::.aghq_conditional_training_eta(fit)[rows])
            ok <- tab$status == "ok"
            lo <- pbinom(tab$observed[ok] - 1, tab$trials[ok], tab$prob[ok])
            hi <- pbinom(tab$observed[ok], tab$trials[ok], tab$prob[ok])
            stopifnot(max(abs(lo - tab$cdf_lower[ok])) < 1e-13,
                      max(abs(hi - tab$cdf_upper[ok])) < 1e-13,
                      sum(!ok) == if (policy == "drop") 0 else sum(is.na(tab$residual)),
                      length(unique(tab$trials[ok])) > 1L)
            if (scale == "normal") {
                stopifnot(sum(ok) == 353L,
                          nrow(tab) == if (policy == "include") 360L else 353L)
            }
            write.table(tab, file.path(out, paste(id, scale, "tsv", sep = ".")), sep = "\t",
                        row.names = FALSE, quote = FALSE, na = "NA")
        }
        plot <- predictive_check(fit, type = "rq_qq", trait = "c", seed = 4371L)
        points <- ggplot2::layer_data(plot, 1L)[c("x", "y")]
        write.table(points, file.path(out, paste0(id, ".qq.tsv")), sep = "\t",
                    row.names = FALSE, quote = FALSE)
        cat(id, nobs(fit), "\n")
    }
}
