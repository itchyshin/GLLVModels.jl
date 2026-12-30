# Arguments: counts.csv, output directory, installed pinned R library.
args <- commandArgs(TRUE)
suppressPackageStartupMessages(library(gllvmTMB, lib.loc = args[3]))
wide <- read.csv(args[1])
for (scenario in c("complete", "masked")) {
    data <- wide
    if (scenario == "masked") {
        data$t2[3] <- NA
        data$t1[6] <- NA
        data[nrow(data), 1:3] <- NA
    }
    fit <- gllvmTMB(traits(t1, t2, t3) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
                  data, unit="unit", family=poisson(),
                  control=gllvmTMBcontrol(aghq=15L, aghq_ridge=Inf, se=FALSE),
                  missing=miss_control(response="include"))
    cat(scenario, "AGHQ", fit$aghq$used, fit$aghq$nested_poisson, fit$aghq$converged,
        "nobs", nobs(fit), "logLik", as.numeric(logLik(fit)), "\n")
    stopifnot(isTRUE(fit$aghq$used), !isTRUE(fit$aghq$nested_poisson), isTRUE(fit$aghq$converged))
    full <- residuals(fit, seed=420L)
    selected <- residuals(fit, seed=420L, trait="t2")
    uniform <- residuals(fit, seed=420L, trait="t2", scale="uniform")
    plot <- predictive_check(fit, type="rq_qq", seed=420L, trait="t2")
    points <- ggplot2::ggplot_build(plot)$data[[1]]
    eta <- predict(fit, type="link")$est
    stopifnot(nrow(full) == length(eta), nrow(full) == nrow(data)*3L,
              nrow(selected) == nrow(data), nrow(points) == sum(is.finite(selected$residual)))
    stopifnot(max(abs(full$cdf_upper - ppois(full$observed, exp(eta))),na.rm=TRUE) < 1e-13)
    full$eta <- as.numeric(eta)
    stopifnot(identical(is.na(selected$residual), is.na(uniform$residual)),
              isTRUE(all.equal(points$y, sort(selected$residual, na.last = NA), tolerance = 1e-13)))
    write.table(full, file.path(args[2], paste0(scenario,"-full.tsv")),
                sep="\t", row.names=FALSE, quote=FALSE)
    write.table(selected, file.path(args[2], paste0(scenario,"-selected.tsv")),
                sep="\t", row.names=FALSE, quote=FALSE)
    write.table(uniform, file.path(args[2], paste0(scenario,"-uniform.tsv")),
                sep="\t", row.names=FALSE, quote=FALSE)
    write.table(points[c("x","y")], file.path(args[2], paste0(scenario,"-points.tsv")),
                sep="\t", row.names=FALSE, quote=FALSE)
    writeLines(sprintf("%.17g", logLik(fit)), file.path(args[2], paste0(scenario,"-likelihood.txt")))

    draws <- 1000L
    limit <- 4L
    keep <- full$trait == "t2" & full$status == "ok"
    sample_counts <- full$observed[keep]
    conditional_rates <- exp(eta[keep])
    fixed_eta <- predict(fit, type="link", re_form=~0)$est[keep]
    loading <- fit$report$Lambda_B[2L, 1L]
    stopifnot(length(unique(fixed_eta)) == 1L, abs(loading) > 0.1)
    for (conditional in c(TRUE, FALSE)) {
        mode <- if (conditional) "conditional" else "marginal"
        root <- predictive_check(fit, type="rootogram", trait="t2", max_count=limit,
                                 seed=735L, nsim=draws, condition_on_RE=conditional)
        bins <- diagnostic_table(root)
        observed <- tabulate(pmin(sample_counts, limit + 1L) + 1L, nbins=limit + 2L)
        stopifnot(identical(as.integer(bins$observed), observed),
                  all(bins$nsim == draws), abs(sum(bins$expected) - length(sample_counts)) < 1e-12,
                  isTRUE(all.equal(bins$root_diff, sqrt(bins$observed) - sqrt(bins$expected))))
        bin_probability <- function(k, rates) {
            if (k <= limit) dpois(k, rates) else ppois(limit, rates, lower.tail=FALSE)
        }
        for (k in 0:(limit + 1L)) {
            pr <- if (conditional) {
                bin_probability(k, conditional_rates)
            } else {
                value <- integrate(function(z) {
                    dnorm(z) * bin_probability(k, exp(fixed_eta[1L] + loading * z))
                }, -10, 10, abs.tol=1e-11)$value
                rep(value, length(sample_counts))
            }
            mc_se <- sqrt(sum(pr * (1 - pr)) / draws)
            stopifnot(abs(bins$expected[k + 1L] - sum(pr)) < 6 * mc_se + 0.01)
        }
        layer <- ggplot2::ggplot_build(root)$data[[2L]]
        stopifnot(isTRUE(all.equal(layer$y, bins$root_diff)))
        write.table(bins, file.path(args[2], paste0(scenario, "-rootogram-", mode, ".tsv")),
                    sep="\t", row.names=FALSE, quote=FALSE)
    }
}
