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
}
