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
    value <- logLik(fit)
    n <- nobs(fit)
    k <- attr(value, "df")
    residual <- df.residual(fit)
    aic <- AIC(fit)
    bic <- BIC(fit)
    stopifnot(n == sum(!is.na(data[, 1:3])), n == attr(value, "nobs"),
              k == 6L, residual == n - k,
              abs(aic - (2*k - 2*as.numeric(value))) < 1e-12,
              abs(bic - (log(n)*k - 2*as.numeric(value))) < 1e-12)
    write.table(data.frame(loglik=as.numeric(value), measured=n, parameters=k,
                           residual=residual, aic=aic, bic=bic),
                file.path(args[2], paste0(scenario, "-criteria.tsv")),
                sep="\t", row.names=FALSE, quote=FALSE)
}
