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
    scores <- getLV(fit, rotate="none")
    stopifnot(identical(scores, extract_latent_scores(fit)), is.null(getLV(fit, level="unit_obs")))
    stopifnot(nrow(scores) == nrow(data), ncol(scores) == 1L,
              setequal(rownames(scores), as.character(data$unit)))
    se_result <- tryCatch(getLV(fit, se=TRUE), error=conditionMessage)
    stopifnot(is.character(se_result), grepl("AGHQ", se_result, fixed=TRUE))
    if (scenario == "masked") stopifnot(abs(scores[as.character(tail(data$unit,1)),1]) < 1e-14)
    out <- data.frame(unit=rownames(scores), score=scores[, 1],
                      loading=rep(fit$report$Lambda_B[1, 1], nrow(scores)))
    write.table(out, file.path(args[2], paste0(scenario, "-scores.tsv")),
                sep="\t", row.names=FALSE, quote=FALSE)
    cat("Score uncertainty refusal:", se_result, "\n")
}
