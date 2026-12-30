# Arguments: counts.csv, output directory, installed R library, pin or candidate.
args <- commandArgs(TRUE)
suppressPackageStartupMessages(library(gllvmTMB, lib.loc=args[3]))
base <- read.csv(args[1])
labels <- c("t1", "t2", "t3")
legacy <- args[4] == "pin"
control <- gllvmTMBcontrol(aghq=15L, aghq_ridge=Inf, se=FALSE)
for (scenario in c("complete", "masked")) {
    wide <- base
    wide$unit <- factor(wide$unit, levels=wide$unit)
    if (scenario == "masked") {
        wide$t2[3] <- wide$t1[6] <- NA
        wide[nrow(wide), labels] <- NA
    }
    long <- data.frame(unit=rep(wide$unit, length(labels)),
                       response=factor(rep(labels, each=nrow(wide)), levels=labels),
                       value=unlist(wide[labels], use.names=FALSE))
    formula <- if (legacy) {
        traits(t1, t2, t3) ~ 1 + latent(1 | unit, d=1, unique=FALSE)
    } else {
        responses(t1, t2, t3) ~ 1 + latent(1 | unit, d=1, unique=FALSE)
    }
    missing <- miss_control(response="include")
    wide_fit <- gllvmTMB(formula, wide, unit="unit", family=poisson(), control=control, missing=missing)
    call <- list(formula=value ~ 0 + response + latent(0 + response | unit, d=1, unique=FALSE),
                 data=long, unit="unit", family=poisson(), control=control, missing=missing)
    call[[if (legacy) "trait" else "response"]] <- "response"
    long_fit <- do.call(gllvmTMB, call)
    report <- function(fit) {
        stopifnot(isTRUE(fit$aghq$used), isTRUE(fit$aghq$converged), !isTRUE(fit$aghq$nested_poisson),
                  fit$aghq$k == 15L, nobs(fit) == sum(!is.na(long$value)))
        out <- predict(fit, type="link")
        on_response <- predict(fit, type="response")
        unit <- as.character(out$unit)
        response <- as.character(out[[fit$trait_col]])
        stopifnot(identical(out$unit, on_response$unit),
                  identical(out[[fit$trait_col]], on_response[[fit$trait_col]]),
                  identical(fitted(fit, type="link"), as.numeric(out$est)),
                  identical(fitted(fit), as.numeric(on_response$est)),
                  max(abs(on_response$est - exp(out$est))) < 1e-12)
        data.frame(unit=unit, response=response, link=out$est,
                   mean=on_response$est)[order(as.integer(unit), match(response, labels)),]
    }
    wide_report <- report(wide_fit)
    long_report <- report(long_fit)
    gap <- max(abs(wide_report$link - long_report$link))
    llgap <- abs(as.numeric(logLik(wide_fit) - logLik(long_fit)))
    stopifnot(nrow(wide_report) == nrow(long), nrow(long_report) == nrow(long),
              identical(wide_report$unit, long_report$unit), identical(wide_report$response, long_report$response),
              gap < 1e-5, llgap < 1e-8)
    write.table(wide_report, file.path(args[2], paste0(scenario, "-link.tsv")),
                sep="\t", row.names=FALSE, quote=FALSE)
    cat(scenario, "observations", nobs(wide_fit), "rows", nrow(wide_report),
        "layout link gap", gap, "layout likelihood gap", llgap, "\n")
}
