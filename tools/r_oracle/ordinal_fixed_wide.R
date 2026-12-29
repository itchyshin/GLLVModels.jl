library(gllvmTMB)

args <- commandArgs(TRUE)
out <- args[[1L]]
naming <- args[[2L]] == "naming"
stopifnot(packageVersion("gllvmTMB") == "0.9.3",
          identical(naming, "responses" %in% getNamespaceExports("gllvmTMB")))
wide_term <- if (naming) "responses" else "traits"
long_selector <- if (naming) "response" else "trait"
wide_formula <- as.formula(paste0(wide_term, "(c,a,b) ~ 1"))
wide <- data.frame(unit = 1:200, a = rep(1:2, c(110, 90)),
                   b = rep(1:3, c(40, 65, 95)), c = rep(1:4, c(24, 41, 81, 54)))
for (masked in c(FALSE, TRUE)) {
    data <- wide
    if (masked) {
        data$a[125] <- NA_integer_
        data$b[c(5, 160)] <- NA_integer_
        data$c[87] <- NA_integer_
        data[170, c("a", "b", "c")] <- NA_integer_
    }
    labels <- c("c", "a", "b")
    long <- data.frame(unit=rep(data$unit, 3L),
                       response=factor(rep(labels, each=nrow(data)), levels=labels),
                       value=unlist(data[labels], use.names=FALSE))
    # Reversing long rows preserves the observation keys and declared category order.
    long <- long[rev(seq_len(nrow(long))), ]
    long_formula <- value ~ 0 + response
    for (family in list(ordinal_probit(), ordinal_logit())) {
        control <- gllvmTMBcontrol(se=TRUE, n_init=1L)
        f_wide <- gllvmTMB(wide_formula, data, unit="unit", family=family,
                           control=control, silent=TRUE)
        args_long <- list(formula=long_formula, data=long, unit="unit", family=family,
                          control=control, silent=TRUE)
        args_long[[long_selector]] <- "response"
        f_long <- do.call(gllvmTMB, args_long)
        key <- paste(family$link, if (masked) "masked" else "complete", sep="-")
        stopifnot(nobs(f_wide) == sum(!is.na(long$value)), nobs(f_long) == nobs(f_wide),
                  identical(f_wide$convergence_status, "converged"),
                  identical(f_long$convergence_status, "converged"))
        for (layout in c("wide", "long")) {
            fit <- if (layout == "wide") f_wide else f_long
            d <- fit$data
            prediction <- predict(fit, type="link")
            stopifnot(identical(prediction[[fit$unit_col]], d[[fit$unit_col]]),
                      identical(prediction[[fit$trait_col]], d[[fit$trait_col]]))
            rows <- data.frame(unit = d[[fit$unit_col]],
                               response = as.character(d[[fit$trait_col]]),
                               measured = d[[if (layout == "wide") ".y_wide_" else "value"]],
                               eta = prediction$est)
            rows <- rows[order(rows$unit, rows$response), ]
            write.csv(rows, file.path(out, paste0(key, "-", layout, "-rows.csv")), row.names=FALSE)
            cuts <- extract_cutpoints(fit)
            cuts <- cuts[order(cuts$trait, cuts$cutpoint_index), ]
            write.csv(cuts, file.path(out, paste0(key, "-", layout, "-cuts.csv")), row.names=FALSE)
        }
        stopifnot(abs(as.numeric(logLik(f_wide)-logLik(f_long))) < 1e-7)
        write.table(data.frame(nobs=nobs(f_wide), wide=as.numeric(logLik(f_wide)),
                               long=as.numeric(logLik(f_long))),
                    file.path(out, paste0(key, "-lik.csv")), sep=",", row.names=FALSE)
    }
}
