# Rscript --vanilla temporal_selection.R INPUT_TSV OUTPUT_TSV
library(gllvmTMB)
args <- commandArgs(TRUE)
data <- read.delim(args[1L])
mode <- if ("responses" %in% getNamespaceExports("gllvmTMB")) "response" else "trait"
names(data)[3L] <- mode
data[[mode]] <- factor(data[[mode]], levels = c("t1", "t2", "t3"))
control <- gllvmTMBcontrol(n_init = 1L, se = FALSE, optimizer = "optim",
    optArgs = list(method = "BFGS", control = list(reltol = 1e-15, maxit = 5000)),
    optimizer_passes = 3L)
run <- function(kind, rows) {
    options <- if (kind == "latent") ", d = 1, unique = TRUE" else ""
    formula <- as.formula(sprintf("value ~ 0 + %s + temporal_%s(0 + %s | series, time = occasion%s)",
                                  mode, kind, mode, options))
    settings <- list(formula, rows, unit = "series", family = gaussian(), control = control, silent = TRUE)
    settings[[mode]] <- mode
    do.call(gllvmTMB, settings)
}
independent <- run("indep", data)
dependent <- run("dep", data)
latent <- run("latent", data)
out <- compare_temporal(latent = latent, independent = independent, dependent = dependent)
stopifnot(identical(names(out), c("model", "logLik", "df", "AIC", "convergence")),
          all(out$convergence == 0L), all(abs(out$AIC - (-2 * out$logLik + 2 * out$df)) < 1e-10))
invalid <- tryCatch(compare_temporal(latent = latent), error = identity)
stopifnot(inherits(invalid, "error"), grepl("at least two named", conditionMessage(invalid)))
reversed <- run("indep", data[rev(seq_len(nrow(data))), ])
invalid <- tryCatch(compare_temporal(latent = latent, reversed = reversed), error = identity)
stopifnot(inherits(invalid, "error"), grepl("identical response rows and ordering", conditionMessage(invalid)))
write.table(out, args[2L], sep = "\t", quote = FALSE, row.names = FALSE)
