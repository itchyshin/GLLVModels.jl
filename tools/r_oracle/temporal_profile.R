# Rscript --vanilla temporal_profile.R INPUT_TSV OUTPUT_TSV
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
profile <- profile_temporal(independent, level = 0.90, ystep = 0.5)
stopifnot(identical(names(profile), c("estimate", "lower", "upper")),
          all(is.finite(profile)), profile[["lower"]] < profile[["estimate"]],
          profile[["estimate"]] < profile[["upper"]])
dependent <- run("dep", data)
invalid <- tryCatch(profile_temporal(dependent), error = identity)
stopifnot(inherits(invalid, "error"), grepl("temporal_indep", conditionMessage(invalid), fixed=TRUE))
write.table(as.data.frame(as.list(profile)), args[2L], sep="\t", quote=FALSE, row.names=FALSE)
