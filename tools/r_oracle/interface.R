# Run against a private installation built from the pin in ledger.py.
lib <- commandArgs(TRUE)[1]
library(gllvmTMB, lib.loc = lib)
ns <- asNamespace("gllvmTMB")
stopifnot(packageVersion("gllvmTMB", lib.loc = lib) == "0.9.3")
exports <- sort(getNamespaceExports(ns), method = "radix")
s <- getNamespaceInfo(ns, "S3methods")
# The optional gllvm::ordiplot registration points to the same implementation.
dups <- duplicated(s[, 1:2, drop = FALSE])
stopifnot(all(s[dups, 1] == "ordiplot"), all(s[dups, 2] == "gllvmTMB_multi"),
          all(s[dups, 3] == "ordiplot.gllvmTMB_multi"),
          all(s[s[, 1] == "ordiplot", 3] == "ordiplot.gllvmTMB_multi"))
s <- s[!dups, , drop = FALSE]
keys <- rbind(data.frame(r_name = exports, kind = "export", s3_class = ""),
              data.frame(r_name = s[,1], kind = "S3", s3_class = s[,2]))
signature <- function(name) {
    f <- get(name, envir = ns, inherits = TRUE)
    stopifnot(is.function(f))
    lines <- deparse(args(f), width.cutoff = 500L)
    paste(trimws(lines[-length(lines)]), collapse = " ")
}
keys$r_args_and_defaults <- vapply(c(exports, s[,3]), signature, "")
stopifnot(all(nzchar(keys$r_args_and_defaults)), !anyDuplicated(keys[1:3]))
# Keep names separate from deparsed defaults (which may contain commas).
keys$r_formals <- vapply(c(exports, s[,3]), function(nm) {
    paste(names(formals(get(nm, envir = ns))), collapse = "|")
}, "")
keys$return_columns <- "unmeasured"
set.seed(1226)
id <- rep(seq_len(100), each = 3)
z <- rnorm(100)[id]
d <- data.frame(id, a = z + rnorm(100)[id] + rnorm(300), b = z/2 + rnorm(100)[id] + rnorm(300), c = -z + rnorm(100)[id] + rnorm(300))
fit <- gllvmTMB(traits(a,b,c) ~ 1 + latent(1 | id, d = 1), data = d, unit = "id")
stopifnot(inherits(fit, "gllvmTMB_multi"))
stopifnot(identical(fit$fit_health$convergence_status, "converged"))
for (nm in c("AIC","BIC","coef","deviance","fitted","logLik","nobs","predict",
             "residuals","sigma","summary","vcov","df.residual","model.matrix","model.frame",
             "terms","tidy","extract_Sigma","extract_Sigma_table","extract_correlations",
             "extract_communality","extract_loadings","getLoadings","getLV","getREsd",
             "getResidualCor","getResidualCov","extract_lv_effects","extract_proportions",
             "extract_latent_scores","extract_residual_cov","extract_residual_cor","VP",
             "check_gllvmTMB","diagnostic_table","profile_targets")) {
    hit <- keys$r_name == nm & keys$s3_class %in% c("", "gllvmTMB_multi")
    stopifnot(any(hit))
    value <- tryCatch(if (nm == "diagnostic_table") diagnostic_table(residuals(fit))
                      else match.fun(nm)(fit), error = identity)
    if (inherits(value, "error")) {
        expected <- c(sigma = "not defined", extract_lv_effects = "predictor-informed")
        if (!nm %in% names(expected) ||
            !grepl(expected[[nm]], conditionMessage(value), fixed = TRUE)) stop(value)
        keys$return_columns[hit] <- "error on fixture"
        next
    }
    labels <- if (is.matrix(value)) colnames(value) else names(value)
    keys$return_columns[hit] <- paste0(class(value)[1], "(", paste(labels, collapse = "|"), ")")
}
write.csv(keys, stdout(), row.names = FALSE)
