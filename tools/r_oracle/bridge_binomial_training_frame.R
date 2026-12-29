suppressPackageStartupMessages(library(gllvmTMB))
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
args <- commandArgs(TRUE)
stopifnot(length(args) == 6L, args[[1L]] %in% c("pin", "naming"))
style <- args[[1L]]
fixture <- args[[2L]]
out <- args[[3L]]
checkout <- normalizePath(args[[4L]])
options(gllvmTMB.GLLVModels.jl.path = checkout,
        gllvmTMB.julia_project = normalizePath(args[[5L]]),
        gllvmTMB.julia_home = normalizePath(args[[6L]]))
stopifnot(identical("responses" %in% getNamespaceExports("gllvmTMB"), style == "naming"))
dir.create(out, recursive = TRUE, showWarnings = FALSE)

raw <- read.delim(file.path(fixture, "input.tsv"), header = FALSE)
names(raw) <- c("unit", "s1", "f1", "s2", "s3", "s4")
stopifnot(nrow(raw) == 100L, !anyNA(raw), length(unique(raw$s1 + raw$f1)) == 5L)
wide <- if (style == "pin") "traits" else "responses"
formula <- as.formula(sprintf(
  "%s(r1=cbind(s1,f1), r2=s2, r3=s3, r4=s4) ~ 1 + latent(1 | unit, d=1, unique=FALSE)", wide
))
fit <- gllvmTMB(formula, raw, unit = "unit", family = binomial("logit"), engine = "julia",
                 missing = miss_control(response = "include"))
stopifnot(inherits(fit, "gllvmTMB_julia"),
          as.character(packageVersion("JuliaCall")) == "0.17.6",
          identical(normalizePath(JuliaCall::julia_eval("pathof(GLLVModels)")),
                    normalizePath(file.path(checkout, "src", "GLLVModels.jl"))))
prob <- fitted(fit)
olden <- as.matrix(read.delim(file.path(fixture, "logit-prob.tsv"), header = FALSE))
stopifnot(identical(rownames(prob), paste0("r", 1:4)), identical(colnames(prob), raw$unit),
          max(abs(prob - olden)) < 1e-9)

# Use exact field names. Neither fitted arguments nor payload arrays replace these slots.
stopifnot(is.null(fit[["formula", exact=TRUE]]), is.null(fit[["data", exact=TRUE]]))
methods <- list(model.frame = stats::model.frame, model.matrix = stats::model.matrix,
                terms = stats::terms)
errors <- lapply(methods, function(fun) tryCatch(fun(fit), error = identity))
stopifnot(all(vapply(errors, inherits, logical(1), "gllvmTMB_training_frame_unavailable")))
first_line <- vapply(errors, function(x) strsplit(conditionMessage(x), "\n")[[1L]][1L], "")
stopifnot(all(first_line == "Cannot rebuild the fixed-effect model frame from this fit."),
          all(vapply(errors, function(x) grepl("stores no formula or training data", conditionMessage(x),
                                               fixed=TRUE), FALSE)))
ll <- logLik(fit)
stopifnot(nobs(fit) == 400L, df.residual(fit) == nobs(fit) - attr(ll, "df"),
          is.finite(as.numeric(ll)))
write.table(data.frame(accessor = names(errors), condition = vapply(errors, function(e) class(e)[1L], ""),
                       message = first_line), file.path(out,"accessors.tsv"), sep="\t", quote=FALSE,
            row.names=FALSE)
write.table(data.frame(nobs=nobs(fit), df=attr(ll,"df"), residual_df=df.residual(fit),
                       loglik=as.numeric(ll), formula_is_null=TRUE, data_is_null=TRUE),
            file.path(out,"fit.tsv"), sep="\t", quote=FALSE, row.names=FALSE)
write.table(prob, file.path(out,"probs.tsv"), sep="\t", quote=FALSE, row.names=FALSE, col.names=FALSE)
cat("Actual", style, "JuliaCall grouped-binomial fit:", nobs(fit), "measured cells, residual df",
    df.residual(fit), "and three exact condition refusals\n")
