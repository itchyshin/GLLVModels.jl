library(gllvmTMB)
args <- commandArgs(TRUE)
style <- args[[1L]]
runtime <- normalizePath(args[[2L]])
output <- args[[3L]]
checkout <- normalizePath(args[[4L]])
options(gllvmTMB.GLLVModels.jl.path=checkout, gllvmTMB.julia_project=normalizePath(args[[5L]]),
        gllvmTMB.julia_home=normalizePath(args[[6L]]))
stopifnot(packageVersion("gllvmTMB") == "0.9.3",
          identical("responses" %in% getNamespaceExports("gllvmTMB"), style == "naming"))
fixtures <- file.path(runtime, "response-kernel-coefficients")
beta <- read.delim(file.path(fixtures, "bridge-beta/pin/beta-masked-input.tsv"), header=FALSE,
                   col.names=c("unit", "a", "b", "c", "d"))
binomial <- read.delim(file.path(fixtures, "bridge-binomial-masked/pin/input.tsv"), header=FALSE,
                       col.names=c("unit", "s1", "f1", "b", "c", "d"))
ordinal <- beta
for (response in names(ordinal)[-1L]) {
    breaks <- quantile(ordinal[[response]], probs=seq(0,1,length.out=5), na.rm=TRUE)
    ordinal[[response]] <- cut(ordinal[[response]], breaks, labels=FALSE, include.lowest=TRUE)
}
marker <- if (style == "pin") "traits" else "responses"
make_formula <- function(lhs) {
    as.formula(paste0(marker, "(", lhs, ") ~ 1 + latent(1 | unit, d=1, unique=FALSE)"))
}
ordinary <- make_formula("a,b,c,d")
counts <- make_formula("a=cbind(s1,f1),b,c,d")
cases <- list(beta=list(Beta(), beta, ordinary),
              ordinal=list(ordinal_logit(), ordinal, ordinary),
              ordinal_probit=list(ordinal_probit(), ordinal, ordinary),
              binomial_probit=list(binomial("probit"), binomial, counts),
              binomial_cloglog=list(binomial("cloglog"), binomial, counts))
accessors <- list(model.frame=model.frame, model.matrix=model.matrix, terms=terms)
results <- list()
for (tag in names(cases)) {
    spec <- cases[[tag]]
    fit <- gllvmTMB(spec[[3L]], data=spec[[2L]], family=spec[[1L]], unit="unit", engine="julia",
                    missing=miss_control(response="include"))
    stopifnot(inherits(fit, "gllvmTMB_julia"), is.finite(logLik(fit)),
              is.null(fit[["formula", exact=TRUE]]), is.null(fit[["data", exact=TRUE]]))
    expected <- if (grepl("^binomial", tag)) {
        input <- spec[[2L]]
        sum(!is.na(input$s1 + input$f1) & input$s1 + input$f1 > 0) +
            sum(!is.na(input[c("b", "c", "d")]))
    } else {
        sum(!is.na(spec[[2L]][-1L]))
    }
    stopifnot(nobs(fit) == expected)
    errs <- lapply(accessors, function(fun) tryCatch(fun(fit), error=identity))
    stopifnot(all(vapply(errs, inherits, FALSE, "gllvmTMB_training_frame_unavailable")),
              all(vapply(errs, function(e) grepl("stores no formula or training data",
                                                 conditionMessage(e), fixed=TRUE), FALSE)))
    results[[tag]] <- data.frame(family=tag,nobs=nobs(fit),accessor=names(errs),
                                 condition=vapply(errs, function(e) class(e)[1L], ""))
    cat(style, tag, nobs(fit), "measured and three verified refusals\n")
}
stopifnot(packageVersion("JuliaCall") == "0.17.6",
          identical(normalizePath(JuliaCall::julia_eval("pathof(GLLVModels)")),
                    normalizePath(file.path(checkout, "src", "GLLVModels.jl"))))
write.table(do.call(rbind, results), output, row.names=FALSE, quote=FALSE, sep="\t")
write.table(ordinal, sub("\\.tsv$", "-ordinal.tsv", output), row.names=FALSE, quote=FALSE, sep="\t")
