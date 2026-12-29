library(gllvmTMB)
args <- commandArgs(TRUE)
style <- args[[1L]]
output <- args[[2L]]
checkout <- normalizePath(args[[3L]])
options(gllvmTMB.GLLVModels.jl.path=checkout, gllvmTMB.julia_project=normalizePath(args[[4L]]),
        gllvmTMB.julia_home=normalizePath(args[[5L]]))
stopifnot(packageVersion("gllvmTMB") == "0.9.3",
          identical("responses" %in% getNamespaceExports("gllvmTMB"), style == "naming"))
RNGkind("Mersenne-Twister", "Inversion", "Rejection")
set.seed(621L)
n <- 80L
score <- rnorm(n)
wide <- data.frame(unit=sprintf("u%03d", seq_len(n)),
                   a=0.4 + 0.7*score + rnorm(n, sd=0.5),
                   b=rpois(n, exp(0.6 - 0.5*score)),
                   c=rbinom(n, 1L, plogis(-0.4 + 0.8*score)))
long <- data.frame(unit=rep(wide$unit, each=3L), response=rep(c("a","b","c"), n),
                   value=as.vector(t(wide[c("a","b","c")])))
families <- list(a=gaussian(), b=poisson(), c=binomial())
marker <- if (style == "pin") "traits" else "responses"
selector <- if (style == "pin") "trait" else "response"
wide_formula <- as.formula(paste0(marker, "(a,b,c) ~ 1 + latent(1 | unit, d=1, unique=FALSE)"))
long_formula <- value ~ 0 + response + latent(0 + response | unit, d=1, unique=FALSE)
accessors <- list(model.frame=model.frame, model.matrix=model.matrix, terms=terms)
results <- list()
for (shape in c("wide", "long")) {
    arguments <- list(unit="unit", family=families, engine="julia")
    if (shape == "wide") {
        arguments <- c(list(formula=wide_formula, data=wide), arguments)
    } else {
        arguments <- c(list(formula=long_formula, data=long), arguments)
        arguments[[selector]] <- "response"
    }
    fit <- do.call(gllvmTMB, arguments)
    stopifnot(inherits(fit,"gllvmTMB_julia"), is.finite(logLik(fit)), nobs(fit)==3L*n,
              is.null(fit[["formula",exact=TRUE]]), is.null(fit[["data",exact=TRUE]]))
    errors <- lapply(accessors, function(fun) tryCatch(fun(fit), error=identity))
    stopifnot(all(vapply(errors, inherits, FALSE,"gllvmTMB_training_frame_unavailable")),
              all(vapply(errors, function(e) grepl("stores no formula or training data",
                                                   conditionMessage(e), fixed=TRUE), FALSE)))
    results[[shape]] <- data.frame(layout=shape, nobs=nobs(fit), accessor=names(errors),
                                  condition=vapply(errors, function(e) class(e)[1L], ""))
}
stopifnot(packageVersion("JuliaCall") == "0.17.6",
          identical(normalizePath(JuliaCall::julia_eval("pathof(GLLVModels)")),
                    normalizePath(file.path(checkout, "src", "GLLVModels.jl"))))
write.table(do.call(rbind, results), output, row.names=FALSE, quote=FALSE, sep="\t")
writeLines(c("unit\ta\tb\tc", sprintf("%s\t%.17g\t%d\t%d",wide$unit,wide$a,wide$b,wide$c)),
           sub("\\.tsv$", "-data.tsv", output))
