library(gllvmTMB)
args <- commandArgs(TRUE)
stopifnot(length(args) == 6L, as.character(packageVersion("gllvmTMB")) == "0.9.3")
style <- args[[1L]]
fixture <- args[[2L]]
output <- args[[3L]]
checkout <- normalizePath(args[[4L]])
options(gllvmTMB.GLLVModels.jl.path=checkout, gllvmTMB.julia_project=normalizePath(args[[5L]]),
        gllvmTMB.julia_home=normalizePath(args[[6L]]), gllvmTMB.julia_gamma_shared_shape=TRUE)
stopifnot(identical("responses" %in% getNamespaceExports("gllvmTMB"), style == "naming"))
families <- list(nb1=nbinom1(), nb2=nbinom2(), gamma=Gamma(link="log"))
accessors <- list(model.frame=model.frame, model.matrix=model.matrix, terms=terms)
results <- list()
for (tag in names(families)) {
    for (layout in c("wide", "long")) {
        data <- read.csv(file.path(fixture, paste0(tag, "-", layout, "-input.csv")))
        if (layout == "wide") {
            marker <- if (style == "pin") "traits" else "responses"
            formula <- as.formula(paste0(marker, "(c, b, a) ~ 1 + latent(1 | unit, d=1, unique=FALSE)"))
        } else {
            formula <- value ~ 0 + response + latent(0 + response | unit, d=1, unique=FALSE)
        }
        options <- list(formula=formula, data=data, unit="unit", family=families[[tag]],
                        engine="julia", missing=miss_control(response="include"))
        if (layout == "long") {
            selector <- if (style == "pin") "trait" else "response"
            options[[selector]] <- "response"
        }
        fit <- withCallingHandlers(do.call(gllvmTMB, options),
                                   gllvmTMB_julia_gamma_shared_shape=function(w) invokeRestart("muffleWarning"))
        stopifnot(inherits(fit, "gllvmTMB_julia"), nobs(fit) == 355L, is.finite(logLik(fit)),
                  is.null(fit[["formula", exact=TRUE]]), is.null(fit[["data", exact=TRUE]]))
        errors <- lapply(accessors, function(accessor) tryCatch(accessor(fit), error=identity))
        stopifnot(all(vapply(errors, inherits, FALSE, "gllvmTMB_training_frame_unavailable")),
                  all(vapply(errors, function(err) grepl("stores no formula or training data",
                                                        conditionMessage(err), fixed=TRUE), FALSE)))
        results[[paste(tag, layout)]] <- data.frame(
            family=tag, layout=layout, nobs=nobs(fit), accessor=names(accessors),
            condition=vapply(errors, function(err) class(err)[1L], ""))
        cat(style, tag, layout, nobs(fit), "measured cells and three exact refusals\n")
    }
}
stopifnot(as.character(packageVersion("JuliaCall")) == "0.17.6",
          identical(normalizePath(JuliaCall::julia_eval("pathof(GLLVModels)")),
                    normalizePath(file.path(checkout, "src", "GLLVModels.jl"))))
write.table(do.call(rbind, results), output, row.names=FALSE, quote=FALSE, sep="\t")
