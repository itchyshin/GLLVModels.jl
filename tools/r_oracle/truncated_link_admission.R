library(gllvmTMB)
args <- commandArgs(TRUE)
style <- args[[1L]]
output <- args[[2L]]
fixture <- args[[3L]]
stopifnot(packageVersion("gllvmTMB") == "0.9.3",
          identical("responses" %in% getNamespaceExports("gllvmTMB"), style == "naming"))
selector <- if (style == "pin") "trait" else "response"
wide <- data.frame(unit=1:36, a=rep(c(1L,1L,1L,2L,3L,12L), 6L),
                   b=rep(c(1L,1L,2L,4L,6L,18L), 6L))
long <- data.frame(unit=rep(wide$unit, each=2), response=rep(c("a","b"), nrow(wide)),
                   value=as.vector(t(wide[c("a","b")])))
wide_formula <- if (style == "pin") traits(a,b) ~ 1 else responses(a,b) ~ 1
long_args <- c(list(formula=value ~ 0 + response, data=long, unit="unit"),
               setNames(list("response"), selector))
wide_args <- list(formula=wide_formula, data=wide, unit="unit")
families <- list(truncated_poisson=truncated_poisson, truncated_nbinom2=truncated_nbinom2)
rows <- list()
for (name in names(families)) {
    constructor <- families[[name]]
    control <- do.call(gllvmTMB, c(long_args, list(family=constructor())))
    stopifnot(nobs(control) == 72L, is.finite(logLik(control)))
    for (requested in c("identity", "sqrt", "logit", "probit", "cauchit", "cloglog", "1/mu^2", "inverse")) {
        descriptor <- constructor(requested)
        stopifnot(identical(descriptor$family, name), identical(descriptor$link, requested))
        for (call in list(long_args, wide_args)) {
            rejected <- tryCatch(do.call(gllvmTMB, c(call, list(family=descriptor))), error=identity)
            stopifnot(inherits(rejected, "error"),
                      grepl(paste0(name, ": only the log link is currently supported."),
                            conditionMessage(rejected), fixed=TRUE))
        }
        eta <- 0.8
        inverse <- if (name == "truncated_poisson") descriptor$linkinv(eta) else descriptor$linkinv(eta, phi=2.5)
        rows[[length(rows)+1L]] <- data.frame(family=name, link=requested,
            forward=descriptor$linkfun(0.4), inverse=inverse)
    }
    stopifnot(inherits(tryCatch(constructor("invalid"),error=identity), "error"))
}
beta_wide <- read.csv(file.path(fixture, "beta-wide-input.csv"))
beta_long <- read.csv(file.path(fixture, "beta-long-input.csv"))
formula <- if (style == "pin") traits(c,b,a) ~ 1 else responses(c,b,a) ~ 1
beta_calls <- list(list(formula=formula,data=beta_wide,unit="unit"),
                   c(list(formula=value ~ 0+response,data=beta_long,unit="unit"),
                     setNames(list("response"), selector)))
for (call in beta_calls) {
    fit <- do.call(gllvmTMB,c(call,list(family=Beta(),missing=miss_control(response="include"))))
    stopifnot(nobs(fit)==355L, inherits(fit,"gllvmTMB_multi"))
    for (defer in c(TRUE, FALSE)) {
        error <- tryCatch(update(fit, evaluate=defer),error=identity)
        stopifnot(inherits(error,"error"),
                  grepl("supported for temporal latent and prior-table fits",conditionMessage(error),fixed=TRUE))
    }
}
control_rows <- do.call(rbind, rows)
write.table(control_rows, output, sep="\t", quote=FALSE, row.names=FALSE)
cat(style, "16 descriptor cases, 32 fit refusals, and four ordinary Beta update refusals\n")
