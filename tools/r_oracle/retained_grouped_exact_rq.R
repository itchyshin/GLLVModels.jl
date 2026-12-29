library(gllvmTMB)
args <- commandArgs(TRUE)
scalar <- args[[1L]]
beta_path <- args[[2L]]
out <- args[[3L]]
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
modern <- "responses" %in% getNamespaceExports("gllvmTMB")
marker <- if (modern) "responses" else "traits"
selector <- if (modern) "response" else "trait"
control <- suppressWarnings(gllvmTMBcontrol(n_init=1L, laplace_auto_refit=FALSE, optimizer="optim",
    optArgs=list(method="BFGS", control=list(reltol=1e-13,maxit=1000))))
families <- list(nb1=nbinom1(), nb2=nbinom2(), gamma=Gamma(link="log"), beta=Beta())
tags <- c(nb1="phi_nbinom1",nb2="phi_nbinom2",gamma="phi_gamma",beta="phi_beta")
for (label in names(families)) for (layout in c("wide","long")) for (policy in c("include","drop")) {
    fixture <- if (label == "beta") beta_path else scalar
    data <- read.csv(file.path(fixture, paste(label,layout,"input.csv",sep="-")))
    rank <- if (label == "nb2") 0L else 1L
    rhs <- if (layout=="wide") "1" else "0 + response"
    lhs <- if (layout=="wide") paste0(marker,"(c,b,a)") else "value"
    if (rank) {
        term <- if (layout=="wide") "1" else "0 + response"
        rhs <- paste0(rhs, " + latent(",term," | unit, d=1, unique=FALSE)")
    }
    formula <- as.formula(paste(lhs,"~",rhs))
    opt <- list(formula=formula,data=data,unit="unit",family=families[[label]],
                missing=miss_control(response=policy),control=control)
    if (layout == "long") opt[[selector]] <- "response"
    fit <- suppressWarnings(do.call(gllvmTMB,opt))
    stopifnot(nobs(fit)==355L, identical(fit$convergence_status,"converged"))
    seed <- 173L
    set.seed(246L)
    before <- .Random.seed
    chosen <- c("a", "c")
    r <- diagnostic_table(residuals(fit,type="randomized_quantile",trait=chosen,
                                   scale="uniform",seed=seed))
    stopifnot(identical(.Random.seed,before))
    rows <- r[[".row"]]
    means <- predict(fit,type="response")$est[rows]
    phi <- fit$report[[tags[[label]]]][r$trait_id]
    ok <- r$status == "ok"
    k <- r$observed[ok]
    m <- means[ok]
    d <- phi[ok]
    cdf <- switch(label,
        nb1=function(y) pnbinom(y, size=m/d, mu=m),
        nb2=function(y) pnbinom(y, size=d, mu=m),
        gamma=function(y) pgamma(y, shape=d, scale=m/d),
        beta=function(y) pbeta(y, shape1=m*d, shape2=(1-m)*d))
    discrete <- label %in% c("nb1","nb2")
    lo <- if (discrete) cdf(k-1) else cdf(k)
    hi <- cdf(k)
    set.seed(seed)
    u <- if (discrete) runif(length(k),lo,hi) else lo
    stopifnot(max(abs(lo-r$cdf_lower[ok])) < 1e-12, max(abs(hi-r$cdf_upper[ok])) < 1e-12,
              max(abs(u-r$u[ok])) < 1e-12,
              all(is.na(r$residual[!ok])),all(r$status[!ok]=="missing_response"))
    plot <- predictive_check(fit,type="rq_qq",trait="c",seed=seed)
    points <- ggplot2::layer_data(plot,1L)[c("x","y")]
    prefix <- file.path(out,paste(label,layout,policy,sep="-"))
    r$unit <- fit$data[[fit$unit_col]][rows]
    r$parameter <- phi
    r$fitted_mean <- means
    write.table(r,paste0(prefix,".tsv"),sep="\t",row.names=FALSE,quote=FALSE)
    write.table(points,paste0(prefix,".qq"),sep="\t",row.names=FALSE,quote=FALSE)
    cat(label,layout,policy,"selected",length(rows),"masked",sum(!ok), 
        "sentinels",paste(unique(r$observed[!ok]),collapse=","),"\n")
}
