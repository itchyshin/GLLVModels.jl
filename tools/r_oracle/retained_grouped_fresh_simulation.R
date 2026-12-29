library(gllvmTMB)
args <- commandArgs(TRUE)
scalar <- args[[1L]]
beta_path <- args[[2L]]
out <- args[[3L]]
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
modern <- "responses" %in% getNamespaceExports("gllvmTMB")
marker <- if (modern) "responses" else "traits"
selector <- if (modern) "response" else "trait"
control <- gllvmTMBcontrol(n_init=1L, laplace_auto_refit=FALSE, optimizer="optim",
    optArgs=list(method="BFGS", control=list(reltol=1e-13,maxit=1000)))
families <- list(nb1=nbinom1(), nb2=nbinom2(), gamma=Gamma(link="log"), beta=Beta())
tags <- c(nb1="phi_nbinom1",nb2="phi_nbinom2",gamma="phi_gamma",beta="phi_beta")
nsim <- 5L
seed <- 621L
for (family in names(families)) for (layout in c("wide","long")) for (policy in c("include","drop")) {
    fixture <- if (family == "beta") beta_path else scalar
    data <- read.csv(file.path(fixture, paste(family,layout,"input.csv",sep="-")))
    rank <- if (family == "nb2") 0L else 1L
    rhs <- if (layout=="wide") "1" else "0 + response"
    lhs <- if (layout=="wide") paste0(marker,"(c,b,a)") else "value"
    if (rank) {
        term <- if (layout=="wide") "1" else "0 + response"
        rhs <- paste0(rhs, " + latent(",term," | unit, d=1, unique=FALSE)")
    }
    opt <- list(formula=as.formula(paste(lhs,"~",rhs)),data=data,unit="unit",
                family=families[[family]],missing=miss_control(response=policy),control=control)
    if (layout=="long") opt[[selector]] <- "response"
    fit <- suppressWarnings(do.call(gllvmTMB,opt))
    stopifnot(nobs(fit)==355L, identical(fit$convergence_status,"converged"))
    fresh <- data.frame(row=1:6, unit=c(23L, 5L, 999L, 5L, NA_integer_, 5L),
                        response=c("a","c","b","a","c","c"))
    grid <- fresh; names(grid)[3L] <- fit$trait_col
    eta <- suppressMessages(predict(fit, newdata=grid, type="link"))$est
    mu <- if (family=="beta") plogis(eta) else exp(eta)
    response_id <- match(fresh$response, levels(fit$data[[fit$trait_col]]))
    phi <- fit$report[[tags[[family]]]][response_id]
    stopifnot(!anyNA(phi),length(unique(phi))==3L)
    draw <- function(i) switch(family,
        nb1=rnbinom(1L,size=mu[i]/phi[i],mu=mu[i]),
        nb2=rnbinom(1L,size=phi[i],mu=mu[i]),
        gamma=rgamma(1L,shape=phi[i],scale=mu[i]/phi[i]),
        beta=rbeta(1L,shape1=mu[i]*phi[i],shape2=(1-mu[i])*phi[i]))
    set.seed(103L)
    before <- .Random.seed
    simulations <- suppressMessages(simulate(fit, newdata=grid, nsim=nsim,seed=seed))
    conditional <- suppressMessages(simulate(fit,newdata=grid,nsim=nsim,seed=seed,condition_on_RE=TRUE))
    singleton <- suppressMessages(simulate(fit,newdata=grid[2L,,drop=FALSE],nsim=nsim,seed=seed))
    stopifnot(identical(before,.Random.seed), identical(simulations,conditional),
              identical(dim(singleton),c(nsim,1L)), identical(dim(simulations),c(6L,nsim)))
    set.seed(seed)
    expected <- replicate(nsim,vapply(seq_len(nrow(grid)),draw,numeric(1L)))
    stopifnot(max(abs(simulations-expected)) < 1e-12)
    set.seed(seed)
    stopifnot(max(abs(singleton[,1L]-replicate(nsim,draw(2L)))) < 1e-12)
    stem <- paste(family,layout,policy,sep="-")
    write.table(data.frame(fresh,eta,mu,phi,simulations),file.path(out,paste0(stem,".tsv")),
                sep="\t",row.names=FALSE,quote=FALSE)
    write.table(singleton,file.path(out,paste0(stem,".one")),sep="\t",row.names=FALSE,col.names=FALSE)
    cat(stem,"matched six fresh rows, including duplicated key and singleton replay\n")
}
