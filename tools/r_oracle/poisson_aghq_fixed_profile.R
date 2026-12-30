# Arguments: counts.csv, output directory, R library, pin or candidate.
args <- commandArgs(TRUE)
suppressPackageStartupMessages(library(gllvmTMB,lib.loc=args[3]))
base <- read.csv(args[1])
legacy <- args[4] == "pin"
formula <- if (legacy) traits(t1,t2,t3) ~ 1 + latent(1|unit,d=1,unique=FALSE) else
                       responses(t1,t2,t3) ~ 1 + latent(1|unit,d=1,unique=FALSE)
eigen_hermite <- function(n) {
    system <- matrix(0,n,n)
    system[cbind(1:(n-1L),2:n)] <- sqrt(seq_len(n-1L))
    system <- system + t(system)
    basis <- eigen(system,symmetric=TRUE)
    list(nodes=basis$values, logweights=log(basis$vectors[1,]^2))
}
basis <- eigen_hermite(240L)
finer <- eigen_hermite(320L)
for (scenario in c("complete","masked")) {
    wide <- base
    if (scenario == "masked") {
        wide$t2[3] <- wide$t1[6] <- NA
        wide[nrow(wide),1:3] <- NA
    }
    fit <- gllvmTMB(formula,wide,unit="unit",family=poisson(),
                    control=gllvmTMBcontrol(aghq=15L,aghq_ridge=Inf,se=FALSE),
                    missing=miss_control(response="include"))
    cat(scenario, "AGHQ",fit$aghq$used,fit$aghq$converged,"measured",nobs(fit),"\n")
    before <- fit$opt$par
    explicit <- tryCatch(confint(fit,parm="b_fix[1]",method="profile",level=0.9),error=conditionMessage)
    implicit <- tryCatch(confint(fit,parm="b_fix[1]",level=0.9),error=conditionMessage)
    print(explicit)
    print(implicit)
    stopifnot(identical(explicit,implicit),identical(before,fit$opt$par))
    coords <- c(unname(fit$opt$par[names(fit$opt$par)=="b_fix"]), fit$report$Lambda_B[,1])
    if (coords[4] < 0) coords[4:6] <- -coords[4:6]
    y <- t(as.matrix(wide[,1:3]))
    rate <- function(par, grid=basis) {
        eta <- par[1:3] + outer(par[4:6],grid$nodes)
        mu <- exp(eta)
        value <- 0
        for (row in seq_len(ncol(y))) {
            obs <- !is.na(y[,row])
            if (!any(obs)) next
            logp <- grid$logweights + colSums(y[obs,row]*eta[obs,,drop=FALSE] -
                 mu[obs,,drop=FALSE] - lgamma(y[obs,row]+1))
            m <- max(logp)
            value <- value - m - log(sum(exp(logp-m)))
        }
        value
    }
    best <- optim(coords,rate,method="BFGS",control=list(reltol=1e-13))
    stopifnot(best$convergence == 0)
    loss <- function(target, grid=basis) {
        inner <- optim(best$par[-1],function(rest)rate(c(target,rest),grid),method="BFGS",
                       control=list(reltol=1e-13))
        stopifnot(inner$convergence == 0)
        2*(inner$value-rate(best$par,grid))
    }
    stopifnot(is.matrix(explicit),all(is.finite(explicit)),
              abs(rate(coords) - rate(coords,finer)) < 1e-8)
    integration_gap <- abs(rate(coords) + as.numeric(logLik(fit)))
    ref <- list(lower=explicit[1,1],upper=explicit[1,2])
    cutoff <- qchisq(0.9,1)
    exact <- c(uniroot(function(x)loss(x)-cutoff,c(best$par[1]-0.7,best$par[1]),tol=1e-9)$root,
               uniroot(function(x)loss(x)-cutoff,c(best$par[1],best$par[1]+0.7),tol=1e-9)$root)
    stopifnot(max(abs(vapply(exact, loss, numeric(1), grid=finer) - cutoff)) < 1e-7)
    out <- data.frame(estimate=best$par[1],lower=exact[1],upper=exact[2],
                      r_lower=ref$lower,r_upper=ref$upper,
                      lower_R_deviance=loss(ref$lower),upper_R_deviance=loss(ref$upper),
                      cutoff=cutoff,aghq_nll_gap=integration_gap)
    write.table(out,file.path(args[2],paste0(scenario,"-dense.tsv")),
                sep="\t",row.names=FALSE,quote=FALSE)
    cat(scenario,"direct integration difference at fitted coordinates",integration_gap,"\n")
    print(out)
}
