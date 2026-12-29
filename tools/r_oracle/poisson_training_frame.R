library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
args <- commandArgs(TRUE)
dir <- args[[1L]]
candidate <- "--candidate-names" %in% args[-1L]
set.seed(1938L)
n <- 120L
means <- exp(outer(rnorm(n), c(.64, -.61, .55)) + rep(c(-.15, .6, 1.15), each=n))
y <- matrix(rpois(length(means), as.vector(means)), n, 3L)
y[2,1] <- y[3,2] <- NA
y[23,] <- NA
y[22,1] <- 0L
wide <- data.frame(unit=seq_len(n), a=y[,1], b=y[,2], c=y[,3])
long <- do.call(rbind, lapply(c("a", "b", "c"), function(nm) {
    data.frame(unit=wide$unit, response=nm, count=wide[[nm]])
}))
long <- long[c(seq(3*n, 2, -2), seq(1, 3*n, 2)), ]
wide <- wide[c(seq(n, 2, -2), seq(1, n, 2)), ]
write.csv(wide,file.path(dir,"wide.csv"),row.names=FALSE)
write.csv(long,file.path(dir,"long.csv"),row.names=FALSE)
ctrl <- gllvmTMBcontrol(n_init=1L, laplace_auto_refit=FALSE,
  optimizer="optim", optArgs=list(method="BFGS",control=list(reltol=1e-13,maxit=1000)))
for (layout in c("wide","long")) for (policy in c("include","drop")) {
    f <- if (layout == "wide") {
        fm <- if (candidate) {
            responses(c,b,a) ~ 1 + latent(1 | unit, d=1, unique=FALSE)
        } else {
            traits(c,b,a) ~ 1 + latent(1 | unit, d=1, unique=FALSE)
        }
        gllvmTMB(fm, wide, unit="unit", family=poisson(), missing=miss_control(response=policy), control=ctrl)
    } else {
        fm <- count ~ 0 + response + latent(0 + response | unit, d=1, unique=FALSE)
        if (candidate) {
            gllvmTMB(fm, long, unit="unit", response="response", family=poisson(),
                      missing=miss_control(response=policy), control=ctrl)
        } else {
            gllvmTMB(fm, long, unit="unit", trait="response", family=poisson(),
                      missing=miss_control(response=policy), control=ctrl)
        }
    }
    mf <- model.frame(f)
    mm <- model.matrix(f)
    t <- terms(f)
    stopifnot(nrow(mf) == nrow(mm), nrow(mm) == nobs(f), nobs(f) == 355L,
              ncol(mm) == 3L, identical(f$convergence_status, "converged"),
              identical(attr(t, "intercept"), 0L))
    pre <- file.path(dir,paste(layout,policy,sep="-"))
    write.csv(mf,paste0(pre,"-frame.csv"), row.names=FALSE)
    write.csv(mm,paste0(pre,"-matrix.csv"), row.names=FALSE)
    writeLines(c(all.vars(t), attr(t,"intercept"), colnames(mm)), paste0(pre,"-terms.txt"))
    write.csv(data.frame(loglik=as.numeric(logLik(f)),nobs=nobs(f),
                         status=f$convergence_status),paste0(pre,"-fit.csv"),row.names=FALSE)
}
