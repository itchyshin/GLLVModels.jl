library(gllvmTMB)
arg <- commandArgs(TRUE)
dir.create(arg[[1]],showWarnings=FALSE,recursive=TRUE)
set.seed(1938L)
n <- 120L
means <- exp(outer(rnorm(n),c(.64,-.61,.55)) + rep(c(-.15,.6,1.15), each=n))
y <- matrix(rnbinom(length(means), size=rep(c(1.2, 2.8, 4.3), each=n), mu=as.vector(means)),n,3L)
y[2,1] <- y[3,2] <- NA
y[23,] <- NA
y[22,1] <- 0L
wide <- data.frame(unit=seq_len(n),a=y[,1],b=y[,2],c=y[,3])
long <- do.call(rbind,lapply(c("a","b","c"),function(nm) {
  data.frame(unit=wide$unit,response=nm,value=wide[[nm]])
}))
long <- long[c(seq(3*n,2,-2),seq(1,3*n,2)),]
write.csv(wide,file.path(arg[[1]],"wide.csv"),row.names=FALSE)
write.csv(long,file.path(arg[[1]],"long.csv"),row.names=FALSE)
for (rank in 0:1) for (layout in c("wide","long")) {
  control <- gllvmTMBcontrol(n_init=1L,laplace_auto_refit=FALSE,
                             optimizer="optim",optArgs=list(method="BFGS",control=list(reltol=1e-13,maxit=1000)))
  for (policy in c("include","drop")) {
    missing <- miss_control(response=policy)
    if (layout=="wide") {
      fm <- if (rank==0) traits(a,b,c)~1 else traits(a,b,c)~1+latent(1|unit,d=rank,unique=FALSE)
      f <- gllvmTMB(fm,wide,unit="unit",family=nbinom2(),missing=missing,control=control)
    } else {
      fm <- if (rank==0) value~0+response else value~0+response+latent(0+response|unit,d=rank,unique=FALSE)
      f <- gllvmTMB(fm,long,unit="unit",trait="response",family=nbinom2(),missing=missing,control=control)
    }
    eta <- predict_missing(f)
    mu <- predict_missing(f,type="response")
    stopifnot(nobs(f)==355L, nrow(eta)==if(policy=="include") 5L else 0L,
              isTRUE(all.equal(exp(eta$est),mu$est,tolerance=1e-12)))
    if (policy=="include") {
      stopifnot(!22L %in% eta$unit, all(c(2L,3L,23L) %in% eta$unit))
    }
    for (route in c("quad", "boot")) {
      se <- tryCatch(predict_missing(f, se=TRUE, se_route=route), error=identity)
      stopifnot(inherits(se,"gllvmTMB_predict_missing_se_family_unsupported"))
    }
    eta$mu <- mu$est
    key <- paste(layout,rank,policy,sep="-")
    write.csv(eta,file.path(arg[[1]],paste0(key,".csv")),row.names=FALSE)
    if (policy == "include") {
      all_mu <- predict(f, type="response")
      all_eta <- predict(f, type="link")
      response_name <- if (layout == "wide") "trait" else "response"
      stopifnot(nrow(all_mu) == length(y), nrow(all_eta) == length(y))
      write.csv(data.frame(unit=all_mu$unit, response=all_mu[[response_name]],
                           eta=all_eta$est, mu=all_mu$est),
                file.path(arg[[1]],paste0(key,"-grid.csv")),row.names=FALSE)
    }
    ll <- logLik(f)
    sizes <- as.numeric(f$report$phi_nbinom2)
    stopifnot(length(sizes) == ncol(y), all(is.finite(sizes)), all(sizes > 0))
    write.csv(data.frame(loglik=as.numeric(ll),nobs=nobs(f),
                         convergence=f$convergence_status,df=attr(ll,"df")),
              file.path(arg[[1]],paste0(key,"-fit.csv")),row.names=FALSE)
    write.csv(data.frame(response=c("a","b","c"),size=sizes),
              file.path(arg[[1]],paste0(key,"-sizes.csv")),row.names=FALSE)
    cat(key, f$convergence_status,"\n")
  }
}
