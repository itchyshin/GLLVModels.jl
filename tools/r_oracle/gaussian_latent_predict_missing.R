library(gllvmTMB)
arg <- commandArgs(TRUE)
preferred <- identical(arg[[2]], "preferred")
dir.create(arg[[1]], showWarnings = FALSE, recursive = TRUE)
set.seed(926L)
n <- 96L
Z <- matrix(rnorm(n*2L), n, 2L)
L <- matrix(c(0.9, .3, -.3, .6, 0, 1.1, .5, -.9), 4L, 2L)
y <- sweep(Z %*% t(L) + matrix(rnorm(n*4L, sd=.55), n, 4L), 2L, c(-1,1,2,.5), "+")
y[2,1] <- y[3,2] <- y[4,3] <- y[4,4] <- NA
y[23,] <- NA
wide <- data.frame(unit=seq_len(n), a=y[,1], b=y[,2], c=y[,3], d=y[,4])
long <- do.call(rbind, lapply(c("a","b","c","d"), function(nm) {
  data.frame(unit=wide$unit, response=nm, value=wide[[nm]])
}))
long <- long[c(seq(4*n,2,-2),seq(1,4*n,2)), ]
write.csv(wide, file.path(arg[[1]],"wide.csv"), row.names=FALSE)
write.csv(long, file.path(arg[[1]],"long.csv"), row.names=FALSE)
for (rank in 1:2) for (layout in c("wide","long")) {
  ctl <- gllvmTMBcontrol(n_init=1L, optimizer="optim",
                         optArgs=list(method="BFGS", control=list(reltol=1e-13,maxit=1000)))
  policy <- miss_control(response="include")
  if (layout=="wide") {
    fm <- if (preferred) responses(a,b,c,d) ~ 1 + latent(1|unit,d=rank,unique=FALSE)
          else traits(a,b,c,d) ~ 1 + latent(1|unit,d=rank,unique=FALSE)
    f <- gllvmTMB(fm, wide, unit="unit", control=ctl, missing=policy)
  } else {
    fm <- value ~ 0+response+latent(0+response|unit,d=rank,unique=FALSE)
    if (preferred) {
      f <- gllvmTMB(fm,long,unit="unit",response="response",control=ctl,missing=policy)
    } else {
      f <- gllvmTMB(fm,long,unit="unit",trait="response",control=ctl,missing=policy)
    }
  }
  stopifnot(nobs(f)==376L, identical(f$convergence_status,"converged"))
  key <- paste0(layout,"-",rank)
  for (route in c("quad","joint","joint_load")) {
    z <- predict_missing(f, se=TRUE, se_route=route)
    response <- predict_missing(f, type="response", se=TRUE, se_route=route)
    stopifnot(identical(z,response), nrow(z)==8L,
              sum(z$unit==23L)==4L, all(is.finite(z$se_confidence)),
              all(z$se_prediction > z$se_confidence))
    write.csv(z,file.path(arg[[1]],paste0(key,"-",route,".csv")),row.names=FALSE)
  }
  write.csv(data.frame(loglik=as.numeric(logLik(f)), nobs=nobs(f)),
            file.path(arg[[1]],paste0(key,"-metrics.csv")),row.names=FALSE)
}
