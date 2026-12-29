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
  before_seed <- .Random.seed
  sim <- predict_missing(f, se=TRUE, se_route="sim", n_sim=128L, sim_seed=7159L)
  again <- predict_missing(f, se=TRUE, se_route="sim", n_sim=128L, sim_seed=7159L)
  stopifnot(identical(sim,again), identical(before_seed,.Random.seed),
            all(sim$q_lo_conf < sim$q_lo_conf90), all(sim$q_hi_pred90 < sim$q_hi_pred))
  write.csv(sim,file.path(arg[[1]],paste0(key,"-sim.csv")),row.names=FALSE)

}

partial <- wide[nrow(wide):1L, ]
for (nm in c("a","b","c","d")) {
  if (nm %in% c("c","d")) partial[[nm]][is.na(partial[[nm]])] <- mean(partial[[nm]],na.rm=TRUE)
  partial[[nm]][partial$unit==23] <- mean(partial[[nm]],na.rm=TRUE)
}
write.csv(partial,file.path(arg[[1]],"partial.csv"),row.names=FALSE)
fm <- if (preferred) {
  responses(a,b,c,d) ~ 1 + latent(1|unit,d=2,unique=FALSE)
} else {
  traits(a,b,c,d) ~ 1 + latent(1|unit,d=2,unique=FALSE)
}
ctl <- gllvmTMBcontrol(n_init=1L,optimizer="optim",
                       optArgs=list(method="BFGS",control=list(reltol=1e-13,maxit=1000)))
for (policy in c("include","drop")) {
  f <- gllvmTMB(fm,partial,unit="unit",control=ctl,missing=miss_control(response=policy))
  z <- predict_missing(f,se=TRUE,se_route="sim",n_sim=32L,sim_seed=190L)
  stopifnot(nrow(z)==if (policy=="include") 2L else 0L)
  write.csv(z,file.path(arg[[1]],paste0("partial-",policy,".csv")),row.names=FALSE)
  if (policy=="include") {
    seed <- getFromNamespace(".gllvmTMB_predict_missing_sim_default_seed","gllvmTMB")(f)
    a <- predict_missing(f,se=TRUE,se_route="sim",n_sim=32L)
    b <- predict_missing(f,se=TRUE,se_route="sim",n_sim=32L,sim_seed=seed)
    stopifnot(identical(a,b))
  }
}
