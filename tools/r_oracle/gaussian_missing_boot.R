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
reversed <- wide[nrow(wide):1L, ]
write.csv(reversed,file.path(arg[[1]],"reversed.csv"),row.names=FALSE)
for (layout in c("wide","long","reversed")) {
  for (rank in if (layout=="reversed") 1L else 1:2) {
    policy <- miss_control(response="include")
    if (layout == "long") {
      fm <- value ~ 0+response+latent(0+response|unit,d=rank,unique=FALSE)
      if (preferred) {
        f <- gllvmTMB(fm,long,unit="unit",response="response",missing=policy)
      } else {
        f <- gllvmTMB(fm,long,unit="unit",trait="response",missing=policy)
      }
    } else {
      fm <- if (preferred) responses(a,b,c,d) ~ 1 + latent(1|unit,d=rank,unique=FALSE)
            else traits(a,b,c,d) ~ 1 + latent(1|unit,d=rank,unique=FALSE)
      table <- if (layout=="wide") wide else reversed
      f <- gllvmTMB(fm,table,unit="unit",missing=policy)
    }
    for (world in c("ml","reml")) {
      set.seed(177L)
      rng_before <- .Random.seed
      report <- predict_missing(f,se=TRUE,se_route="boot",n_boot=6L,boot_seed=818L,boot_dgp=world)
      stopifnot(identical(.Random.seed,rng_before),nrow(report)==8L,
                all(report$n_boot_ok==6L),all(is.finite(report$se_confidence)))
      write.csv(report,file.path(arg[[1]],paste0(layout,"-",rank,"-",world,".csv")),row.names=FALSE)
    }
  }
}
fm <- if (preferred) responses(a,b,c,d)~1 else traits(a,b,c,d)~1
f <- gllvmTMB(fm,wide,unit="unit",missing=miss_control(response="include"))
err <- tryCatch(predict_missing(f,se=TRUE,se_route="boot"),error=identity)
stopifnot(inherits(err,"gllvmTMB_predict_missing_se_boot_unsupported_structure"))
f <- gllvmTMB(fm,wide,unit="unit",missing=miss_control(response="drop"))
empty <- predict_missing(f,se=TRUE,se_route="boot",n_boot=1L)
stopifnot(nrow(empty)==0L,"n_boot_ok" %in% names(empty))
write.csv(empty,file.path(arg[[1]],"empty.csv"),row.names=FALSE)
