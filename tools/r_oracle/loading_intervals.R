library(gllvmTMB)
args <- commandArgs(TRUE)
wide <- read.csv(args[[1L]])
out <- args[[2L]]
preferred <- "--responses" %in% args
labels <- c("d","b","a","c")
wide[labels] <- lapply(wide[labels],function(y) y-mean(y))
M <- matrix(NA_real_,4,2,dimnames=list(labels,c("f1","f2")))
M[1,2] <- 0
if (preferred) {
  fit <- gllvmTMB(responses(d,b,a,c)~0+latent(1|unit,d=2,unique=FALSE),wide,unit="unit",
                  lambda_constraint=list(unit=M))
} else {
  fit <- gllvmTMB(traits(d,b,a,c)~0+latent(1|unit,d=2,unique=FALSE),wide,unit="unit",
                  lambda_constraint=list(unit=M))
}
stopifnot(fit$opt$convergence==0L,isTRUE(fit$sd_report$pdHess))
emit <- function(tab,key) write.table(tab,file.path(out,paste0(key,".tsv")),sep="\t",
                                      row.names=FALSE,quote=FALSE)
write.csv(wide,file.path(out,"centered.csv"),row.names=FALSE)
writeLines(format(as.numeric(logLik(fit)),digits=17),file.path(out,"loglik.txt"))
for (scale in c("raw","standardized")) {
  for (method in if (scale=="raw") "wald" else c("wald","wald_asym")) {
    key <- paste(scale,method,sep="-")
    emit(loading_ci(fit,method=method,loading_scale=scale),key)
    emit(flag_unreliable_loadings(fit,null_region=c(-.2,.2),method=method,loading_scale=scale),
         paste0(key,"-flags"))
  }
}
emit(loading_ci(fit,method="wald_asym",conf_level=.90),"asym-default-90")
exploratory <- if (preferred) {
  gllvmTMB(responses(d,b,a,c)~0+latent(1|unit,d=2,unique=FALSE),wide,unit="unit")
} else {
  gllvmTMB(traits(d,b,a,c)~0+latent(1|unit,d=2,unique=FALSE),wide,unit="unit")
}
stopifnot(inherits(try(loading_ci(exploratory),silent=TRUE),"try-error"))
table <- data.frame(estimate=c(0,0,0,0), lower=c(NA,NA,-.2,-.2), upper=c(-.3,.4,.2,.2),
                   pinned=c(FALSE,FALSE,FALSE,TRUE), loading_scale="raw")
emit(flag_unreliable_loadings(table,null_region=c(-.2,.2)),"missing-flags")
zero_M <- M
zero_M[1,] <- 0
zero <- if (preferred) {
  gllvmTMB(responses(d,b,a,c)~0+latent(1|unit,d=2,unique=FALSE),wide,unit="unit",
           lambda_constraint=list(unit=zero_M))
} else {
  gllvmTMB(traits(d,b,a,c)~0+latent(1|unit,d=2,unique=FALSE),wide,unit="unit",
           lambda_constraint=list(unit=zero_M))
}
refusal <- tryCatch(loading_ci(zero,loading_scale="standardized"),error=identity)
stopifnot(inherits(refusal,"error"))
reason <- conditionMessage(refusal)
cat("Zero-unit-variance refusal:",reason,"\n")
stopifnot(grepl("Cannot standardize loadings",reason,fixed=TRUE))
