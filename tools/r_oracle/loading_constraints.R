library(gllvmTMB)
args <- commandArgs(TRUE)
data <- read.csv(args[[1L]])
out <- args[[2L]]
if ("--responses" %in% args) {
  fit <- gllvmTMB(responses(d,b,a,c) ~ 1+latent(1|unit,d=2,unique=FALSE),data,unit="unit")
} else {
  fit <- gllvmTMB(traits(d,b,a,c) ~ 1+latent(1|unit,d=2,unique=FALSE),data,unit="unit")
}
stopifnot(fit$opt$convergence==0L,isTRUE(fit$sd_report$pdHess))
emit <- function(result,key) {
  m <- result$constraint
  write.table(data.frame(response=rownames(m),m),file.path(out,paste0(key,".tsv")),
              sep="\t",row.names=FALSE,quote=FALSE)
  meta <- data.frame(convention=result$convention,d=result$d,n_pins=result$n_pins,note=result$note)
  write.table(meta,file.path(out,paste0(key,"-meta.tsv")),sep="\t",row.names=FALSE,quote=FALSE)
}
methods <- c("none","pin_top_one","lower_triangular","varimax_threshold","wald_retention")
for (method in methods) {
  emit(suggest_lambda_constraint(fit,convention=method),method)
}
emit(suggest_lambda_constraint(fit),"default")
emit(suggest_lambda_constraint(fit,convention="wald_retention",threshold=.42,retention_prob=.85),"custom")
for (case in c("default","all")) {
  compared <- if (case=="default") suggest_lambda_constraints(fit) else
    suggest_lambda_constraints(fit,methods=c(methods,"none"))
  stopifnot(identical(compared$recommended,compared$suggestions[[compared$recommended_method]]))
  write.table(compared$summary,file.path(out,paste0("summary-",case,".tsv")),
              sep="\t",row.names=FALSE,quote=FALSE)
  writeLines(compared$recommended_method,file.path(out,paste0("recommended-",case,".txt")))
}
writeLines(format(as.numeric(logLik(fit)),digits=17),file.path(out,"loglik.txt"))
