library(gllvmTMB)
args <- commandArgs(TRUE)
data <- read.csv(args[[1L]])
gaussian <- read.csv(args[[2L]])
out <- args[[3L]]
preferred <- "--responses" %in% args
control <- gllvmTMBcontrol(se=FALSE)
if (preferred) {
  fit <- gllvmTMB(responses(d,b,a,c)~1+latent(1|unit,d=2,unique=FALSE),data,unit="unit",control=control)
  rank_one <- gllvmTMB(responses(c,a,b)~1+latent(1|id,d=1,unique=TRUE),gaussian,unit="id",control=control)
} else {
  fit <- gllvmTMB(traits(d,b,a,c)~1+latent(1|unit,d=2,unique=FALSE),data,unit="unit",control=control)
  rank_one <- gllvmTMB(traits(c,a,b)~1+latent(1|id,d=1,unique=TRUE),gaussian,unit="id",control=control)
}
scenarios <- list(
    none=list(method="none"),
    varimax=list(method="varimax"),
    promax=list(method="promax"),
    partial=list(method="varimax",anchor_traits="c"),
    missing=list(method="promax",anchor_traits=c(NA_character_,"d")),
    unordered=list(method="varimax",order_axes=FALSE,sign_anchor="none")
)
emit <- function(fit, name, cases) {
  stopifnot(fit$opt$convergence==0L)
  raw <- rotate_loadings(fit,method="none")
  writeLines(format(as.numeric(logLik(fit)),digits=17),file.path(out,paste0(name,"-ll.txt")))
  for (key in names(cases)) {
    call <- c(list(fit=fit),cases[[key]])
    rot <- do.call(rotate_loadings,call)
    stopifnot(max(abs(rot$Lambda%*%t(rot$scores)-raw$Lambda%*%t(raw$scores)))<1e-10)
    s <- data.frame(unit=rownames(rot$scores), rot$scores)
    write.table(s,file.path(out,paste(name,key,"scores.tsv",sep="-")),sep="\t",row.names=FALSE,quote=FALSE)
    for (scale in c("raw","standardized")) {
      call$loading_scale <- scale
      tab <- do.call(extract_rotated_loadings_table,call)
      write.table(tab,file.path(out,paste(name,key,paste0(scale,".tsv"),sep="-")),
                  sep="\t",row.names=FALSE,quote=FALSE)
    }
  }
}
emit(fit,"rank2",scenarios)
emit(rank_one,"rank1",list(none=list(method="none"),
                         named=list(method="varimax",anchor_traits="a")))
