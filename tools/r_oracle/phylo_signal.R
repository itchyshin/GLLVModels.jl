library(gllvmTMB)
args <- commandArgs(TRUE)
kernel <- args[[1L]]
structured <- args[[2L]]
out <- args[[3L]]
preferred <- "--responses" %in% args
emit <- function(fit, key) {
  stopifnot(fit$opt$convergence == 0L)
  bare <- suppressMessages(extract_phylo_signal(fit))
  liable <- suppressMessages(extract_phylo_signal(fit, link_residual="auto"))
  expected <- diag(suppressMessages(extract_Sigma(fit, level="phy", part="total"))$Sigma)
  stopifnot(all(bare$H2==1), all(bare$C2_non==0), all(bare$Psi==0),
            identical(unname(expected), bare$V_eta), all(liable$link_residual==0))
  for (nm in c("profile","wald","bootstrap")) {
    stopifnot(identical(suppressMessages(extract_phylo_signal(fit,method=nm)), bare))
  }
  failure <- tryCatch(extract_phylo_signal(fit,ci=TRUE,link_residual="auto"),error=identity)
  stopifnot(inherits(failure,"gllvmTMB_phylo_signal_ci_link_residual_unsupported"))
  write.table(bare,file.path(out,paste0(key,"-none.tsv")),sep="\t",row.names=FALSE,quote=FALSE)
  write.table(liable,file.path(out,paste0(key,"-auto.tsv")),sep="\t",row.names=FALSE,quote=FALSE)
  writeLines(format(as.numeric(logLik(fit)),digits=17),file.path(out,paste0(key,"-likelihood.txt")))
}

Y <- as.matrix(read.csv(file.path(structured,"phy-y.csv")))
K <- as.matrix(read.csv(file.path(structured,"phy-K.csv")))
rownames(K) <- colnames(K)
labels <- c("c","a","b")
d <- data.frame(unit=rep(colnames(K),each=3), response=factor(rep(labels,ncol(Y)),levels=labels),
                value=as.numeric(Y))
# The package pin uses the old selector. The candidate uses the preferred one.
if (preferred) {
  phy <- gllvmTMB(value~0+response+phylo_latent(unit,d=1,vcv=K),data=d,unit="unit",
                 response="response",control=gllvmTMBcontrol(se=FALSE))
} else {
  phy <- gllvmTMB(value~0+response+phylo_latent(unit,d=1,vcv=K),data=d,unit="unit",
                 trait="response",control=gllvmTMBcontrol(se=FALSE))
}
emit(phy,"bare")

wide <- read.csv(file.path(kernel,"wide.csv"))
K <- as.matrix(read.csv(file.path(kernel,"kernel.csv")))
rownames(K) <- colnames(K)
ctl <- gllvmTMBcontrol(se=FALSE,optArgs=list(control=list(rel.tol=1e-12,sing.tol=1e-12,x.tol=1e-12)))
if (preferred) {
  fit <- gllvmTMB(responses(a,b,c,d)~1+shared(x)+kernel_latent(cluster,K=K,d=2,name="cross"),
                  data=wide,unit="unit",control=ctl)
} else {
  fit <- gllvmTMB(traits(a,b,c,d)~1+shared(x)+kernel_latent(cluster,K=K,d=2,name="cross"),
                  data=wide,unit="unit",control=ctl)
}
emit(fit,"kernel")
