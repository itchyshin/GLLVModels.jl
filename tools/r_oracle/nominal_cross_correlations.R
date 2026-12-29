# Rscript --vanilla nominal_cross_correlations.R OUTPUT_DIR
library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[1L]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
set.seed(3)
units <- 90L
replicates <- 4L
loading <- matrix(c(1.3,0.4,1,0.6,-0.6,0.9),nrow=3L,byrow=TRUE)
effects <- matrix(rnorm(units*2L),units,2L) %*% t(loading)
unit <- rep(seq_len(units),each=replicates)
eta <- cbind(0,effects[unit,2:3])
eta <- exp(eta - apply(eta,1,max))
prob <- eta/rowSums(eta)
nominal <- vapply(seq_len(nrow(prob)),function(i) sample.int(3L,1L,prob=prob[i,]),integer(1L))
continuous <- effects[unit,1] + rnorm(length(unit),sd=.25)
data <- data.frame(unit=factor(rep(unit,each=2L)), trait=factor(rep(c("cat","g"),length(unit))),
                   family=factor(rep(c("m","g"),length(unit))),value=as.vector(rbind(nominal,continuous)))
family <- list(g=gaussian(),m=multinomial())
attr(family,"family_var") <- "family"
fit <- gllvmTMB(value ~ 0+trait+latent(0+trait|unit,d=2,unique=FALSE),
                data=data,trait="trait",unit="unit",family=family,silent=TRUE,
                control=gllvmTMBcontrol(se=FALSE,n_init=1))
stopifnot(fit$opt$convergence == 0L)
for (scale in c("none","auto")) {
  S <- suppressMessages(extract_Sigma(fit,level="unit",part="total",link_residual=scale))$Sigma
  summary <- extract_cross_correlations(fit,level="unit",link_residual=scale,contrasts=TRUE)
  stopifnot(nrow(summary)==1L, length(summary$contrast_r[[1]])==2L,
            identical(summary$nominal,"cat"),identical(summary$partner,"g"))
  print(summary)
  write.table(S,file.path(out,paste0(scale,"-covariance.tsv")),sep="\t",
              row.names=FALSE,col.names=FALSE)
  writeLines(rownames(S),file.path(out,paste0(scale,"-labels.txt")))
  write.table(c(summary$multiple_r,unname(summary$contrast_r[[1]])),
              file.path(out,paste0(scale,"-point.tsv")),sep="\t",row.names=FALSE,col.names=FALSE)
}
