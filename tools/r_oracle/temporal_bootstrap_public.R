# Prepare the checked panels with temporal_bootstrap_public.jl --prepare first.
library(gllvmTMB)
args <- commandArgs(TRUE)
input <- args[1L]
out <- args[2L]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
candidate <- "--responses" %in% args
label <- if (candidate) "response" else "trait"
ar <- read.delim(file.path(input,"sim_indep.tsv"))
ou <- read.delim(file.path(input,"sim_ou.tsv"))
names(ar)[names(ar)=="trait"] <- label
names(ou)[names(ou)=="trait"] <- label
if (candidate) {
    fit_ar <- gllvmTMB(value ~ 0 + response +
      temporal_indep(0 + response | series,time=occasion,structure="ar1"),
      data=ar,unit="series",response="response",control=gllvmTMBcontrol(se=FALSE))
    fit_ou <- gllvmTMB(value ~ 0 + response +
      temporal_indep(0 + response | series,time=elapsed,structure="ou"),
      data=ou,unit="series",response="response",control=gllvmTMBcontrol(se=FALSE))
} else {
    fit_ar <- gllvmTMB(value ~ 0 + trait +
      temporal_indep(0 + trait | series,time=occasion,structure="ar1"),
      data=ar,unit="series",control=gllvmTMBcontrol(se=FALSE))
    fit_ou <- gllvmTMB(value ~ 0 + trait +
      temporal_indep(0 + trait | series,time=elapsed,structure="ou"),
      data=ou,unit="series",control=gllvmTMBcontrol(se=FALSE))
}
options(digits=17)
set.seed(260931L)
writeLines(as.character(sample.int(.Machine$integer.max,70000L)),file.path(out,"seeds.txt"))
for (name in c("ar","ou")) {
    fit <- get(paste0("fit_",name))
    set.seed(341L)
    before <- .Random.seed
    report <- bootstrap_temporal(fit,n_boot=3L,seed=260931L)
    stopifnot(identical(.Random.seed,before),all(report$convergence==0L),
              all(report$error==""))
    draws <- sapply(report$seed,function(seed) simulate(fit,nsim=1L,seed=seed)[,1L])
    write.table(report,file.path(out,paste0(name,"-boot.tsv")),sep="\t",row.names=FALSE)
    write.table(draws,file.path(out,paste0(name,"-draws.tsv")),sep="\t",row.names=FALSE,col.names=FALSE)
    writeLines(format(as.numeric(logLik(fit)),digits=17),file.path(out,paste0(name,"-ll.txt")))
}
