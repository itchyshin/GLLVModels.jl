library(gllvmTMB)
options(cli.num_colors=1L)
args <- commandArgs(TRUE)
input <- args[1L]
out <- args[2L]
dir.create(out,recursive=TRUE,showWarnings=FALSE)
selector <- if ("--responses" %in% args) "response" else "trait"
rank_arg <- grep("^--rank=",args,value=TRUE)
rank <- if (length(rank_arg)) as.integer(sub("^--rank=","",rank_arg)) else 1L
stopifnot(length(rank)==1L,rank %in% c(1L,2L))
if (file.exists(file.path(input,"tree.newick"))) {
  tree <- ape::read.tree(file.path(input,"tree.newick"))
} else {
  # Recreate the public synthetic tree generated in gen_phylo_signal_mi.R.
  set.seed(20261216)
  tree <- ape::rcoal(nrow(read.csv(file.path(input,"A.csv"))))
  tree$tip.label <- paste0("sp",seq_along(tree$tip.label))
}
tips <- tree$tip.label
reference_A <- read.csv(file.path(input,"A.csv"))
stopifnot(identical(names(reference_A),tips),
          max(abs(ape::vcv(tree,corr=TRUE)-as.matrix(reference_A))) < 5e-14)
ape::write.tree(tree,file=file.path(out,"tree.newick"),digits=17)
writeLines(tips,file.path(out,"tips.txt"))
reordered <- ape::rotate(tree, node=length(tips)+1L)
stopifnot(max(abs(ape::vcv(reordered,corr=TRUE)[tips,tips]-as.matrix(reference_A))) < 5e-14)
ape::write.tree(reordered,file=file.path(out,"tree-permuted.newick"),digits=17)
Y <- as.matrix(read.csv(file.path(input,"Y.csv")))
x <- read.csv(file.path(input,"x.csv"))$x
dat <- data.frame(unit=factor(rep(seq_len(ncol(Y)),each=nrow(Y))),
                  response=factor(rep(tips,ncol(Y)),levels=tips),
                  value=as.numeric(Y),x=rep(x,ncol(Y)))
for (se in c(FALSE,TRUE)) {
  formula <- as.formula(substitute(value ~ 1 + mi(x) +
      latent(0 + response | unit, d=rank, unique=FALSE),list(rank=rank)))
  control <- gllvmTMBcontrol(se=se,optimizer="optim",optimizer_passes=4L,
      optArgs=list(method="BFGS",control=list(reltol=1e-15,maxit=2000)))
  fit_args <- c(list(formula=formula,data=dat,cluster="response",unit="unit",family=gaussian(),
                    impute=list(x=x ~ phylo(1 | response,tree=tree)),
                    missing=miss_control(predictor="model"),control=control),
                setNames(list("response"),selector))
  fit <- suppressMessages(suppressWarnings(do.call(gllvmTMB,fit_args)))
  stopifnot(fit$opt$convergence == 0)
  prefix <- file.path(out,if(se) "se" else "no-se")
  write.table(imputed(fit,rows="all"),paste0(prefix,"-imputed.tsv"),row.names=FALSE,quote=FALSE,sep="\t")
  write.table(as.data.frame(phylo_signal_mi(fit)),paste0(prefix,"-signal.tsv"),row.names=FALSE,quote=FALSE,sep="\t")
  writeLines(sprintf("%.17g",as.numeric(logLik(fit))),paste0(prefix,"-loglik.txt"))
}
