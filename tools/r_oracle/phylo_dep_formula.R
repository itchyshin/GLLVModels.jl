# Rscript --vanilla phylo_dep_formula.R responses.csv covariance.csv out
library(gllvmTMB)
args <- commandArgs(TRUE)
wide <- read.csv(args[1])
K <- as.matrix(read.csv(args[2],check.names=FALSE))
rownames(K) <- colnames(K)
out <- args[3]
dir.create(out, showWarnings=FALSE, recursive=TRUE)
prefer <- "responses" %in% getNamespaceExports("gllvmTMB") && !("--legacy" %in% args)
label <- if (prefer) "response" else "trait"
helper <- if (prefer) "responses" else "traits"
long <- data.frame(unit=rep(wide$unit,each=4L), cluster=rep(wide$cluster,each=4L),
                   x=rep(wide$x,each=4L), label=rep(letters[1:4],times=nrow(wide)),
                   value=as.vector(t(as.matrix(wide[,letters[1:4]]))))
names(long)[4L] <- label
ord <- rev(seq_len(nrow(K)))
C <- K[ord,ord]
Q <- solve(C)
Ks <- K
Ks[2L,] <- K[1L,]
Ks[,2L] <- Ks[,1L]
ctl <- gllvmTMBcontrol(se=FALSE,optArgs=list(control=list(rel.tol=1e-12,sing.tol=1e-12,
                     x.tol=1e-12,eval.max=4000L,iter.max=3000L)))
fit_one <- function(layout, options, data=NULL) {
  if (layout=="wide") {
    f <- as.formula(sprintf("%s(a,b,c,d) ~ 1 + shared(x) + phylo_dep(1|cluster,%s)",helper,options),
                    env=parent.frame())
    spec <- list(f, if (is.null(data)) wide else data, unit="unit",cluster="cluster",control=ctl,silent=TRUE)
  } else {
    f <- as.formula(sprintf("value ~ 0 + %s + x + phylo_dep(0+%s|cluster,%s)",label,label,options),
                    env=parent.frame())
    spec <- list(f, if (is.null(data)) long else data, unit="unit",cluster="cluster",control=ctl,silent=TRUE)
    spec[[label]] <- label
  }
  suppressWarnings(suppressMessages(do.call(gllvmTMB,spec)))
}
scenarios <- c(vcv="vcv=C,rho=.55", A="A=C,rho=.55", Ainv="Ainv=Q,rho=.55",
               default="vcv=C",
               ridge="vcv=Ks,rho=.55")
for (name in names(scenarios)) {
  for (layout in c("wide","long")) {
    f <- fit_one(layout, scenarios[[name]])
    stopifnot(f$opt$convergence == 0L)
    V <- suppressMessages(extract_Sigma(f, level="phy", link_residual="none"))$Sigma
    Qf <- f$tmb_data$Ainv_phy_rr
    file <- function(s) file.path(out,paste0(name,"-",layout,"-",s,".csv"))
    write.csv(data.frame(loglik=as.numeric(logLik(f)), nobs=nobs(f),
                         sigma=f$report$sigma_eps[[1L]]),file("fit"),row.names=FALSE)
    write.csv(data.frame(coef=gllvmTMB:::.gllvmTMB_b_fix_values(f)),file("coef"),row.names=FALSE)
    write.csv(V,file("response-covariance"),row.names=FALSE)
    write.csv(solve(as.matrix(Qf)),file("kernel"),row.names=FALSE)
  }
}
wrong <- K
wrong[1L,2L] <- wrong[2L,1L] <- 5
single <- wide[wide$cluster == wide$cluster[1L],]
refusal <- function(options, pattern, data=NULL) {
  outcome <- tryCatch(fit_one("wide",options,data),error=identity)
  stopifnot(inherits(outcome,"error"),grepl(pattern,conditionMessage(outcome),fixed=TRUE))
}
refusal("A=C,vcv=C","both")
refusal("Ainv=Q,vcv=C","both")
refusal("vcv=wrong","positive semidefinite")
refusal("vcv=C","At least two levels",single)
cat("10 fitted covariance inputs and four refusal cases passed.\n")
