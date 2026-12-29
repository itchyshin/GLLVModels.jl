library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
verb <- if ("--responses" %in% args) "responses" else "traits"
refuses <- function(expr) stopifnot(inherits(tryCatch(force(expr), error=identity), "error"))
for (tier in c("ac","ac2")) refuses(gllvmTMBcontrol(integration="va",va_eval_method=tier))
ctrl <- gllvmTMBcontrol(integration="va", se=FALSE, warn_runaway=FALSE)
policy <- miss_control(response="include")
for (rank in 1:2) {
  set.seed(44617L + rank)
  n <- 145L
  p <- if (rank == 1L) 5L else 7L
  L <- matrix(c(.55,-.50,.64,.48,-.47,-.18,.03,
                .07,.08,.13,-.23,.11,.59,-.63),7L)
  eta <- L[1:p,1:rank,drop=FALSE] %*% matrix(rnorm(n*rank),rank) +
    seq(-0.48,0.24,length.out=p)
  N <- matrix(rep(3:7,length.out=n*p),p)
  pairs <- paste(sprintf("r%d=cbind(s%d,f%d)",1:p,1:p,1:p),collapse=",")
  form <- as.formula(sprintf("%s(%s)~1+latent(1|unit,d=%d,unique=FALSE)",verb,pairs,rank))
  for (link in c("probit","cloglog", if (rank == 1L) "logit")) {
    tier <- if (link == "logit") "jj" else "gh"
    ctrl <- gllvmTMBcontrol(integration="va",se=FALSE,warn_runaway=FALSE,va_eval_method=tier)
    pr <- make.link(link)$linkinv(eta)
    Y <- matrix(rbinom(n*p,N,pr),p)
    F <- N-Y
    Y[1L,12L] <- F[1L,12L] <- NA_integer_
    Y[2L,87L] <- F[2L,87L] <- NA_integer_
    if (rank == 2L) {
      Y[,139L] <- F[,139L] <- NA_integer_
      Y[,45L] <- F[,45L] <- 0L
      Y[2L,55L] <- F[2L,55L] <- 0L
    }
    data <- data.frame(unit=sprintf("u%03d",seq_len(n)),
                       setNames(as.data.frame(t(Y)),paste0("s",1:p)),
                       setNames(as.data.frame(t(F)),paste0("f",1:p)))
    fit <- gllvmTMB(form,data,unit="unit",family=binomial(link=link),
                    control=ctrl,missing=policy,silent=TRUE)
    stopifnot(inherits(fit,"gllvmTMB_va"),fit$status=="healthy",fit$eval_method==tier)
    point <- summary(fit)
    ord <- extract_ordination(fit)
    score_table <- data.frame(unit=ord$row_id,ord$scores)
    stopifnot(identical(ord$scores,getLV(fit)))
    if (tier=="gh") {
      post <- getLV(fit,se=TRUE)
      stopifnot(identical(ord$scores,post$scores),!attr(post$se,"calibrated"))
      score_table <- data.frame(score_table,sd=post$se)
    } else {
      refuses(getLV(fit,se=TRUE))
    }
    stopifnot(point$header$eval_method==tier,point$header$link==link,
              point$header$objective_type==paste0("ELBO_",toupper(tier)),nobs(fit)==p*n)
    if (rank==2L) {
      stopifnot(max(abs(post$scores[45,]))<2e-5,max(abs(post$se[45,]-1))<2e-5)
    }
    for (method in list(logLik,predict,sigma,weights)) refuses(method(fit))
    ex <- list(data=data,parameters=point$estimates,
               objective=data.frame(positions=nobs(fit),elbo=point$header$elbo),
               loadings=data.frame(response=rownames(ord$loadings),ord$loadings),
               scores=score_table)
    for (k in names(ex)) write.csv(ex[[k]],file.path(out,paste0("va-binomial-links-fit-",rank,"-",link,"-",k,".csv")),
                                  row.names=FALSE,na="missing")
    cat(rank,link,point$header$family,point$header$eval_method,point$header$objective_type,
        sprintf("%.17g",point$header$elbo),"\n")
    if (rank==1L && link=="probit") {
      refuses(gllvmTMB(form,data,unit="unit",family=binomial(link=link),control=ctrl,silent=TRUE))
      jj <- gllvmTMBcontrol(integration="va",se=FALSE,va_eval_method="jj")
      refuses(gllvmTMB(form,data,unit="unit",family=binomial(link=link),control=jj,missing=policy,silent=TRUE))
    }
  }
}
