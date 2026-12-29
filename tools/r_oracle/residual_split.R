library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
preferred <- "--responses" %in% args
gaussian_data <- read.csv(args[[2L]])
binomial_rows <- read.csv(args[[3L]])
poisson_rows <- read.csv(args[[4L]])
control <- gllvmTMBcontrol(se=FALSE)
stopifnot(as.character(getRversion()) == "4.5.3")
label <- if (preferred) "response" else "trait"

emit <- function(value, name) {
  write.table(value, file.path(out,paste0(name,".tsv")), sep="\t", quote=FALSE, row.names=FALSE)
}

fit_long <- function(data, formula, family=gaussian(), observation=NULL) {
  data$response <- data$trait
  if (preferred) {
    gllvmTMB(formula, data=data, family=family, unit="unit", unit_obs=observation,
             response="response", control=control)
  } else {
    gllvmTMB(formula, data=data, family=family, unit="unit", unit_obs=observation,
             trait="trait", control=control)
  }
}

set.seed(1227L)
measured_grid <- function(repeats) {
  p <- 3L
  units <- 40L
  occasions <- units * 4L
  id <- rep(seq_len(units), each=4L)
  lb <- c(.7,.4,-.6)
  lw <- c(.45,-.65,.3)
  b <- tcrossprod(lb,rnorm(units)) + matrix(rnorm(p*units,sd=.35),p,units)
  w <- tcrossprod(lw,rnorm(occasions)) + matrix(rnorm(p*occasions,sd=.45),p,occasions)
  do.call(rbind, lapply(seq_len(repeats), function(replicate_id) {
    y <- c(.3,-.7,1.4)+b[,id]+w+matrix(rnorm(p*occasions,sd=.17),p,occasions)
    data.frame(unit=rep(id,each=p), occasion=rep(seq_len(occasions),each=p),
               trait=rep(c("c","a","b"),occasions), replicate=replicate_id,
               value=as.numeric(y))
  }))
}

for (repeats in 1:2) {
  path <- file.path(out,paste0("data-",repeats,".csv"))
  write.csv(measured_grid(repeats),path,row.names=FALSE)
  data <- read.csv(path)
  data$trait <- factor(data$trait,levels=c("c","a","b"))
  form <- as.formula(sprintf(
    "value ~ 0+%s+latent(0+%s|unit,d=1,unique=TRUE)+latent(0+%s|occasion,d=1,unique=TRUE)",
    label,label,label))
  fit <- fit_long(data,form,observation="occasion")
  stopifnot(fit$opt$convergence==0L, isTRUE(fit$use$diag_W))
  split <- extract_residual_split(fit)
  between <- suppressMessages(extract_Sigma(fit,level="unit",part="total"))$Sigma
  within <- suppressMessages(extract_Sigma(fit,level="unit_obs",part="total"))$Sigma
  within_diag <- suppressMessages(extract_Sigma(fit,level="unit_obs",part="unique"))$s
  stopifnot(all(split$sigma2_d==0), all(within_diag>0))
  expected <- if (repeats==1L) as.numeric(within_diag) else rep(0,3)
  stopifnot(identical(split$sigma2_e,expected),identical(split$sigma2_total,expected))
  layouts <- list(auto=NULL, B="B", W="W", both=c("W","B"), duplicates=c("W","B","W"))
  for (key in names(layouts)) {
    omega <- extract_Omega(fit,tiers=layouts[[key]])
    expected_covariance <- switch(key, B=between, W=within, duplicates=between+2*within, between+within)
    stopifnot(max(abs(omega$Omega-expected_covariance))<1e-12,
              identical(split,omega$residual_split))
    axes <- expand.grid(response=rownames(omega$Omega),other=colnames(omega$Omega),
                        stringsAsFactors=FALSE)
    emit(cbind(axes,omega=as.numeric(omega$Omega),corr=as.numeric(omega$R_Omega)),
         paste(repeats,key,sep="-"))
  }
  emit(split,paste0(repeats,"-split"))
  emit(data.frame(loglik=as.numeric(logLik(fit))),paste0(repeats,"-likelihood"))
}

prefix <- if (preferred) "responses" else "traits"
rhs <- c(fixed="1",shared="1+latent(1|id,d=1,unique=FALSE)",unique="1+latent(1|id,d=1,unique=TRUE)")
for (name in names(rhs)) {
  form <- as.formula(sprintf("%s(c,a,b) ~ %s",prefix,rhs[[name]]))
  fit <- gllvmTMB(form,data=gaussian_data,unit="id",control=control)
  split <- extract_residual_split(fit)
  stopifnot(identical(as.character(split$trait),c("c","a","b")),
            all(split$sigma2_d==0),all(split$sigma2_e==0),all(split$sigma2_total==0))
  emit(split,name)
}

for (link in c("logit","probit","cloglog")) {
  form <- as.formula(sprintf(
    "cbind(successes,failures) ~ 0+%s+latent(0+%s|unit,d=1,unique=FALSE)",label,label))
  fit <- fit_long(binomial_rows,form,family=binomial(link=link))
  split <- extract_residual_split(fit)
  stopifnot(identical(split, extract_Omega(fit)$residual_split),
            all(split$sigma2_e==0),
            all(split$sigma2_d==switch(link,logit=pi^2/3,probit=1,cloglog=pi^2/6)))
  emit(split,link)
}
poisson_rows$trait <- poisson_rows$response
form <- as.formula(sprintf("value ~ 0+%s+latent(0+%s|unit,d=1,unique=FALSE)",label,label))
fit <- fit_long(poisson_rows,form,family=poisson())
split <- extract_residual_split(fit)
output <- predict(fit)
means <- tapply(exp(output$est),output[[label]],mean)
stopifnot(identical(split,extract_Omega(fit)$residual_split),all(split$sigma2_e==0),
          max(abs(split$sigma2_d-log1p(1/means)))<1e-10)
emit(split,"poisson")
