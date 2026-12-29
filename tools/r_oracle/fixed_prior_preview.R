# Pass an output directory. Add --responses for the R naming candidate.
library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
preferred <- "--responses" %in% args
stopifnot(as.character(getRversion())=="4.5.3")
emit <- function(x,name) {
  write.table(x,file.path(out,paste0(name,".tsv")),sep="\t",quote=FALSE,row.names=FALSE)
}
run <- function(...) fixed_effect_priors(...)
cases <- list(
  boolean_intercept=quote(run("logit", "a", standardized=TRUE, intercept_scale=TRUE)),
  boolean_slope=quote(run("logit", "a", standardized=TRUE, slope_scale=TRUE)),
  boolean_variance=quote(run("logit", "a", standardized=TRUE, additional_variance=FALSE)),
  positional_boolean=quote(run("logit", "a", "a:x", TRUE, 1, TRUE, 0)),
  null_names=quote(run("logit", intercepts=NULL, slopes="a:x", standardized=TRUE)),
  null_scale=quote(run("logit", "a", standardized=TRUE, intercept_scale=NULL)),
  null_variance=quote(run("logit", "a", standardized=TRUE, additional_variance=NULL)),
  numeric_name=quote(run("logit", 1, standardized=TRUE)),
  list_of_names=quote(run("logit", list("a"), standardized=TRUE)),
  empty_names=quote(run("logit", standardized=TRUE)),
  duplicate_names=quote(run("logit", "a", "a", standardized=TRUE)),
  no_confirmation=quote(run("logit", "a")),
  numeric_confirmation=quote(run("logit", "a", standardized=1)),
  unknown_link=quote(run("cloglog", "a", standardized=TRUE)),
  negative_variance=quote(run("logit", "a", standardized=TRUE, additional_variance=-1)),
  nonfinite=quote(run("logit", "a", standardized=TRUE, slope_scale=Inf)),
  zero_scale=quote(run("logit", "a", standardized=TRUE, slope_scale=0)),
  precision_overflow=quote(run("logit", "a", standardized=TRUE, intercept_scale=1e-220)),
  precision_underflow=quote(run("logit", "a", standardized=TRUE, intercept_scale=1e200)),
  overflow=quote(run("logit", "a", standardized=TRUE, intercept_scale=1e308, additional_variance=1e308))
)
admitted <- vapply(cases,function(call) !inherits(try(eval(call),silent=TRUE),"try-error"),logical(1L))
stopifnot(!any(admitted))
emit(data.frame(case=names(admitted),admitted=unname(admitted)),"validation")

set.seed(12062L)
n <- 60L
labels <- c("a","b","c")
x <- as.numeric(scale(rnorm(n))) * .5
beta <- c(-.3,.4,.1)
gamma <- .8
eta <- sweep(matrix(beta,3,n),2,gamma*x,"+")
for (link in c("logit","probit")) {
  preview <- fixed_effect_priors(link, c("response a","response b"), "response a:time centered",
                                 standardized=TRUE,intercept_scale=1.5,
                                 slope_scale=.7,additional_variance=.4)
  emit(preview,paste0(link,"-preview"))
  emit(as.data.frame(attr(preview,"calibration")),paste0(link,"-calibration"))
  probability <- if (link=="logit") plogis(eta) else pnorm(eta)
  y <- matrix(rbinom(length(eta),1,as.vector(probability)),3,n)
  d <- data.frame(response=rep(labels,n),unit=rep(seq_len(n),each=3),
                  value=as.vector(y),x=rep(x,each=3))
  d$trait <- d$response
  intercept <- if (preferred) "responseb" else "traitb"
  priors <- fixed_effect_priors(link,intercept,"x",standardized=TRUE,
                                intercept_scale=.65,slope_scale=.38,additional_variance=.5)
  emit(transform(priors,coefficient=sub("^response","trait",coefficient)),paste0(link,"-fit-priors"))
  ctrl <- gllvmTMBcontrol(fixed_effect_priors=priors,se=FALSE,n_init=1L,
                          optArgs=list(control=list(rel.tol=1e-11,x.tol=1e-8)))
  fit <- if (preferred) {
    gllvmTMB(value ~ 0 + response + x,d,response="response",unit="unit",
             family=binomial(link),control=ctrl)
  } else {
    gllvmTMB(value ~ 0 + trait + x,d,trait="trait",unit="unit",
             family=binomial(link),control=ctrl)
  }
  if (link=="logit") {
    rejected <- tryCatch(gllvmTMB(value ~ 0 + trait + x,d,trait="trait",unit="unit",
                         family=binomial(link),engine="julia",control=ctrl),error=identity)
    stopifnot(inherits(rejected,"gllvmTMB_fixed_prior_unsupported"))
  }
  coef_fit <- coef(fit)
  names_fit <- names(coef_fit)
  # The long naming candidate changes the formula-derived prefix. The
  # prior lookup target and comparison output use the fitted response keys.
  names_fit <- sub("^response","trait",names_fit)
  where <- match(priors$coefficient,names(coef_fit))
  prior_nll <- -sum(dnorm(coef_fit[where],priors$mean,priors$sd,log=TRUE))
  stopifnot(!anyNA(where),fit$opt$convergence==0L,
            all(names_fit==c("traita","traitb","traitc","x")),
            max(abs(c(prior_nll-fit$objective_components$fixed_effect_prior_nll,
                      fit$opt$objective+as.numeric(logLik(fit))-prior_nll))) < 1e-8)
  writeLines(sprintf("%.17g\t%d\t%d\t%d",x,y[1,],y[2,],y[3,]),file.path(out,paste0(link,"-data.tsv")))
  emit(data.frame(coefficient=names_fit,estimate=as.numeric(coef_fit)),paste0(link,"-fit"))
  emit(data.frame(loglik=as.numeric(logLik(fit)),prior_nll=prior_nll,objective=fit$opt$objective),
       paste0(link,"-objective"))
  predictions <- predict(fit,type="response")
  key <- if ("response" %in% names(predictions)) "response" else "trait"
  emit(data.frame(unit=as.integer(as.character(predictions$unit)),
                  response=as.character(predictions[[key]]),estimate=predictions$est),paste0(link,"-predict"))
}
