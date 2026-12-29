# Rscript --vanilla twolevel_diagnostics.R output-directory replicated-gaussian.csv
library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1]]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
wide <- read.csv(args[[2]])
labels <- c("a","b","c")
modern <- "responses" %in% getNamespaceExports("gllvmTMB")
response <- if (modern) "response" else "trait"
helper <- if (modern) "responses" else "traits"
wf <- as.formula(sprintf("%s(a,b,c) ~ 1 + latent(1|unit,d=1,unique=TRUE) + latent(1|unit_obs,d=1,unique=TRUE)", helper))
lf <- as.formula(sprintf("value ~ 0+%s + latent(0+%s|unit,d=1,unique=TRUE) + latent(0+%s|unit_obs,d=1,unique=TRUE)",response,response,response))
control <- gllvmTMBcontrol(n_init=1L,init_jitter=0,se=FALSE,
  optArgs=list(control=list(rel.tol=1e-14,x.tol=1e-12,eval.max=2000,iter.max=2000)))
emit <- function(x,tag) write.table(x,file.path(out,paste0(tag,".tsv")),sep="\t",
                                    quote=FALSE,row.names=FALSE)
for (scenario in c("interior","boundary")) {
  data <- wide
  if (scenario == "interior") {
    data$unit <- as.integer(substring(data$unit,2))
    data$unit_obs <- as.integer(substring(data$unit_obs,2))
    data$b <- data$b + 1.2*sin(2.481*data$unit)
  }
  sd <- if (scenario == "boundary") .6 else .001*sd(as.matrix(data[labels]))
  for (layout in c("wide","long")) {
    x <- if (layout == "wide") data else do.call(rbind,lapply(labels,function(key) {
      d <- data.frame(unit=data$unit,unit_obs=data$unit_obs,value=data[[key]],label=key)
      names(d)[4L] <- response
      d
    }))
    if (scenario == "interior") x <- x[rev(seq_len(nrow(x))),]
    x$unit <- factor(x$unit,levels=rev(sort(unique(x$unit))))
    x$unit_obs <- factor(x$unit_obs,levels=rev(sort(unique(x$unit_obs))))
    tag <- paste(layout,scenario,sep="-")
    emit(x,paste0(tag,"-data"))
    params <- list(if (layout=="wide") wf else lf,x,unit="unit",unit_obs="unit_obs",
                   known_sigma_eps=sd,control=control,silent=TRUE)
    if (layout=="long") params[[response]] <- response
    fit <- do.call(gllvmTMB,params)
    td <- fit$tmb_data
    stopifnot(identical(levels(fit$data$unit),levels(x$unit)),
              identical(levels(fit$data$unit_obs),levels(x$unit_obs)))
    emit(data.frame(sd=sd, ll=as.numeric(suppressWarnings(logLik(fit)))),paste0(tag,"-fit"))
    emit(data.frame(unit=levels(x$unit)),paste0(tag,"-unit-levels"))
    emit(data.frame(unit_obs=levels(x$unit_obs)),paste0(tag,"-record-levels"))
    emit(data.frame(label=labels, B=fit$report$Lambda_B[,1], W=fit$report$Lambda_W[,1],
                    Bsd=fit$report$sd_B, Wsd=fit$report$sd_W),paste0(tag,"-factors"))
    seed <- 33L
    set.seed(12L)
    original <- .Random.seed
    rc <- simulate(fit,nsim=3L,seed=seed,condition_on_RE=TRUE)
    rm <- simulate(fit,nsim=3L,seed=seed)
    stopifnot(identical(original,.Random.seed))
    observed <- as.numeric(td$y)
    eta <- predict(fit)$est
    fixed <- predict(fit,re_form=~0)$est
    set.seed(seed)
    independent <- replicate(3L,eta+sd*rnorm(length(eta)))
    stopifnot(max(abs(rc-independent))<1e-12)
    colnames(rc) <- paste0("rc",seq_len(ncol(rc)))
    colnames(rm) <- paste0("rm",seq_len(ncol(rm)))
    emit(data.frame(unit=fit$data$unit,unit_obs=fit$data$unit_obs,response=fit$data[[fit$trait_col]],
                    observed,eta,fixed,rc,rm),paste0(tag,"-draws"))
    warnings <- character()
    exact <- withCallingHandlers(residuals(fit,seed=seed,scale="uniform"),warning=function(w) {
      warnings <<- c(warnings,conditionMessage(w))
      invokeRestart("muffleWarning")
    })
    stopifnot(length(warnings)==1L,grepl("not informative",warnings,fixed=TRUE))
    emit(diagnostic_table(exact),paste0(tag,"-exact"))
    exact_normal <- suppressWarnings(residuals(fit,seed=seed,condition_on_RE=FALSE))
    stopifnot(max(abs(exact$u-exact_normal$u))<1e-14)
    emit(data.frame(residual=exact_normal$residual),paste0(tag,"-normal"))
    rank <- residuals(fit,type="simulation_rank",trait=c("b","c"),seed=seed,ndraws=4L,
                      condition_on_RE=FALSE)
    emit(diagnostic_table(rank),paste0(tag,"-ranks"))
    emit(diagnostic_table(rank,table="row_status"),paste0(tag,"-status"))
    stopifnot(inherits(try(residuals(fit,type="pearson"),silent=TRUE),"try-error"),
              inherits(try(residuals(fit,type="simulation_rank",nsim=1),silent=TRUE),"try-error"))
    fresh <- if (scenario == "interior") {
      data.frame(unit=c("new","1","2","2"),unit_obs=c("1","5","1",NA),label=c("a","b","c","a"))
    } else {
      data.frame(unit=c("new","u01","u02","u02"),unit_obs=c("o001","o005","o001",NA),label=c("a","b","c","a"))
    }
    names(fresh)[3L] <- response
    fresh_pred <- suppressMessages(predict(fit,newdata=fresh)$est)
    fresh_draws <- suppressMessages(simulate(fit,newdata=fresh,nsim=3L,seed=seed))
    emit(data.frame(est=fresh_pred,fresh_draws),paste0(tag,"-fresh"))
    unknown <- transform(fresh,unit_obs="unseen")
    stopifnot(inherits(try(simulate(fit,newdata=unknown,seed=seed),silent=TRUE),"try-error"),
              inherits(try(predict(fit,newdata=unknown,re_form=~0),silent=TRUE),"try-error"))
  }
}
