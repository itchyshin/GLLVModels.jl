# Args: output directory, replicated Gaussian CSV, saved rank-two TSV.
suppressPackageStartupMessages(library(gllvmTMB))
args <- commandArgs(TRUE)
out <- args[1L]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
modern <- "--responses" %in% args
helper <- if (modern) "responses" else "traits"
label <- if (modern) "response" else "trait"

emit <- function(value, name) {
  write.table(value, file.path(out,paste0(name,".tsv")), sep="\t",
              quote=FALSE, row.names=FALSE)
}
d1 <- read.csv(args[2L])
d1$b <- d1$b + 1.2*sin(2.481*as.integer(substring(d1$unit,2)))
d2 <- read.table(args[3L],sep="\t",header=TRUE)

record <- function(d, rank, layout, sd) {
  keys <- setdiff(names(d),c("unit","unit_obs"))
  suffix <- sprintf("latent(1 | unit,d=%d,unique=TRUE) + latent(1 | unit_obs,d=%d,unique=TRUE)", rank, rank)
  if (layout == "wide") {
    form <- as.formula(sprintf("%s(%s) ~ 1 + %s",helper,paste(keys,collapse=","),suffix))
    data <- d
    extra <- list()
  } else {
    data <- do.call(rbind,lapply(keys,function(key) {
      x <- data.frame(unit=d$unit,unit_obs=d$unit_obs,value=d[[key]],response_key=key)
      names(x)[4L] <- label
      x
    }))
    rhs <- gsub("latent(1 |",paste0("latent(0 + ",label," |"),suffix,fixed=TRUE)
    form <- as.formula(paste("value ~ 0 +",label,"+",rhs))
    extra <- list(label)
    names(extra) <- if (modern) "response" else "trait"
  }
  fit <- do.call(gllvmTMB,c(list(form,data,unit="unit",unit_obs="unit_obs",known_sigma_eps=sd,
    control=gllvmTMBcontrol(n_init=1L,init_jitter=0,se=TRUE),silent=TRUE),extra))
  tag <- paste(rank,layout,sep="-")
  emit(data.frame(ll=as.numeric(suppressWarnings(logLik(fit))),sd=sd,
                  pd=isTRUE(fit$sd_report$pdHess)),paste0(tag,"-fit"))
  if (isTRUE(fit$sd_report$pdHess)) {
    joint <- gllvmTMB:::.gllvmTMB_sdreport_loading_ridge(
      fit$tmb_obj,fit$opt$par,Inf,getJointPrecision=TRUE)$jointPrecision
    random <- which(rownames(joint) %in% c("z_B","z_W","s_B","s_W"))
    stopifnot(length(random)==length(fit$tmb_obj$env$random))
    full <- as.matrix(solve(joint))
    cond <- as.matrix(solve(joint[random,random]))
  }
  for (tier in c("unit","unit_obs")) {
    name <- paste(tag,tier,sep="-")
    u <- suppressWarnings(ordination_uncertainty(fit,level=tier))
    writeLines(capture.output(returned <- print(u)),file.path(out,paste0(name,"-text.txt")))
    stopifnot(identical(returned,u), identical(rownames(u$scores),rownames(u$se)))
    conditional <- array(NA_real_,dim(u$cov))
    if (isTRUE(fit$sd_report$pdHess)) {
      z <- which(rownames(joint)==if(tier=="unit") "z_B" else "z_W")
      for (i in seq_len(nrow(u$scores))) {
        idx <- z[(i-1L)*rank+seq_len(rank)]
        sel <- match(idx,random)
        stopifnot(max(abs(full[idx,idx]-u$cov[,,i]))<1e-8)
        conditional[,,i] <- cond[sel,sel]
      }
    }
    emit(data.frame(key=rownames(u$scores),u$scores),paste0(name,"-scores"))
    emit(data.frame(response=rownames(getLoadings(fit,level=tier)),
                    suppressMessages(getLoadings(fit,level=tier))),paste0(name,"-loadings"))
    pairs <- expand.grid(i=seq_len(rank),j=seq_len(rank),key=rownames(u$scores))
    emit(transform(pairs,joint=as.vector(u$cov),conditional=as.vector(conditional)),
         paste0(name,"-covariance"))
  }
  invisible(fit)
}

emit(d1,"1-data")
emit(d2,"2-data")
fit <- record(d1,1L,"wide",.001*sd(as.matrix(d1[c("a","b","c")])))
record(d1,1L,"long",.001*sd(as.matrix(d1[c("a","b","c")])))
record(d2,2L,"wide",.35)

failed <- fit
failed$sd_report$pdHess <- FALSE
warned <- FALSE
missing <- withCallingHandlers(ordination_uncertainty(failed),warning=function(w) {
  warned <<- TRUE
  invokeRestart("muffleWarning")
})
stopifnot(warned,all(is.na(missing$cov)),all(is.na(missing$se)))
writeLines(capture.output(print(missing)),file.path(out,"unavailable-display.txt"))
failed$sd_report <- NULL
refusal <- tryCatch(ordination_uncertainty(failed),error=identity)
stopifnot(inherits(refusal,"gllvmTMB_ordination_uncertainty_no_sdreport"))
writeLines(conditionMessage(refusal),file.path(out,"no-curvature-refusal.txt"))
