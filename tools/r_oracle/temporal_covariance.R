# Rscript --vanilla oracle.R INPUT_DIR OUTPUT_DIR [--legacy]
library(gllvmTMB)
args <- commandArgs(TRUE)
dir.create(args[2L], recursive = TRUE, showWarnings = FALSE)
current <- "responses" %in% getNamespaceExports("gllvmTMB") && !("--legacy" %in% args)
label <- if (current) "response" else "trait"
control <- gllvmTMBcontrol(n_init=1L,se=FALSE,optimizer="optim",
    optArgs=list(method="BFGS",control=list(reltol=1e-15,maxit=5000)),
    optimizer_passes=3L)
paths <- function(key) file.path(args[2L], paste0(key,".tsv"))
write_tsv <- function(x,key,header=FALSE) write.table(x,paths(key),sep="\t",quote=FALSE,row.names=FALSE,col.names=header)
for (name in c("ar1-latent", "ou-dependent")) {
  data <- read.delim(file.path(args[1L],paste0(name,"-input.tsv")))
  data$series <- factor(data$series)
  data$trait <- factor(data$trait,levels=paste0("t",1:3))
  names(data)[3L] <- label
  structure <- if (name == "ar1-latent") {
    sprintf("temporal_latent(0 + %s | series, time = occasion, d = 1, unique = TRUE)",label)
  } else {
    sprintf("temporal_dep(0 + %s | series, time = occasion, structure = 'ou')",label)
  }
  expr <- as.formula(sprintf("value ~ 0 + %s + %s",label,structure))
  call <- list(expr,data,unit="series",family=gaussian(),silent=TRUE,control=control)
  call[[label]] <- label
  fit <- do.call(gllvmTMB,call)
  result <- extract_temporal(fit)
  ll <- logLik(fit)
  cov <- tcrossprod(result$loadings)
  if (nrow(result$variance)>0L) diag(cov) <- diag(cov) + result$variance$value
  prediction <- predict(fit)
  actual_label <- if ("response" %in% names(prediction)) "response" else "trait"
  key <- c("series","occasion",actual_label)
  stopifnot(nrow(prediction)==nrow(data), !anyDuplicated(prediction[key]),
            nrow(data)==1440L, fit$opt$convergence==0L,
            nrow(cov)==3L, all(is.finite(cov)))
  keys <- prediction[c(key,"est")]
  names(keys)[3L] <- "response"
  wide <- reshape(data,idvar=c("series","occasion"),timevar=label,direction="wide")
  names(wide) <- sub("^value[.]","",names(wide))
  helper <- if(current) "responses" else "traits"
  wide_term <- sub(sprintf("0 + %s | series",label),"1 | series",structure,fixed=TRUE)
  wide_formula <- as.formula(sprintf("%s(t1,t2,t3) ~ 1 + %s",helper,wide_term))
  wide_fit <- gllvmTMB(wide_formula,wide,unit="series",family=gaussian(),silent=TRUE,control=control)
  wide_ll <- as.numeric(logLik(wide_fit))
  wide_result <- predict(wide_fit)
  wide_label <- if ("response" %in% names(wide_result)) "response" else "trait"
  wide_keys <- wide_result[c("series","occasion",wide_label,"est")]
  names(wide_keys)[3L] <- "response"
  rows <- merge(keys,wide_keys,by=c("series","occasion","response"),sort=FALSE)
  stopifnot(wide_fit$opt$convergence==0L, nobs(wide_fit)==nobs(fit),
            abs(wide_ll-as.numeric(ll))<1e-6, nrow(rows)==nrow(keys),
            max(abs(rows$est.x-rows$est.y))<1e-4)
  write_tsv(wide_keys,paste0(name,"-wide-prediction"),header=TRUE)
  write_tsv(wide_ll,paste0(name,"-wide-likelihood"))
  write_tsv(keys,paste0(name,"-prediction"),header=TRUE)
  write_tsv(c(as.numeric(ll),attr(ll,"df"),nobs(fit),result$time$value,
              result$parameters$n_series,result$parameters$n_pairs),paste0(name,"-fit"))
  write_tsv(cov,paste0(name,"-covariance"))
  write_tsv(result$variance,paste0(name,"-variance"),header=TRUE)
  grid <- expand.grid(series=levels(data$series)[1L],occasion=max(data$occasion)+2,
                      response=levels(data[[label]]))
  names(grid)[3L] <- label
  refusal <- tryCatch(forecast_temporal(fit,grid),error=identity)
  stopifnot(inherits(refusal,"error"),grepl("temporal_indep",conditionMessage(refusal),fixed=TRUE))
  cat(name, as.numeric(ll), result$time$value, result$parameters$n_pairs, "\n")
}
