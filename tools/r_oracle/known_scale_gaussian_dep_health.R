# Seeded fit health and fixed-mean covariance oracle for the known-SD Gaussian unit fit.
library(gllvmTMB)
args <- commandArgs(TRUE)
if (length(args) != 2L) stop("Usage: known_scale_gaussian_dep_health.R INPUT.csv OUTPUT")
wide <- read.csv(args[[1]])
out <- args[[2]]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
helper <- if ("responses" %in% getNamespaceExports("gllvmTMB")) "responses" else "traits"
label <- if (helper=="responses") "response" else "trait"
names(wide)[names(wide)=="id"] <- "unit"
labels <- letters[1:4]
long <- do.call(rbind, lapply(labels,function(x) {
  data <- data.frame(unit=wide$unit,value=wide[[x]])
  data[[label]] <- x
  data
}))
long <- long[rev(seq_len(nrow(long))),]

emit <- function(key, value, header=FALSE) {
  write.table(value,file.path(out,paste0(key,".tsv")),sep="\t",row.names=FALSE,
              col.names=header,quote=FALSE,na="NA")
}
fw <- as.formula(sprintf("%s(a,b,c,d) ~ 1 + dep(1 | unit)",helper))
fl <- as.formula(sprintf("value ~ 0 + %s + dep(0 + %s | unit)",label,label))
for (layout in c("wide","long")) {
  for (scenario in c("interior","floor","skipped")) {
    sd <- if (scenario=="floor") .65 else .30
    control <- gllvmTMBcontrol(optimizer="optim",se=scenario!="skipped",
                             optArgs=list(method="BFGS",control=list(reltol=1e-13)))
    request <- list(if (layout=="wide") fw else fl, if (layout=="wide") wide else long,
                    unit="unit",known_sigma_eps=sd,control=control)
    if (layout=="long") request[[label]] <- label
    fit <- do.call(gllvmTMB,request)
    key <- paste(layout,scenario,sep="-")
    health <- check_gllvmTMB(fit)
    emit(paste0(key,"-health"),health,TRUE)
    emit(paste0(key,"-strict"),check_gllvmTMB(fit,gradient_thresh=0,se_thresh=.12,
                                           weak_axis_thresh=.07,cross_loading_thresh=.7,
                                           sigma_eps_thresh=.7),TRUE)
    if (scenario=="skipped") {
      refused <- tryCatch(vcov(fit),error=conditionMessage)
      stopifnot(is.character(refused),length(refused)==1L)
      fit <- standard_errors(fit)
    }
    cv <- vcov(fit)
    stopifnot(is.matrix(cv),all(is.finite(cv)),is.matrix(fit$sd_report$cov.fixed))
    emit(paste0(key,"-labels"),t(rownames(cv)))
    emit(paste0(key,"-means"),t(as.numeric(fit$tmb_obj$env$parList()$b_fix)))
    emit(paste0(key,"-vcov"),cv)
    emit(paste0(key,"-corr"),vcov(fit,corr=TRUE))
  }
}
