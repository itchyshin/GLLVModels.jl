# Paired oracle for the rank-zero independent Gaussian unit formula.
library(gllvmTMB)
args <- commandArgs(TRUE)
if (length(args) != 2L) stop("Usage: independent_gaussian.R INPUT.csv OUTPUT_DIR")
wide <- read.csv(args[[1]])
out <- args[[2]]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
helper <- if ("responses" %in% getNamespaceExports("gllvmTMB")) "responses" else "traits"
label <- if (helper == "responses") "response" else "trait"
labels <- letters[1:4]
control <- gllvmTMBcontrol(optimizer="optim",
                           optArgs=list(method="BFGS",control=list(reltol=1e-13)))
long <- do.call(rbind, lapply(labels, function(name) {
  data <- data.frame(id=wide$id,value=wide[[name]])
  data[[label]] <- name
  data
}))
long <- long[rev(seq_len(nrow(long))),]
save_table <- function(x, key, header=FALSE) {
  write.table(x, file.path(out,paste0(key,".tsv")), sep="\t", row.names=FALSE,
              col.names=header, quote=FALSE, na="NA")
}
emit <- function(fit, key) {
  stopifnot(fit$opt$convergence == 0L)
  ll <- logLik(fit)
  eps <- exp(fit$tmb_obj$env$parList()$log_sigma_eps[1])
  save_table(t(c(as.numeric(ll), attr(ll,"df"), nobs(fit), df.residual(fit), eps)), paste0(key,"-fit"))
  v <- VP(fit)
  stopifnot(identical(colnames(v),c("diag_B","residual")),identical(rownames(v),labels))
  save_table(v,paste0(key,"-vp"),TRUE)
  save_table(t(fit$tmb_obj$env$parList()$b_fix),paste0(key,"-coef"))
  save_table(extract_Sigma(fit,level="unit",part="total")$Sigma,paste0(key,"-sigma"))
  save_table(getREsd(fit),paste0(key,"-sd"))
  r <- extract_correlations(fit)
  stopifnot(all(r$correlation == 0),nrow(r)==6L)
  save_table(r,paste0(key,"-cor"),TRUE)
}
for (common in c(FALSE,TRUE)) {
  option <- if (common) "TRUE" else "FALSE"
  tag <- if (common) "common" else "separate"
  fw <- as.formula(sprintf("%s(a,b,c,d) ~ 1 + indep(1 | id, common=%s)",helper,option))
  fl <- as.formula(sprintf("value ~ 0 + %s + indep(0 + %s | id, common=%s)",label,label,option))
  emit(gllvmTMB(fw,wide,unit="id",control=control),paste0(tag,"-wide"))
  args <- list(fl, long, unit="id", control=control)
  args[[label]] <- label
  emit(do.call(gllvmTMB,args),paste0(tag,"-long"))
}
boundary <- wide
boundary$d <- 1
fw <- as.formula(sprintf("%s(a,b,c,d) ~ 1 + indep(1 | id)",helper))
fit <- gllvmTMB(fw,boundary,unit="id")
v <- as.numeric(extract_Sigma(fit,part="unique")$s)
stopifnot(v[4] > 0, v[4] < 1e-12)
save_table(t(c(as.numeric(logLik(fit)),v)), "boundary")
boundary_cor <- extract_correlations(fit)
stopifnot(nrow(boundary_cor) == 6L, all(boundary_cor$correlation == 0))
save_table(boundary_cor, "boundary-cor", TRUE)

implicit <- as.formula(sprintf("%s(a,b,c,d) ~ indep(1 | id)",helper))
explicit <- as.formula(sprintf("%s(a,b,c,d) ~ 1 + indep(1 | id)",helper))
stopifnot(identical(as.numeric(logLik(gllvmTMB(implicit,wide,unit="id",control=control))),
                    as.numeric(logLik(gllvmTMB(explicit,wide,unit="id",control=control)))))
