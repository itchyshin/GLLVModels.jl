# Pass output directory, runtime directory, Julia project, checkout and Julia bin.
# Add --responses for the local R response-naming candidate.
# Pass --twolevel OUT to generate the paired two-level Gaussian fixture.
library(gllvmTMB)
args <- commandArgs(TRUE)
if (identical(args[[1L]], "--twolevel")) {
  out <- args[[2L]]
  set.seed(15103)
  n <- 50L
  m <- 4L
  p <- 3L
  unit <- rep(seq_len(n),each=m)
  unit_obs <- seq_len(n*m)
  B <- c(.9,.65,-.45) %o% rnorm(n) + c(.55,.6,.5)*matrix(rnorm(p*n),p,n)
  W <- c(.45,-.65,.50) %o% rnorm(n*m) + c(.45,.5,.5)*matrix(rnorm(p*n*m),p,n*m)
  Y <- c(1,2,-.5)+B[,unit]+W
  data <- data.frame(unit=rep(unit,each=p),unit_obs=rep(unit_obs,each=p),
                     trait=rep(c("a","b","c"),n*m),value=as.vector(Y))
  fit <- gllvmTMB(value ~ 0+trait+latent(0+trait|unit,d=1,unique=TRUE) +
                    latent(0+trait|unit_obs,d=1,unique=TRUE), data,
                  unit="unit",unit_obs="unit_obs",trait="trait")
  between <- suppressMessages(extract_Sigma(fit,level="unit",link_residual="none")$Sigma)
  within <- suppressMessages(extract_Sigma(fit,level="unit_obs",link_residual="none")$Sigma)
  icc <- suppressMessages(extract_ICC_site(fit))
  repeatability <- suppressMessages(suppressWarnings(extract_repeatability(fit)))
  stopifnot(fit$opt$convergence == 0L,
            isTRUE(all.equal(icc,diag(between)/(diag(between)+diag(within)),tolerance=1e-8)),
            isTRUE(all.equal(repeatability$R,unname(icc),tolerance=1e-8)))
  writeLines(sprintf("%d\t%.17g\t%.17g\t%.17g",unit,Y[1,],Y[2,],Y[3,]),
             file.path(out,"next-twolevel-data.tsv"))
  for (nm in c("between","within","icc","repeatability","fit")) {
    val <- if (nm=="fit") c(as.numeric(logLik(fit)),fit$opt$convergence) else
      if (nm=="repeatability") repeatability$R else get(nm)
    write.table(val,file.path(out,paste0("next-twolevel-",nm,".tsv")),row.names=FALSE,col.names=FALSE,sep="\t")
  }
  cat("Pinned R fit with mapped observation variance",format(fit$report$sigma_eps^2,digits=7),
      "and solver code",fit$opt$convergence,"\n")
  quit(save="no")
}
out <- args[[1L]]
runtime <- args[[2L]]
options(gllvmTMB.julia_project=args[[3L]], gllvmTMB.GLLVModels.jl.path=args[[4L]],
        gllvmTMB.julia_home=args[[5L]])
wide <- if ("--responses" %in% args) "responses" else "traits"
emit <- function(rows, tag, label) {
  write.table(rows, file.path(out,paste0(tag,"-",label,".tsv")),
              row.names=FALSE, quote=FALSE, sep="\t")
}
for (tag in c("gaussian","gaussian-unique","beta")) {
  beta <- tag == "beta"
  unique <- tag == "gaussian-unique"
  data <- if (beta) {
    readRDS(file.path(runtime,"response-kernel-coefficients/bridge-beta/pin/beta-masked-input.rds"))
  } else {
    read.csv(file.path(runtime,if (unique) "matched-vp.csv" else "matched-gaussian.csv"))
  }
  unit <- names(data)[[1L]]
  labels <- names(data)[-1L]
  formula <- as.formula(sprintf("%s(%s) ~ 1 + latent(1 | %s, d=1, unique=%s)",
                               wide, paste(labels,collapse=","), unit, toupper(unique)))
  fit <- if (beta) {
    gllvmTMB(formula,data,unit=unit,engine="julia",family=Beta(),
             missing=miss_control(response="include"))
  } else {
    gllvmTMB(formula,data,unit=unit)
  }
  for (entries in c("unique","all","upper","lower","offdiag","diag")) {
    rows <- extract_Sigma_table(fit,entries=entries)
    stopifnot(inherits(rows,"gllvmTMB_reportable_table"),
              all(rows$interval_status=="none"),all(is.na(rows$lower)))
    emit(rows,tag,paste0("total-",entries))
  }
  for (part in c("shared","unique")) {
    emit(extract_Sigma_table(fit,part=part,entries="lower"),tag,part)
  }
  for (rule in c("auto","none")) {
    emit(extract_Sigma_table(fit,level=c("unit_obs","unit","unit"),measure="correlation",
                             link_residual=rule),tag,paste0("correlation-",rule))
  }
  stopifnot(inherits(try(extract_Sigma_table(fit,level="unit_obs"),silent=TRUE),"try-error"),
            inherits(try(extract_Sigma_table(fit,part="shared",measure="correlation"),silent=TRUE),"try-error"))
  truths <- outer(seq_along(labels),seq_along(labels),function(i,j) 0.2/(abs(i-j)+1))
  diag(truths) <- seq_along(labels)+1
  dimnames(truths) <- list(labels,labels)
  truths <- truths[rev(labels),rev(labels)]
  emit(compare_Sigma_table(fit,truths),tag,"compare-cov")
  emit(compare_Sigma_table(fit,truths,measure="correlation",entries="offdiag"),tag,"compare-cor")
  partial <- truths
  partial[1L,2L] <- partial[2L,1L] <- NA_real_
  rows <- extract_Sigma_table(fit)
  emit(compare_Sigma_table(rows,partial),tag,"compare-missing")
  cat(tag,"verified",length(labels),"response labels\n")
}
