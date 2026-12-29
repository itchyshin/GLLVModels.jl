# Pass output directory, runtime directory, Julia project, checkout and Julia bin.
# Add --responses for the R naming candidate.
library(gllvmTMB)
a <- commandArgs(TRUE)
out <- a[[1L]]
runtime <- a[[2L]]
options(gllvmTMB.julia_project=a[[3L]],gllvmTMB.GLLVModels.jl.path=a[[4L]],gllvmTMB.julia_home=a[[5L]])
preferred <- "--responses" %in% a
emit <- function(value,name) {
  write.table(value,file.path(out,paste0(name,".tsv")),sep="\t",row.names=FALSE,quote=FALSE)
}
set.seed(11)
n <- 36L
d <- expand.grid(rep=1:2,response=c("a","b","c"),rec=1:4,site=seq_len(n))
d$site_rec <- paste(d$site,d$rec,sep="_")
response <- match(d$response,c("a","b","c"))
B <- matrix(rnorm(n*3,sd=sqrt(.6)),n,3)
records <- unique(d$site_rec)
W <- matrix(rnorm(length(records)*3,sd=sqrt(.4)),length(records),3)
d$value <- B[cbind(d$site,response)] + W[cbind(match(d$site_rec,records),response)] + rnorm(nrow(d))
d$trait <- d$response
fit <- if (preferred) {
  gllvmTMB(value ~ 0 + response + indep(0 + response | site) + indep(0 + response | site_rec),
           data=d,response="response",unit="site",unit_obs="site_rec")
} else {
  gllvmTMB(value ~ 0 + trait + indep(0 + trait | site) + indep(0 + trait | site_rec),
           data=d,trait="trait",unit="site",unit_obs="site_rec")
}
d <- d[order(d$site,d$rec,d$rep,d$response),]
lines <- sprintf("%d\t%d\t%d\t%s\t%.17g",d$site,d$rec,d$rep,d$response,d$value)
writeLines(lines,file.path(out,"repeated-input.tsv"))
icc <- suppressMessages(extract_ICC_site(fit))
B <- diag(suppressMessages(extract_Sigma(fit,level="unit",link_residual="none"))$Sigma)
W <- diag(suppressMessages(extract_Sigma(fit,level="unit_obs",link_residual="none"))$Sigma)
sigma <- fit$report$sigma_eps
stopifnot(fit$opt$convergence == 0L, isTRUE(fit$sd_report$pdHess),
          max(abs(icc - B/(B+W+sigma^2))) < 1e-12,
          max(abs(icc - B/(B+W))) > .2,
          is.null(extract_communality(fit)), is.null(extract_communality(fit,level="unit_obs")),
          inherits(try(extract_repeatability(fit,method="profile"),silent=TRUE),"try-error"))
for (level in c(.95,.90)) {
  report <- suppressMessages(suppressWarnings(extract_repeatability(fit,level=level)))
  stopifnot(max(abs(report$R-icc)) < 1e-12,
            all(report$lower<report$R & report$R<report$upper))
  emit(report,paste0("repeated-wald-",level))
}
emit(data.frame(trait=names(icc),between=B,within=W,ICC=unname(icc)),"repeated-points")
writeLines(sprintf("%.17g",c(as.numeric(logLik(fit)),sigma)),file.path(out,"repeated-fit.txt"))
cat("Native repeated Gaussian ICC and Wald reports verified.\n")
wide <- if (preferred) "responses" else "traits"
for (tag in c("gaussian","gaussian-unique","beta")) {
  beta <- tag=="beta"
  unique <- tag=="gaussian-unique"
  data <- if (beta) readRDS(file.path(runtime,"response-kernel-coefficients/bridge-beta/pin/beta-masked-input.rds")) else
    read.csv(file.path(runtime,if (unique) "matched-vp.csv" else "matched-gaussian.csv"))
  unit <- names(data)[[1L]]
  labels <- names(data)[-1L]
  form <- as.formula(sprintf("%s(%s) ~ 1 + latent(1 | %s,d=1,unique=%s)",wide,
                              paste(labels,collapse=","),unit,toupper(unique)))
  fit <- if (beta) gllvmTMB(form,data,unit=unit,family=Beta(),missing=miss_control(response="include")) else
    gllvmTMB(form,data,unit=unit)
  for (link in c("auto","none")) {
    result <- suppressMessages(extract_communality(fit,link_residual=link))
    shared <- suppressMessages(extract_Sigma(fit,part="shared",link_residual="none")$Sigma)
    total <- suppressMessages(extract_Sigma(fit,link_residual=link)$Sigma)
    stopifnot(identical(names(result),labels),isTRUE(all.equal(result,diag(shared)/diag(total))))
    emit(data.frame(trait=names(result),estimate=unname(result)),paste(tag,link,sep="-"))
  }
  stopifnot(is.null(extract_communality(fit,level="unit_obs")))
  if (beta) {
    id <- fit$tmb_data$trait_id + 1L
    means <- vapply(seq_along(labels), function(j) mean(plogis(fit$report$eta[id==j])), 0.0)
    stopifnot(all(tabulate(id)==nrow(data)))
    emit(data.frame(trait=labels,mean=means),"beta-full-grid-means")
    bridge <- gllvmTMB(form,data,unit=unit,engine="julia",family=Beta(),
                       missing=miss_control(response="include"))
    stopifnot(inherits(try(extract_communality(bridge),silent=TRUE),"try-error"))
  }
  cat(tag,"point communality verified.\n")
}
