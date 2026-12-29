# Usage: Rscript --vanilla twolevel_formula.R output-directory replicated-gaussian.csv
library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
wide <- read.csv(args[[2L]])
labels <- c("a","b","c")
modern <- "responses" %in% getNamespaceExports("gllvmTMB")
response <- if (modern) "response" else "trait"
wide_helper <- if (modern) "responses" else "traits"
sd <- max(1e-3 * stats::sd(as.matrix(wide[labels])), 1e-6)
control <- gllvmTMBcontrol(n_init=1L,init_jitter=0,se=FALSE)
long <- do.call(rbind, lapply(labels, function(label) {
  x <- data.frame(unit=wide$unit, unit_obs=wide$unit_obs, value=wide[[label]], label=label)
  names(x)[4L] <- response
  x
}))
wide_formula <- as.formula(sprintf(
  "%s(a,b,c) ~ 1 + latent(1 | unit,d=1,unique=TRUE) + latent(1 | unit_obs,d=1,unique=TRUE)", wide_helper))
long_formula <- as.formula(sprintf(
  "value ~ 0 + %s + latent(0 + %s | unit,d=1,unique=TRUE) + latent(0 + %s | unit_obs,d=1,unique=TRUE)",
  response,response,response))
fit_both <- function(layout, d, f) {
  params <- list(f,d,unit="unit",unit_obs="unit_obs",
                 known_sigma_eps=sd,control=control,silent=TRUE)
  if (layout == "long") params[[response]] <- response
  do.call(gllvmTMB, params)
}
emit <- function(x, tag, headers=TRUE) {
  write.table(x,file.path(out,paste0(tag,".tsv")),sep="	",quote=FALSE,
              row.names=FALSE,col.names=headers)
}
zero <- tryCatch(
  gllvmTMB(wide_formula, wide, unit="unit", unit_obs="unit_obs",
           known_sigma_eps=0, control=control, silent=TRUE),
  error=conditionMessage
)
stopifnot(is.character(zero), grepl("known_sigma_eps", zero, fixed=TRUE))
base_sd <- sd
removed <- wide$unit_obs[c(3L, 4L, 15L, 45L)]
for (layout in c("wide","long","wide-unbalanced","long-unbalanced","wide-high-sd","long-high-sd")) {
  sd <- if (endsWith(layout, "-high-sd")) .6 else base_sd
  is_wide <- startsWith(layout, "wide")
  data <- if (is_wide) wide else long
  if (endsWith(layout, "-unbalanced")) data <- data[!data$unit_obs %in% removed,]
  fit <- if (is_wide) fit_both("wide",data,wide_formula) else fit_both("long",data,long_formula)
  ll <- suppressWarnings(logLik(fit))
  emit(data.frame(ll=as.numeric(ll),nobs=nobs(fit),dof=attr(ll,"df"),sd=sd),paste0(layout,"-fit"))
  for (tier in c("unit","unit_obs")) {
    covariance <- suppressMessages(extract_Sigma(fit,level=tier,link_residual="none"))
    emit(covariance$Sigma,paste(layout,tier,"cov",sep="-"),FALSE)
    emit(covariance$R,paste(layout,tier,"cor",sep="-"),FALSE)
  }
  pred <- predict(fit,type="response")
  fixed <- predict(fit,type="response",re_form=~0)
  stopifnot(identical(pred$unit,fixed$unit),identical(pred[[fit$trait_col]],fixed[[fit$trait_col]]))
  emit(data.frame(unit=pred$unit,response=pred[[fit$trait_col]],fit=pred$est,fixed=fixed$est),
       paste0(layout,"-prediction"))
  emit(model.matrix(fit),paste0(layout,"-design"),FALSE)
}
