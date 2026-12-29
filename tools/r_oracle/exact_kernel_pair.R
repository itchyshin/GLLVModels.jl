# Ordinary exact Gaussian paired-kernel formula reference.
library(gllvmTMB)
out <- commandArgs(TRUE)[1]
dir.create(out, showWarnings = FALSE, recursive = TRUE)
new_names <- "responses" %in% getNamespaceExports("gllvmTMB")
wide_helper <- if (new_names) "responses" else "traits"
label <- if (new_names) "response" else "trait"
units <- sprintf("u%02d",1:24)
labels <- c("t1","t2","t3")
K_phy <- .65^abs(outer(seq_along(units),seq_along(units),"-"))
K_tip <- .20^abs(outer(seq_along(units),seq_along(units),"-"))
dimnames(K_phy) <- dimnames(K_tip) <- list(units,units)
long <- expand.grid(unit=units,response=labels, stringsAsFactors=FALSE)
ui <- match(long$unit,units)
ti <- match(long$response,labels)
n <- nrow(long)
set.seed(221)
V <- diag(runif(n,.02,.05))
S1 <- tcrossprod(c(1.1,.4,-.3)) + diag(c(.50,.45,.60))
S2 <- tcrossprod(c(.2,.9,.55)) + diag(c(.35,.40,.50))
covariance <- K_phy[ui,ui]*S1[ti,ti] + K_tip[ui,ui]*S2[ti,ti] + V
long$value <- c(.4,-.2,.1)[ti] + as.numeric(crossprod(chol(covariance),rnorm(n)))

save <- function(data, name, header=TRUE) {
  options_before <- options(digits=17)
  on.exit(options(options_before))
  write.table(data,file.path(out,paste0(name,".tsv")),sep="\t",
              row.names=FALSE,col.names=header,quote=FALSE,na="NA")
}
save(long,"data")
save(K_phy,"K_phy",FALSE)
save(K_tip,"K_tip",FALSE)
save(V,"V",FALSE)

wide <- reshape(long, idvar="unit", timevar="response", direction="wide")
names(wide) <- c("unit",labels)
wide_order <- order(ui,ti)
names(long)[names(long)=="response"] <- label
control <- gllvmTMBcontrol(optimizer="nlminb",n_init=1L,init_jitter=0,
                           integration="laplace",aghq=FALSE,se=TRUE)
kernel_terms <- paste(
  'kernel_latent(unit, K = K_phy, d = 1, name = "phy", unique = TRUE)',
  'kernel_latent(unit, K = K_tip, d = 1, name = "tip", unique = TRUE)', sep=" + ")
long_formula <- as.formula(sprintf("value ~ 0 + %s + %s + meta_V(V = V)",label,kernel_terms))
wide_formula <- as.formula(sprintf("%s(t1,t2,t3) ~ 1 + %s + meta_V(V = V)",wide_helper,kernel_terms))
without_v <- as.formula(sprintf("value ~ 0 + %s + %s",label,kernel_terms))

capture_fit <- function(key, formula, data, cv, expects_v, long_layout, weights=NULL) {
  call <- list(formula,data,known_sigma_eps=0,known_V=cv,unit="unit",cluster="unit",
               family=gaussian(),REML=FALSE,estimator="ml",control=control,silent=TRUE,weights=weights)
  if (long_layout) call[[label]] <- label
  fit <- do.call(gllvmTMB,call)
  stopifnot(fit$tmb_data$use_exact_pair_marginal==1L,
            fit$tmb_data$exact_has_known_V==as.integer(expects_v))
  LL <- suppressWarnings(logLik(fit))
  save(data.frame(loglik=as.numeric(LL),nobs=nobs(fit),dof=attr(LL,"df"),
                  status=fit$fit_health$convergence_status,solver=fit$opt$convergence,
                  hessian=fit$sd_report$pdHess),paste0(key,"-fit"))
  save(model.matrix(fit),paste0(key,"-design"),FALSE)
  if (startsWith(key, "mixed-")) {
    reported <- suppressWarnings(summary(fit))
    stopifnot(!reported$se_status$available, all(is.na(reported$fixef$Std.Err)))
  }
  fixed <- summary(fit$sd_report,"fixed")
  fixed <- fixed[rownames(fixed)=="b_fix",,drop=FALSE]
  save(data.frame(name=fit$X_fix_names,estimate=fixed[,1],se=fixed[,2]),paste0(key,"-coefficients"))
  save(vcov(fit),paste0(key,"-vcov"),FALSE)
  save(data.frame(tier=c("phy","tip"),
                  rank=fit$kernel_levels$rank[match(c("phy","tip"),fit$kernel_levels$name)]),
       paste0(key,"-ranks"))
  for (tier in c("phy","tip")) {
    for (part in c("total","shared","unique")) {
      sigma <- suppressMessages(extract_Sigma(fit,level=tier,part=part))
      save(if (part == "unique") sigma$s else sigma$Sigma,
           paste(key,tier,part,sep="-"),FALSE)
      if (part == "total") save(sigma$R,paste(key,tier,"correlation",sep="-"),FALSE)
    }
  }
  stopifnot(is.null(extract_Sigma(fit,level="unit")))
  prediction <- predict(fit,type="response")
  stopifnot(isTRUE(all.equal(fitted(fit),prediction$est)),
            isTRUE(all.equal(predict(fit,re_form=~0)$est,prediction$est)))
  save(data.frame(unit=as.character(prediction[["unit"]]),response=prediction[[fit$trait_col]],
                  estimate=prediction$est),paste0(key,"-prediction"))
  fresh <- data.frame(unit=c("new2","new1"))
  fresh[[fit$trait_col]] <- c("t3","t2")
  refusal <- tryCatch(predict(fit,newdata=fresh),error=conditionMessage)
  stopifnot(is.character(refusal),grepl("Conditional prediction",refusal,fixed=TRUE))
  fresh$estimate <- predict(fit,newdata=fresh,re_form=~0)$est
  names(fresh)[names(fresh)==fit$trait_col] <- "response"
  save(fresh,paste0(key,"-fresh"))
}
capture_fit("long",long_formula,long,V,TRUE,TRUE)
capture_fit("wide",wide_formula,wide,V[wide_order,wide_order],TRUE,FALSE)
capture_fit("no-v",without_v,long,NULL,FALSE,TRUE)

mixed_terms <- sub("d = 1", "d = 2", kernel_terms, fixed=TRUE)
mixed_long <- as.formula(sprintf("value ~ 0 + %s + %s + meta_V(V = V)",label,mixed_terms))
mixed_wide <- as.formula(sprintf("%s(t1,t2,t3) ~ 1 + %s + meta_V(V = V)",wide_helper,mixed_terms))
capture_fit("mixed-long",mixed_long,long,V,TRUE,TRUE,rep(1,nrow(long)))
capture_fit("mixed-wide",mixed_wide,wide,V[wide_order,wide_order],TRUE,FALSE,rep(1,nrow(wide)))
drop <- 4L
dropped <- long
dropped$value[drop] <- NA_real_
case_weights <- rep(1,nrow(dropped))
case_weights[drop] <- 0
capture_fit("dropped",long_formula,dropped,V[-drop,-drop],TRUE,TRUE,case_weights)

case_weights[drop] <- -Inf
capture_fit("dropped-invalid-weight",long_formula,dropped,V[-drop,-drop],TRUE,TRUE,case_weights)
for (field in c("fit","coefficients","design","prediction")) {
  first <- readLines(file.path(out,paste0("dropped-",field,".tsv")))
  second <- readLines(file.path(out,paste0("dropped-invalid-weight-",field,".tsv")))
  stopifnot(identical(first,second))
}
case_weights[drop] <- 0

refuse <- function(d,f,V,w,long_layout,pattern) {
  call <- list(f,d,known_sigma_eps=0,known_V=V,unit="unit",cluster="unit",
               family=gaussian(),control=control,silent=TRUE,weights=w)
  if (long_layout) call[[label]] <- label
  message <- tryCatch(do.call(gllvmTMB,call),error=conditionMessage)
  stopifnot(is.character(message),grepl(pattern,message,fixed=TRUE))
}
refuse(dropped,long_formula,V,case_weights,TRUE,"known_V must be n_obs x n_obs")
refuse(dropped,long_formula,V[-drop,-drop],rep(1,nrow(dropped)-1),TRUE,"numeric vector")
refuse(wide,mixed_wide,V[wide_order,wide_order],rep(1,nrow(long)),FALSE,"numeric vector")
refuse(wide,mixed_wide,V[wide_order,wide_order],matrix(1,nrow(wide),3),FALSE,"numeric vector")
refuse(wide,mixed_wide,V[wide_order,wide_order],c(1.01,rep(1,nrow(wide)-1)),FALSE,"unit")
refuse(dropped,long_formula,V[-drop,-drop],rep(TRUE,nrow(dropped)),TRUE,"numeric")
refuse(dropped,long_formula,V[-drop,-drop],replace(case_weights,1,Inf),TRUE,"finite")
