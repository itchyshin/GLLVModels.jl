# Exact Gaussian paired-kernel reference for retained missing responses.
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
V <- diag(runif(n,.02,.05)) + .005*.35^abs(outer(seq_len(n),seq_len(n),"-"))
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
control <- gllvmTMBcontrol(optimizer="nlminb",n_init=3L,
                           integration="laplace",aghq=FALSE,se=TRUE)
kernel_terms <- paste(
  'kernel_latent(unit, K = K_phy, d = 1, name = "phy", unique = TRUE)',
  'kernel_latent(unit, K = K_tip, d = 1, name = "tip", unique = TRUE)', sep=" + ")
long_formula <- as.formula(sprintf("value ~ 0 + %s + %s + meta_V(V = V)",label,kernel_terms))
wide_formula <- as.formula(sprintf("%s(t1,t2,t3) ~ 1 + %s + meta_V(V = V)",wide_helper,kernel_terms))
single_long <- long
single_long$value[4] <- NA_real_
single_wide <- wide
single_wide$t1[4] <- NA_real_
long$value[long$unit == "u04"] <- NA_real_
wide[wide$unit == "u04", labels] <- NA_real_
run <- function(formula, data, V, long_layout, policy, weights) {
  args <- list(formula,data=data,known_V=V,known_sigma_eps=0,unit="unit",
               cluster="unit", missing=miss_control(response=policy),
               control=control, silent=TRUE, weights=weights)
  if (long_layout) args[[label]] <- label
  suppressWarnings(do.call(gllvmTMB,args))
}
record <- function(key, fit) {
  pred <- predict(fit,type="response")
  frame <- model.frame(fit)
  mat <- model.matrix(fit)
  save(data.frame(unit=pred$unit, response=pred[[fit$trait_col]],estimate=pred$est),
       paste0(key,"-prediction"))
  save(data.frame(ll=as.numeric(suppressWarnings(logLik(fit))),nobs=nobs(fit),
       nmat=nrow(mat), nframe=nrow(frame), fitted=length(fitted(fit)),
       dof=attr(suppressWarnings(logLik(fit)),"df")),
       paste0(key,"-fit"))
  save(mat,paste0(key,"-design"),FALSE)
  if (fit$trait_col %in% names(frame)) names(frame)[names(frame)==fit$trait_col] <- "response"
  save(frame,paste0(key,"-frame"))
  for (tier in c("phy", "tip")) {
    save(suppressMessages(extract_Sigma(fit, level=tier))$Sigma,
         paste(key,tier,"sigma",sep="-"), FALSE)
  }
}
keep <- which(!is.na(long$value))
long_seed <- .Random.seed
long_fit <- run(long_formula,long,V,TRUE,"include",rep(1,nrow(long)))
wide_seed <- .Random.seed
wide_fit <- run(wide_formula,wide,V[wide_order,wide_order],FALSE,"include",rep(1,nrow(wide)))
drop_fit <- run(long_formula,long,V[keep,keep],TRUE,"drop",ifelse(seq_len(n) %in% keep,1,0))
record("long",long_fit); record("wide",wide_fit); record("drop",drop_fit)
stopifnot(nobs(long_fit)==69L,nobs(wide_fit)==69L,nobs(drop_fit)==69L)
stopifnot(length(fitted(long_fit))==72L,length(fitted(wide_fit))==72L,length(fitted(drop_fit))==69L)
stopifnot(abs(as.numeric(suppressWarnings(logLik(long_fit)-logLik(wide_fit)))) < 1e-7)
stopifnot(abs(as.numeric(suppressWarnings(logLik(long_fit)-logLik(drop_fit)))) < 1e-7)


for (entry in list(list("single-long", long_formula, single_long, V, TRUE),
                   list("single-wide", wide_formula, single_wide, V[wide_order, wide_order], FALSE))) {
  fit <- run(entry[[2]], entry[[3]], entry[[4]], entry[[5]], "include", rep(1,nrow(entry[[3]])))
  stopifnot(nobs(fit)==71L, length(fitted(fit))==72L)
  record(entry[[1]], fit)
}
refuse <- function(data, covariance, weights, message_pattern) {
  message <- tryCatch(run(long_formula,data,covariance,TRUE,"include",weights), error=conditionMessage)
  stopifnot(is.character(message), grepl(message_pattern,message,fixed=TRUE))
}
unit_weights <- rep(1,n)
refuse(long,V[keep,keep],unit_weights,"known_V must be n_obs x n_obs")
refuse(long,V,replace(unit_weights,4,0),"unit weights")
invalid_V <- V
invalid_V[4,4] <- -1
refuse(long,invalid_V,unit_weights,"positive semidefinite")

no_V <- as.formula(sprintf("value ~ 0 + %s + %s",label,kernel_terms))
no_V_fit <- run(no_V,single_long,NULL,TRUE,"include",unit_weights)
stopifnot(nobs(no_V_fit)==71L,length(fitted(no_V_fit))==72L)
record("no-V", no_V_fit)

for (entry in list(list(long_formula, long, TRUE, V),
                   list(wide_formula, wide, FALSE, V[wide_order,wide_order]))) {
  data <- entry[[2]]
  if (entry[[3]]) data$value[data[[label]] == "t3"] <- NA_real_
  else data$t3 <- NA_real_
  result <- tryCatch(run(entry[[1]],data,entry[[4]],entry[[3]],"include",rep(1,nrow(data))),
                     error=conditionMessage)
  stopifnot(is.character(result), grepl("Supply observed data for every",result,fixed=TRUE))
}

.Random.seed <- long_seed
masked_long <- run(long_formula,long,V,TRUE,"include",replace(unit_weights,4,Inf))
.Random.seed <- wide_seed
masked_wide <- run(wide_formula,wide,V[wide_order,wide_order],FALSE,"include",
                   replace(rep(1,nrow(wide)),4,Inf))
stopifnot(identical(fitted(masked_long),fitted(long_fit)),
          identical(fitted(masked_wide),fitted(wide_fit)))
invalid_wide <- tryCatch(run(wide_formula,single_wide,V[wide_order,wide_order],FALSE,"include",
                             replace(rep(1,nrow(wide)),4,Inf)), error=conditionMessage)
stopifnot(is.character(invalid_wide))

for (entry in list(list(long_formula, long, TRUE, V, long[[label]] != "t3"),
                   list(wide_formula, wide, FALSE, V[wide_order,wide_order], ti[wide_order] != 3))) {
  data <- entry[[2]]
  if (entry[[3]]) data$value[data[[label]] == "t3"] <- NA_real_
  else data$t3 <- NA_real_
  keep_levels <- entry[[5]]
  result <- tryCatch(run(entry[[1]],data,entry[[4]][keep_levels,keep_levels],entry[[3]],
                         "drop",rep(1,nrow(data))), error=conditionMessage)
  stopifnot(is.character(result))
}

K_phy <- diag(length(units))
K_tip <- K_phy
K_tip[4,4] <- 2
dimnames(K_phy) <- dimnames(K_tip) <- list(units,units)
refuse(long,V,unit_weights,"distinct")
partial <- single_long
partial$value[partial[[label]] == "t1" & partial$unit != "u01"] <- NA_real_
refuse(partial,V,unit_weights,"distinct")
