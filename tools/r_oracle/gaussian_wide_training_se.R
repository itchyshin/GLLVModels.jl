# Pass the matched Gaussian CSV and an output prefix.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
options(digits=17)
args <- commandArgs(TRUE)
wide <- read.csv(args[[1]])
wide <- wide[rev(seq_len(nrow(wide))),]
wide[wide$id==4L,c("a","b","c")] <- NA_real_
wide[wide$id==7L,"b"] <- NA_real_
verb <- if ("responses" %in% getNamespaceExports("gllvmTMB")) "responses" else "traits"
for (rank in 0:1) for (policy in c("include","drop")) {
  rhs <- if (rank==0L) "" else " + latent(1 | id, d=1, unique=FALSE)"
  form <- as.formula(paste0(verb,"(a,b,c) ~ 1",rhs))
  model <- gllvmTMB(form,wide,unit="id",missing=miss_control(response=policy))
  out <- predict(model,se.fit=TRUE)
  pop <- predict(model,se.fit=TRUE,re_form=~0)
  ff <- fitted(model,se.fit=TRUE)
  keys <- data.frame(id=rep(wide$id,each=3L),trait=rep(c("a","b","c"),nrow(wide)))
  if (policy=="drop") keys <- keys[!is.na(as.vector(t(wide[c("a","b","c")]))),]
  stopifnot(nobs(model)==176L, model$convergence_status=="converged",
            identical(names(out),c("id","trait","est","se.fit")),
            identical(as.character(out$id),as.character(keys$id)),
            identical(as.character(out$trait),keys$trait),
            identical(out$se.fit,pop$se.fit),identical(attr(ff,"se.fit"),out$se.fit),
            isTRUE(all.equal(as.numeric(ff),out$est)))
  zero <- as.character(out$id)=="4"
  stopifnot(sum(zero)==if(policy=="include") 3L else 0L,
            all(abs(out$est[zero]-pop$est[zero])<1e-10))
  block <- which(names(model$sd_report$par.fixed)=="b_fix")
  X <- as.matrix(model$X_fix)
  stopifnot(ncol(X)==length(block))
  covariance <- model$sd_report$cov.fixed[block,block,drop=FALSE]
  expected_se <- vapply(seq_len(nrow(X)), function(i) {
     sqrt(drop(X[i,,drop=FALSE] %*% covariance %*% X[i,]))
  }, numeric(1))
  stopifnot(max(abs(out$se.fit-expected_se))<1e-12)
  fresh <- data.frame(id=c(7L,997L),trait=c("b","a"))
  refusal <- tryCatch(predict(model,newdata=fresh,se.fit=TRUE),error=identity)
  stopifnot(inherits(refusal,"gllvmTMB_predict_se_newdata_unsupported"))
  cat(rank,policy,nobs(model),nrow(out),paste(names(out),collapse=","),model$convergence_status,"\n")
  write.table(data.frame(id=out$id,response=out$trait,conditional=out$est,fixed=pop$est,se=out$se.fit),
    paste0(args[[2]],"-",rank,"-",policy,".tsv"),sep="\t",quote=FALSE,row.names=FALSE)
}
