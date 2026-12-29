# Run with an exact native R library. Pass input CSV and output prefix.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
options(digits=17)
args <- commandArgs(TRUE)
wide <- read.csv(args[1L])
key <- if ("responses" %in% getNamespaceExports("gllvmTMB")) "response" else "trait"
labs <- c("a","b","c")
long <- data.frame(id=rep(wide$id,3),value=as.vector(as.matrix(wide[labs])),
                   x=rep((wide$id-mean(wide$id))/10,3))
long[[key]] <- factor(rep(labs,each=nrow(wide)),levels=labs)
long$value[long$id==4L | (long$id==7L & long[[key]]=="b")] <- NA_real_
long <- long[rev(seq_len(nrow(long))),]
for (rank in 0:1) for (policy in c("include","drop")) {
  rhs <- if (rank==0) "" else sprintf("+ latent(0 + %s | id,d=1,unique=FALSE)",key)
  formula <- as.formula(sprintf("value ~ 0 + %s + x %s",key,rhs))
  options <- setNames(list(key), key)
  model <- do.call(gllvmTMB,c(list(formula,data=long,unit="id",missing=miss_control(response=policy)),options))
  point <- predict(model)
  fixed <- predict(model,re_form=~0)
  expected <- if (policy=="include") long else long[!is.na(long$value),]
  stopifnot(nrow(point)==nrow(expected),nobs(model)==176L,
            identical(as.character(point$id),as.character(expected$id)),
            identical(as.character(point[[key]]),as.character(expected[[key]])),
            isTRUE(all.equal(fitted(model),point$est)))
  zero <- as.integer(point$id)==4L
  stopifnot(sum(zero)==if(policy=="include") 3L else 0L,
            all(abs(point$est[zero]-fixed$est[zero])<1e-10))
  if (rank==0) stopifnot(max(abs(point$est-fixed$est))<1e-10)
  with_se <- predict(model, se.fit = TRUE)
  fixed_se <- predict(model, re_form = ~0, se.fit = TRUE)
  ff <- fitted(model, se.fit = TRUE)
  X <- as.matrix(model$X_fix)
  fixed_idx <- which(names(model$sd_report$par.fixed) == "b_fix")
  stopifnot(length(fixed_idx) == ncol(X))
  V <- model$sd_report$cov.fixed[fixed_idx, fixed_idx, drop = FALSE]
  expected_se <- vapply(seq_len(nrow(X)), function(i) {
    sqrt(drop(X[i, , drop = FALSE] %*% V %*% X[i, ]))
  }, numeric(1L))
  stopifnot(identical(with_se$se.fit,fixed_se$se.fit),
            identical(with_se$se.fit,attr(ff,"se.fit")),
            isTRUE(attr(with_se,"se.fit.conditional")),
            isTRUE(all.equal(with_se$est,point$est)),
            isTRUE(all.equal(fixed_se$est,fixed$est)),
            max(abs(with_se$se.fit-expected_se)) < 1e-12)
  if (policy == "include") {
    fresh <- data.frame(id=c(7L,4L,997L),x=c(.125,.25,-.1))
    fresh[[key]] <- c("b","c","a")
    for (random in list(~.,~0)) {
      refusal <- tryCatch(predict(model,newdata=fresh,re_form=random,se.fit=TRUE), error=identity)
      stopifnot(inherits(refusal,"gllvmTMB_predict_se_newdata_unsupported"))
    }
  }
  cat(rank,policy,nobs(model),nrow(point),sum(zero),as.character(model$convergence_status),"\n")
  write.table(data.frame(id=point$id,response=point[[key]],conditional=point$est,
                         fixed=fixed$est,se=with_se$se.fit),
    paste0(args[2L],"-",rank,"-",policy,".tsv"),sep="\t",row.names=FALSE,quote=FALSE)
}
