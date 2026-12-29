# Pass the matched Gaussian CSV and a prefix for the two output TSVs.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
options(digits=17)
args <- commandArgs(TRUE)
wide <- read.csv(args[1L])
key <- if ("responses" %in% getNamespaceExports("gllvmTMB")) "response" else "trait"
labs <- c("a","b","c")
long <- data.frame(id=rep(wide$id,3), value=as.vector(as.matrix(wide[labs])),
                   x=rep((wide$id-mean(wide$id))/10,3))
long[[key]] <- factor(rep(labs, each=nrow(wide)),levels=labs)
long$value[long$id==4L & long[[key]]=="b"] <- NA_real_
long <- long[rev(seq_len(nrow(long))),]
formula <- as.formula(sprintf("value ~ 0 + %s + x + latent(0 + %s | id,d=1,unique=FALSE)",key,key))
for (policy in c("include","drop")) {
  options <- setNames(list(key), key)
  model <- do.call(gllvmTMB,c(list(formula,data=long,unit="id",missing=miss_control(response=policy)),options))
  point <- predict(model)
  fixed <- predict(model, re_form=~0)
  ff <- fitted(model)
  print(c(policy=policy, status=model$convergence_status,n=nobs(model),rows=nrow(point),fitted=length(ff)))
  expected <- if (policy == "include") long else long[!is.na(long$value), ]
  stopifnot(nobs(model) == 179L, nrow(point) == nrow(expected),
            identical(as.character(point$id), as.character(expected$id)),
            identical(as.character(point[[key]]), as.character(expected[[key]])),
            identical(point$id, fixed$id), identical(point[[key]], fixed[[key]]),
            isTRUE(all.equal(ff, point$est)), all(is.finite(point$est)))
  print(head(data.frame(id=point$id,label=point[[key]],point=point$est,fixed=fixed$est)))
  print(point[point$id==4 & point[[key]]=="b",])
  write.table(data.frame(id=point$id,response=point[[key]],conditional=point$est,fixed=fixed$est),
    paste0(args[2L],"-",policy,".tsv"),sep="\t",row.names=FALSE,quote=FALSE)
}
