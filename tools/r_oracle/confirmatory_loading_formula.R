# Confirmatory Gaussian formula and loading profile reference.
library(gllvmTMB)
args <- commandArgs(TRUE)
stopifnot(length(args)==2L)
wide <- read.csv(args[1])
out <- args[2]
dir.create(out,recursive=TRUE,showWarnings=FALSE)
labels <- c("a","b","c")
wide[labels] <- lapply(wide[labels],function(v)v-mean(v))
helper <- if ("responses" %in% getNamespaceExports("gllvmTMB")) "responses" else "traits"
label <- if (helper=="responses") "response" else "trait"
long <- stack(wide[labels])
names(long)[names(long)=="ind"] <- label
long$id <- rep(wide$id,3)
long <- long[rev(seq_len(nrow(long))),]
M <- matrix(c(.65,NA_real_,NA_real_),ncol=1L,dimnames=list(labels,"LV1"))
control <- gllvmTMBcontrol(optimizer="optim",
                           optArgs=list(method="BFGS",control=list(reltol=1e-13)))
write_tsv <- function(value,key,header=TRUE) {
  write.table(value,file.path(out,paste0(key,".tsv")),sep="\t",row.names=FALSE,
              col.names=header,quote=FALSE,na="NA")
}
for (layout in c("wide","long")) {
  f <- if (layout=="wide") as.formula(sprintf("%s(a,b,c) ~ 0 + latent(1 | id,d=1,unique=FALSE)",helper)) else
    as.formula(sprintf("values ~ 0 + latent(0 + %s | id,d=1,unique=FALSE)",label))
  request <- list(f,if (layout=="wide") wide else long, unit="id",lambda_constraint=list(unit=M),
                  control=control)
  if (layout=="long") request[[label]] <- label
  fit <- do.call(gllvmTMB,request)
  stopifnot(fit$opt$convergence==0L)
  stopifnot(length(fit$X_fix_names)==0L)
  bad <- matrix(c(.65,NA_real_,NA_real_,.5,NA_real_,NA_real_),3,2)
  wrong <- if (layout=="wide") as.formula(sprintf("%s(a,b,c) ~ 0 + latent(1 | id,d=2,unique=FALSE)",helper)) else
    as.formula(sprintf("values ~ 0 + latent(0 + %s | id,d=2,unique=FALSE)",label))
  wrong_request <- request
  wrong_request[[1L]] <- wrong
  wrong_request$lambda_constraint <- list(unit=bad)
  refusal <- tryCatch(do.call(gllvmTMB,wrong_request),error=conditionMessage)
  stopifnot(is.character(refusal),grepl("strict upper",refusal,fixed=TRUE))

  write_tsv(t(c(logLik(fit),as.numeric(fit$report$Lambda_B))),paste0(layout,"-fit"),FALSE)
  err <- tryCatch(loading_profile(fit,entries=cbind(1,1),n_grid=5),error=conditionMessage)
  stopifnot(is.character(err),grepl("fixed loading",err,fixed=TRUE))
  for (mode in c("narrow","both")) {
    entries <- if (mode=="narrow") cbind(2,1) else cbind(c(2,3),1)
    profile <- loading_profile(fit,entries=entries,n_grid=if(mode=="narrow") 5 else 7,
                               grid_extent=if(mode=="narrow") 2 else 6,conf_level=.9)
    stopifnot(all(profile$converged))
    key <- paste(layout,mode,sep="-")
    write_tsv(profile,key)
    bounds <- getFromNamespace(".invert_profile_loadings","gllvmTMB")(profile)
    write_tsv(bounds,paste0(key,"-bounds"))
    plot <- plot(profile)
    built <- ggplot2::ggplot_build(plot)
    for (i in seq_along(built$data)) {
      layer <- built$data[[i]]
      if (nrow(layer)==0L) next
      keep <- intersect(c("x","y","xintercept","yintercept","PANEL"),names(layer))
      write_tsv(layer[keep],paste0(key,"-layer-",i))
    }
    ggplot2::ggsave(file.path(out,paste0(key,".pdf")),plot,width=9,height=4)
  }
}
