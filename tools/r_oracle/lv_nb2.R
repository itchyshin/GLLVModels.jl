# Rscript --vanilla lv_nb2.R nb2-latent-predictor.csv output-dir
library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[2L]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
wide <- read.csv(args[1L])
n <- nrow(wide)
modern <- "responses" %in% getNamespaceExports("gllvmTMB")
helper <- if (modern) "responses" else "traits"
label <- if (modern) "response" else "trait"
long <- data.frame(unit=rep(wide$unit,4L), label=rep(c("a","b","c","d"),each=n),
                   x=rep(wide$x,4L), value=c(wide$a,wide$b,wide$c,wide$d))
names(long)[2L] <- label
long <- long[rev(seq_len(nrow(long))),,drop=FALSE]

for (case in c("default","explicit","shared")) {
  unique_arg <- switch(case, default="", explicit=",unique=TRUE", shared=",unique=FALSE")
  for (layout in c("wide","long")) {
    formula <- if (layout == "wide") {
      as.formula(sprintf("%s(c,a,d,b) ~ 1 + latent(1|unit,d=1,lv=~x%s)",helper,unique_arg))
    } else {
      as.formula(sprintf("value ~ 0 + %s + latent(0+%s|unit,d=1,lv=~x%s)",label,label,unique_arg))
    }
    spec <- list(formula, if (layout == "wide") wide else long, unit="unit",
                 family=nbinom2(), silent=TRUE,
                 control=gllvmTMBcontrol(n_init=1L,init_jitter=0,se=TRUE))
    if (layout == "long") spec[[label]] <- label
    fit <- suppressMessages(suppressWarnings(do.call(gllvmTMB,spec)))
    stopifnot(fit$opt$convergence == 0L, nrow(fit$fit_health$boundary_params) == 0L)
    save <- function(x, name) {
      file <- file.path(out, paste(case,layout,paste0(name,".tsv"),sep="-"))
      write.table(x,file,sep="\t",quote=FALSE,row.names=FALSE,na="NA")
    }
    save(data.frame(loglik=as.numeric(logLik(fit)),count=nobs(fit)),"fit")
    loadings <- getLoadings(fit)
    diagonal <- if (case=="shared") rep(0,nrow(loadings)) else as.numeric(fit$report$sd_B)
    save(data.frame(response=rownames(loadings), beta=gllvmTMB:::.gllvmTMB_b_fix_values(fit),
                    loading=loadings[,1], sd=diagonal, size=fit$report$phi_nbinom2, alpha=fit$report$alpha_lv_B[1,1]),"parameters")
    save(extract_lv_effects(fit),"axis")
    save(extract_lv_effects(fit,type="trait_effect",conf.level=.90),"effects")
    for (component in c("mean","innovation","total")) {
      score <- extract_ordination(fit,component=component)$scores
      save(data.frame(unit=rownames(score),score),component)
    }
    for (scale in c("link","response")) {
      for (mode in c("conditional","fixed")) {
        form <- if (mode == "conditional") NULL else ~0
        tab <- predict(fit, type=scale,re_form=form)
        save(data.frame(unit=tab$unit,response=tab[[fit$trait_col]],est=tab$est),
             paste(scale,mode,sep="-"))
      }
    }
    tab <- predict(fit)
    stopifnot(identical(tab$est,predict(fit,type="link")$est))
    same <- fitted(fit)
    stopifnot(isTRUE(all.equal(as.numeric(same),as.numeric(predict(fit,type="response")$est))))
    save(data.frame(unit=tab$unit,response=tab[[fit$trait_col]],est=as.numeric(same)),"fitted")
    if (layout == "long") {
      grid <- long[long$unit %in% c("u001","u002"),,drop=FALSE]
      grid$unit[grid$unit=="u002"] <- "unseen"
      grid$x <- grid$x + 3
      tab <- suppressMessages(predict(fit,newdata=grid,type="response"))
      save(data.frame(unit=tab$unit,response=tab[[fit$trait_col]],est=tab$est),"fresh")
    }
    for (mode in c("auto","none")) {
      S <- suppressMessages(extract_Sigma(fit,link_residual=mode))$Sigma
      save(data.frame(response=rownames(S),S,check.names=FALSE),paste0("sigma-",mode))
    }
    V <- VP(fit)
    save(data.frame(response=rownames(V),V,check.names=FALSE),"vp")
    if (case=="default" && layout=="long") {
      spec$control <- gllvmTMBcontrol(n_init=1L,init_jitter=0,se=FALSE)
      p <- extract_lv_effects(suppressMessages(suppressWarnings(do.call(gllvmTMB,spec))))
      stopifnot(all(is.na(p$std.error)),all(is.na(p$lower)),all(is.na(p$upper)))
      save(p,"no-se")
    }
  }
}
