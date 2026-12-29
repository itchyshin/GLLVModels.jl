# Seeded simulation and rank-residual oracle for the known-SD Gaussian unit fit.
library(gllvmTMB)
args <- commandArgs(TRUE)
if (length(args) != 2L) stop("Usage: known_scale_gaussian_dep_simulation.R INPUT.csv OUTPUT")
wide <- read.csv(args[[1]])
out <- args[[2]]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
helper <- if ("responses" %in% getNamespaceExports("gllvmTMB")) "responses" else "traits"
label <- if (helper=="responses") "response" else "trait"
names(wide)[names(wide)=="id"] <- "unit"
labels <- letters[1:4]
long <- do.call(rbind, lapply(labels,function(x) {
  data <- data.frame(unit=wide$unit,value=wide[[x]])
  data[[label]] <- x
  data
}))
long <- long[rev(seq_len(nrow(long))),]
sd <- .30
control <- gllvmTMBcontrol(optimizer="optim",
                           optArgs=list(method="BFGS",control=list(reltol=1e-13)))
w <- gllvmTMB(as.formula(sprintf("%s(a,b,c,d) ~ 1 + dep(1 | unit)",helper)),
               wide,unit="unit",known_sigma_eps=sd,control=control)
fl <- as.formula(sprintf("value ~ 0 + %s + dep(0 + %s | unit)",label,label))
request <- list(fl,long,unit="unit",known_sigma_eps=sd,control=control)
request[[label]] <- label
l <- do.call(gllvmTMB,request)
emit <- function(value, key, header=FALSE) {
  write.table(value, file.path(out, paste0(key,".tsv")), sep="\t", row.names=FALSE,
              col.names=header, quote=FALSE, na="NA")
}
for (layout in c("wide","long")) {
  fit <- if (layout=="wide") w else l
  signs <- sign(diag(fit$report$Lambda_B))
  emit(t(signs),paste0(layout,"-signs"))
  fixed <- predict(fit,re_form=~0)$est
  conditional <- predict(fit)$est
  B <- extract_Sigma(fit,level="unit")$Sigma
  L <- t(chol(B)) %*% diag(signs)
  traits <- fit$tmb_data$trait_id + 1L
  units <- fit$tmb_data$site_id + 1L
  p <- nrow(L)
  n <- fit$tmb_data$n_sites
  for (flag in c(TRUE,FALSE)) {
    tag <- paste0(layout,if(flag) "-conditional" else "-marginal")
    set.seed(17)
    hold <- .Random.seed
    simulations <- simulate(fit,nsim=7,seed=31,condition_on_RE=flag)
    stopifnot(identical(.Random.seed,hold), identical(dim(simulations),c(256L,7L)))
    set.seed(31)
    expected <- replicate(7, {
      eta <- if (flag) conditional else {
        modes <- L %*% matrix(rnorm(p*n),p,n)
        fixed + modes[cbind(traits,units)]
      }
      eta + rnorm(length(eta),sd=sd)
    })
    stopifnot(max(abs(simulations-expected)) < 1e-12)
    emit(simulations,paste0(tag,"-draws"))
    for (select in c(FALSE,TRUE)) {
      options <- list(fit,type="simulation_rank",scale=if(select) "uniform" else "normal",
                      seed=31,condition_on_RE=flag,ndraws=7.0)
      if (select) options$trait <- "b"
      rows <- do.call(residuals,options)
      set.seed(32)
      sample <- simulations[rows$.row,,drop=FALSE]
      u <- (rowSums(sample<rows$observed) +
            runif(nrow(rows),0,1+rowSums(sample==rows$observed)))/8
      stopifnot(max(abs(rows$u-u)) < 1e-15)
      emit(rows,paste0(tag,if(select) "-selected" else "-rank"),TRUE)
    }
  }
  cases <- data.frame(unit=c(wide$unit[4],max(wide$unit)+1L,wide$unit[2]), label=c("d","b","a"))
  names(cases)[2] <- fit$trait_col
  fresh <- simulate(fit,nsim=2,seed=31,newdata=cases)
  stopifnot(identical(fresh,simulate(fit,nsim=2,seed=31,newdata=cases,condition_on_RE=TRUE)))
  set.seed(31)
  mean <- predict(fit,newdata=cases)$est
  stopifnot(max(abs(fresh - replicate(2,mean+rnorm(length(mean),sd=sd))))<1e-12)
  emit(fresh,paste0(layout,"-fresh"))
  cases[[2]][2] <- NA_character_
  with_missing <- suppressWarnings(simulate(fit,nsim=2,seed=31,newdata=cases))
  stopifnot(all(is.na(with_missing[2,])), all(with_missing[c(1,3),]==fresh[c(1,3),]))
  emit(with_missing,paste0(layout,"-fresh-missing"))
  negative <- residuals(fit,type="simulation_rank",nsim=4,seed=-0.5,scale="uniform")
  emit(negative,paste0(layout,"-negative-seed"),TRUE)
}
reversed <- wide[rev(seq_len(nrow(wide))),]
wr <- gllvmTMB(as.formula(sprintf("%s(a,b,c,d) ~ 1 + dep(1 | unit)",helper)),
               reversed,unit="unit",known_sigma_eps=sd,control=control)
emit(t(sign(diag(wr$report$Lambda_B))),"wide-reversed-signs")
emit(simulate(wr,nsim=3,seed=31),"wide-reversed-marginal")

declared <- wide
declared$unit <- factor(declared$unit,levels=rev(as.character(declared$unit)))
wf <- gllvmTMB(as.formula(sprintf("%s(a,b,c,d) ~ 1 + dep(1 | unit)",helper)),
               declared,unit="unit",known_sigma_eps=sd,control=control)
units <- rev(wide$unit)
observed_order <- units[wf$tmb_data$site_id+1L]
stopifnot(identical(as.character(observed_order),as.character(wf$data$unit)))
emit(t(sign(diag(wf$report$Lambda_B))),"wide-declared-signs")
emit(simulate(wf,nsim=3,seed=31),"wide-declared-marginal")
