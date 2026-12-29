library(gllvmTMB)
opts <- commandArgs(TRUE)
out <- opts[1L]
renamed <- "responses" %in% getNamespaceExports("gllvmTMB") && "--responses" %in% opts
axis <- if (renamed) "response" else "trait"
ctl <- gllvmTMBcontrol(optArgs=list(control=list(rel.tol=1e-8, x.tol=1e-8,
                     eval.max=4000L, iter.max=2500L)))
dir.create(out, showWarnings=FALSE, recursive=TRUE)
{
  seed <- 314L
  set.seed(seed+19L)
  labels <- c("second", "first", "third")
  groups <- sprintf("g%02d",1:52)
  n <- length(groups)
  K <- .72^abs(outer(seq_len(n),seq_len(n),"-"))
  dimnames(K) <- list(groups,groups)
  d <- expand.grid(label=factor(labels, levels=labels),
                   cluster=factor(groups, levels=groups), visit=1:2)
  names(d)[1L] <- axis
  d$unit <- paste0(d$cluster,"-",d$visit)
  fixed <- c(-.3,.55,.15)
  phy <- c(.65,.7,.8) * (matrix(rnorm(3L*n),3) %*% chol(K))
  ordinary <- c(.65,.45,.6) * matrix(rnorm(3L*n),3)
  phy <- phy + c(.9,-.8,.65) %o% as.numeric(t(chol(K)) %*% rnorm(n))
  d$value <- (fixed + phy + ordinary)[cbind(as.integer(d[[axis]]),as.integer(d$cluster))] +
    rnorm(nrow(d),sd=.3)
  form <- as.formula(sprintf("value ~ 0 + %s + phylo_latent(cluster, d=1, vcv=K, unique=TRUE) + indep(0 + %s | cluster)",axis,axis))
  args <- list(form, d, unit="unit", cluster="cluster", control=ctl, silent=TRUE)
  args[[axis]] <- axis
  fit <- suppressWarnings(suppressMessages(do.call(gllvmTMB,args)))

  print(fit$use[c("phylo_rr","phylo_diag","diag_species","rr_B","diag_B")])
  cat("solver",fit$opt$convergence,"pdHess",fit$sd_report$pdHess,"likelihood",as.numeric(logLik(fit)),"\n")
  point <- extract_phylo_signal(fit)

  total_phy <- diag(extract_Sigma(fit,level="phy",part="total",link_residual="none")$Sigma)
  diagonal_phy <- exp(2*fit$opt$par[names(fit$opt$par)=="log_sd_phy_diag"])
  ordinary <- exp(2*fit$opt$par[names(fit$opt$par)=="theta_diag_species"])
  check <- cbind(total=total_phy/(total_phy+ordinary),
                 diagonal=diagonal_phy/(diagonal_phy+ordinary))
  print(check)
  print(fit$fit_health$convergence_status)
  print(fit$fit_health$boundary_params)
  print(fit$opt$message)
  options(digits=17)
  write <- function(x, name) write.table(x,file.path(out,paste0(name,".tsv")),
                                       sep="\t",quote=FALSE,row.names=FALSE,col.names=FALSE)
  write(data.frame(unit=d$unit, response=as.character(d[[axis]]),
                   cluster=as.character(d$cluster), value=d$value),"data")
  write(K,"kernel")
  write(as.numeric(logLik(fit)),"loglik")
  write(check,"shares")
  curve <- profile_phylo_signal(fit, trait_idx=3, n_grid=5, conf_level=.8)
  write(curve,"curve")
  write(attr(curve,"refit_bounds"),"bounds")

  figure <- plot(curve)
  built <- ggplot2::ggplot_build(figure)
  stopifnot(length(built$data) == 6L, nrow(built$data[[6L]]) == nrow(curve))
  write(c(built$data[[1L]]$yintercept, vapply(built$data[2:4], function(layer)
    layer$xintercept, numeric(1L))), "plot-guides")
  write(built$data[[6L]][c("x", "y")], "plot-points")
  stopifnot(all.equal(built$data[[4L]]$xintercept, attr(curve, "refit_bounds")$upper),
            built$data[[4L]]$xintercept > max(curve$profile_value),
            length(ggplot2::ggplot_build(plot(curve, interval = FALSE))$data) == 4L,
            length(ggplot2::ggplot_build(plot(curve, interval = 1))$data) == 4L)
  ggplot2::ggsave(file.path(out, "derived-profile-r.png"), figure, width = 7, height = 4.5)

  other <- curve
  other$target <- "phylo_signal:second"
  other$estimate <- 0.5
  other$profile_value <- 0.3 + curve$profile_value / 2
  pair <- rbind(curve, other)
  attr(pair, "refit_bounds") <- rbind(attr(curve, "refit_bounds"),
    data.frame(target = "phylo_signal:second", lower = 0.24, upper = NA_real_))
  layers <- ggplot2::ggplot_build(plot(pair))
  panel_names <- layers$layout$layout$target
  stopifnot(identical(as.character(panel_names), c("phylo_signal:second", "phylo_signal:third")))
  write(data.frame(target = panel_names[as.integer(layers$data[[3L]]$PANEL)],
                   value = layers$data[[3L]]$xintercept), "panel-lower")
  write(data.frame(target = panel_names[as.integer(layers$data[[4L]]$PANEL)],
                   value = layers$data[[4L]]$xintercept), "panel-upper")
  mle <- fit$opt$par
  pn <- which(names(mle)=="log_sd_phy_diag")[3L]
  nn <- which(names(mle)=="theta_diag_species")[3L]
  free <- seq_along(mle)[-pn]
  objective <- function(value) {
    full <- function(beta) {
      par <- mle
      par[free] <- beta
      par[pn] <- par[nn] + qlogis(value)/2
      par
    }
    result <- nlminb(mle[free],
        function(beta) fit$tmb_obj$fn(full(beta)),
        function(beta) {
          grad <- fit$tmb_obj$gr(full(beta))
          grad[nn] <- grad[nn] + grad[pn]
          grad[free]
        }, control=list(rel.tol=1e-10,eval.max=1000L,iter.max=500L))
    stopifnot(is.finite(result$objective))
    result$objective
  }
  write(vapply(curve$profile_value,objective,0.0),"exact")
  polish <- gllvmTMBcontrol(optArgs=list(control=list(rel.tol=1e-12, x.tol=1e-11,
                            eval.max=4000L, iter.max=2500L)))
  polished <- suppressMessages(suppressWarnings(do.call(gllvmTMB, modifyList(args,list(control=polish)))))
  stopifnot(polished$opt$convergence == 0L)
  write(as.numeric(suppressWarnings(logLik(polished))),"polished-loglik")


  attached <- extract_phylo_signal(fit,ci=TRUE,method="profile",conf_level=.8)
  print(attached)
  stopifnot(nrow(check)==3L, all(is.finite(check)),
            max(abs(check[,"total"]-point$H2))<1e-8,
            fit$opt$convergence == 0L, isTRUE(fit$sd_report$pdHess),
            0.05 < check["third","diagonal"], check["third","diagonal"] < 0.95,
            abs(check["third","total"] - check["third","diagonal"]) > 0.2,
            identical(fit$fit_health$convergence_status,"converged"),
            attached$H2[1] > attached$H2_upper[1])
}
