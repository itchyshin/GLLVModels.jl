# Pass output directory, Julia project, Julia checkout and Julia bin.
# Add --responses for the local R naming candidate. Pass --kernel and an output directory
# to generate the fixed-parameter sampler fixture. Pass --native and the root
# output directory to compare native TMB on the RDS fixtures saved in pin/.
args <- commandArgs(TRUE)
stopifnot(as.character(getRversion()) == "4.5.3")
RNGkind("Mersenne-Twister", "Inversion", "Rejection")
if (identical(args[[1L]], "--kernel")) {
  out <- args[[2L]]
  shapes <- c(0, .001, .03, .2, .65, .99, 1, 1.0000000000000002, 1.01, 2, 4, 12, 40, 1e6)
  parameters <- expand.grid(a=shapes, b=shapes)
  parameters <- parameters[rep(seq_len(nrow(parameters)), 64L),]
  for (seed in c(-7L, 0L, 13L, 104L, 30001L)) {
    set.seed(seed)
    draws <- rbeta(nrow(parameters), parameters$a, parameters$b)
    writeLines(sprintf("%.17g\t%.17g\t%.17g", parameters$a, parameters$b, draws),
               file.path(out, paste0("beta-kernel-", seed, ".tsv")))
    writeLines(sprintf("%.17g", runif(32L)),
               file.path(out, paste0("beta-kernel-after-", seed, ".txt")))
  }
  quit(save="no")
}
library(gllvmTMB)
if (identical(args[[1L]], "--native")) {
  out <- args[[2L]]
  for (variant in c("complete","masked")) {
    tag <- paste0("beta-", variant)
    data <- readRDS(file.path(out,"pin",paste0(tag,"-input.rds")))
    fit <- gllvmTMB(traits(r1,r2,r3,r4) ~ 1 + latent(1 | unit,d=1,unique=FALSE),
                    data, unit="unit", family=Beta(),
                    control=gllvmTMBcontrol(integration="laplace",se=FALSE),
                    missing=miss_control(response="include"))
    stopifnot(inherits(fit,"gllvmTMB_multi"), fit$opt$convergence == 0L)
    writeLines(sprintf("%.17g\t%d", as.numeric(logLik(fit)), nobs(fit)),
               file.path(out,paste0(tag,"-native.tsv")))
  }
  quit(save="no")
}
out <- args[[1L]]
options(gllvmTMB.julia_project = args[[2L]], gllvmTMB.GLLVModels.jl.path = args[[3L]],
        gllvmTMB.julia_home = args[[4L]])
wide <- if ("--responses" %in% args) "responses" else "traits"
formula <- as.formula(sprintf("%s(r1,r2,r3,r4) ~ 1 + latent(1 | unit,d=1,unique=FALSE)", wide))
write_fixture <- function(data, name) {
  write.table(data, file.path(out,paste0(name,".tsv")),sep="\t",
              row.names=FALSE,col.names=FALSE,quote=FALSE)
}

set.seed(19206L)
n <- 180L
precision <- c(2.2, 5, 8, 12)
mean <- plogis(c(.3, -.4, .8, -.2) + c(.75, -.76, .83, .81) %o% rnorm(n))
measurements <- matrix(rbeta(n * length(precision), mean * precision, (1 - mean) * precision),
                       nrow = length(precision))
complete <- data.frame(unit = sprintf("u%03d", seq_len(n)),
                       setNames(as.data.frame(t(measurements)), paste0("r", seq_along(precision))))
for (variant in c("complete", "masked")) {
  tag <- paste0("beta-", variant)
  data <- complete
  if (variant == "masked") {
    data$r1[3L] <- data$r4[57L] <- NA_real_
    data[9L,-1L] <- NA_real_
  }
  y <- t(as.matrix(data[,-1L]))
  dimnames(y) <- list(names(data)[-1L],data$unit)
  mask <- !is.na(y)
  fit <- gllvmTMB(formula, data, unit="unit", engine="julia", family=Beta(),
                  missing=miss_control(response="include"))
  mu <- fitted(fit)
  dispersion <- fit$dispersion_engine
  stopifnot(inherits(fit,"gllvmTMB_julia"), nobs(fit)==sum(mask),
            identical(dimnames(mu),dimnames(y)), all(is.finite(mu)),
            length(dispersion)==nrow(mu), all(dispersion>1 & dispersion<30),
            length(unique(dispersion))>1L)
  # Keep round-trip precision for Julia and the original binary values for R.
  rows <- sprintf("%s\t%.17g\t%.17g\t%.17g\t%.17g", data$unit,
                  data$r1, data$r2, data$r3, data$r4)
  writeLines(rows, file.path(out, paste0(tag, "-input.tsv")))
  saveRDS(data, file.path(out, paste0(tag, "-input.rds")))
  write_fixture(mu,paste0(tag,"-means"))
  eta <- predict(fit)
  stopifnot(identical(names(eta),c("trait","unit","est")),
            identical(as.character(eta$trait),rep(rownames(mu),ncol(mu))),
            identical(as.character(eta$unit),rep(colnames(mu),each=nrow(mu))),
            max(abs(plogis(eta$est)-as.vector(mu))) < 1e-12)
  write_fixture(eta,paste0(tag,"-link-table"))
  writeLines(sprintf("%.17g",dispersion),file.path(out,paste0(tag,"-dispersion.txt")))
  writeLines(sprintf("%.17g",as.numeric(logLik(fit))),file.path(out,paste0(tag,"-loglik.txt")))
  covariance <- suppressMessages(extract_residual_cov(fit))
  correlation <- suppressMessages(extract_residual_cor(fit))
  stopifnot(identical(dimnames(covariance), list(rownames(y),rownames(y))),
            identical(dimnames(correlation), dimnames(covariance)),
            identical(covariance, suppressMessages(getResidualCov(fit))),
            identical(correlation, suppressMessages(getResidualCor(fit))),
            is.null(extract_residual_cov(fit, level="unit_obs")),
            is.null(extract_residual_cor(fit, level="unit_obs")),
            isTRUE(all.equal(correlation, cov2cor(covariance), tolerance=1e-12)))
  write_fixture(covariance,paste0(tag,"-covariance"))
  write_fixture(correlation,paste0(tag,"-correlation"))
  set.seed(19L)
  saved <- .Random.seed
  sim <- simulate(fit,nsim=3L,seed=104L)
  stopifnot(identical(.Random.seed,saved), identical(sim[,1L,drop=FALSE],simulate(fit,seed=104L)),
            identical(as.vector(is.na(sim[,1L])),!as.vector(mask)))
  set.seed(104L)
  ref <- replicate(3L,{
    values <- t(vapply(seq_len(nrow(mu)),function(i) {
      bound <- sqrt(.Machine$double.eps)
      m <- pmin(pmax(mu[i,], bound), 1 - bound)
      rbeta(ncol(mu), shape1=m*dispersion[[i]], shape2=(1-m)*dispersion[[i]])
    },numeric(ncol(mu))))
    values[!mask] <- NA_real_
    as.vector(values)
  })
  stopifnot(identical(unname(sim),ref))
  .Random.seed <- saved
  write_fixture(cbind(rownames(sim),as.data.frame(sim)),paste0(tag,"-sim"))
  for (kind in c("response","pearson")) {
    values <- residuals(fit,type=kind)
    stopifnot(identical(dimnames(values),dimnames(y)),identical(is.na(values),!mask))
    write_fixture(values,paste0(tag,"-resid-",kind))
  }
  for (scale in c("normal","uniform")) {
    ranks <- residuals(fit,type="simulation_rank",nsim=3L,seed=104L,scale=scale)
    stopifnot(identical(.Random.seed,saved),identical(ranks$.row,which(as.vector(mask))))
    only <- residuals(fit,type="simulation_rank",ndraws=3L,seed=104L,scale=scale,trait="r4")
    stopifnot(identical(only$u,ranks$u[ranks$trait=="r4"]))
    write_fixture(ranks[,c(".row","trait","unit","family","observed","u","residual")],
                  paste0(tag,"-ranks-",scale))
  }
  cat(tag,"passed with",sum(mask),"measured cells.\n")
}
