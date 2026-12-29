# Pass output directory, Julia project, Julia checkout and Julia bin.
# Add --responses for the local R naming candidate or --patched-ref for the ungated branch.
args <- commandArgs(TRUE)
library(gllvmTMB)
out <- args[[1L]]
stopifnot(as.character(getRversion()) == "4.5.3")
options(gllvmTMB.julia_project = args[[2L]], gllvmTMB.GLLVModels.jl.path = args[[3L]],
        gllvmTMB.julia_home = args[[4L]])
RNGkind("Mersenne-Twister", "Inversion", "Rejection")
wide <- if ("--responses" %in% args) "responses" else "traits"
formula <- as.formula(sprintf("%s(r1,r2,r3,r4) ~ 1 + latent(1 | unit,d=1,unique=FALSE)", wide))
write_fixture <- function(data, name) {
  write.table(data, file.path(out,paste0(name,".tsv")),sep="\t",
              row.names=FALSE,col.names=FALSE,quote=FALSE)
}

fit_gamma <- function(data) {
  gllvmTMB(formula, data, unit="unit", engine="julia", family=Gamma(link="log"),
           missing=miss_control(response="include"))
}
patched <- "--patched-ref" %in% args
options(gllvmTMB.julia_gamma_shared_shape = NULL)
set.seed(4521L)
n <- 100L
shape <- c(.42, 2, 5, 10)
mu <- exp(c(.3, .4, .8, .2) + c(.55, -.65, .47, .62) %o% rnorm(n))
measurements <- matrix(rgamma(n * length(shape), shape = shape, scale = mu / shape),
                       nrow = length(shape))
complete <- data.frame(unit = sprintf("u%03d", seq_len(n)),
                       setNames(as.data.frame(t(measurements)), paste0("r", seq_along(shape))))
if (!patched) {
  stopifnot(inherits(tryCatch(fit_gamma(complete),error=identity),
                     "gllvmTMB_julia_gamma_shape_refused"))
  options(gllvmTMB.julia_gamma_shared_shape=TRUE)
}
for (variant in c("complete", "masked")) {
  tag <- paste0("gamma-", variant)
  data <- complete
  if (variant == "masked") {
    data$r1[3L] <- data$r4[57L] <- NA_real_
    data[9L,-1L] <- NA_real_
  }
  y <- t(as.matrix(data[,-1L]))
  dimnames(y) <- list(names(data)[-1L],data$unit)
  mask <- !is.na(y)
  gate_warning <- FALSE
  fit <- withCallingHandlers(fit_gamma(data),
    gllvmTMB_julia_gamma_shared_shape=function(w) {
      gate_warning <<- TRUE
      invokeRestart("muffleWarning")
    })
  stopifnot(identical(gate_warning, !patched))
  mu <- fitted(fit)
  dispersion <- fit$dispersion_engine
  stopifnot(inherits(fit,"gllvmTMB_julia"), nobs(fit)==sum(mask),
            identical(dimnames(mu),dimnames(y)), all(is.finite(mu)),
            length(dispersion)==nrow(mu), all(dispersion>0),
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
            max(abs(exp(eta$est)-as.vector(mu))) < 1e-12)
  write_fixture(eta,paste0(tag,"-link-table"))
  writeLines(sprintf("%.17g",dispersion),file.path(out,paste0(tag,"-dispersion.txt")))
  writeLines(sprintf("%.17g",as.numeric(logLik(fit))),file.path(out,paste0(tag,"-loglik.txt")))
  set.seed(19L)
  saved <- .Random.seed
  sim <- simulate(fit,nsim=3L,seed=104L)
  stopifnot(identical(.Random.seed,saved), identical(sim[,1L,drop=FALSE],simulate(fit,seed=104L)),
            identical(as.vector(is.na(sim[,1L])),!as.vector(mask)))
  set.seed(104L)
  ref <- replicate(3L,{
    values <- t(vapply(seq_len(nrow(mu)),function(i) {
      rgamma(ncol(mu),shape=dispersion[[i]],scale=mu[i,]/dispersion[[i]])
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
