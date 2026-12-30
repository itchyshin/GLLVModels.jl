# gllvmTMB reference values for the standard error of an imputed predictor value
# (imputed()$std_error), pinned in test/auto/test_parity_predict_missing_imputed.jl.
# Writes data and numeric outputs only.
#
#   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
#     Rscript test/fixtures/parity_imputed_se/generate_imputed_se.R
#
# Requires gllvmTMB at the version recorded in PROVENANCE.md.

Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")
suppressPackageStartupMessages(library(gllvmTMB))
TMB::openmp(1)

out_dir <- Sys.getenv("IMPUTED_SE_FIXTURE_DIR", unset = "test/fixtures/parity_imputed_se")
num <- function(v) ifelse(is.na(v), "NA", sprintf("%.17g", v))

## W has one row per site: responses y1..yp, the predictor x, then the covariates
## of the predictor model (none means x ~ 1). K is the latent rank.
fit_case <- function(W, K) {
  yc <- grep("^y[0-9]+$", names(W), value = TRUE)
  zc <- setdiff(names(W), c(yc, "x"))
  p <- length(yc)
  n <- nrow(W)
  trait_names <- paste0("t", seq_len(p))
  sites <- sprintf("s%03d", seq_len(n))
  long <- data.frame(
    site = factor(rep(sites, p), levels = sites),
    trait = factor(rep(trait_names, each = n), levels = trait_names),
    value = unlist(W[yc], use.names = FALSE),
    x = rep(W$x, p)
  )
  for (v in zc) long[[v]] <- rep(W[[v]], p)
  form <- as.formula(sprintf(
    "value ~ 0 + trait + mi(x) + latent(0 + trait | site, d = %d, unique = FALSE)", K
  ))
  fit <- gllvmTMB(
    form,
    data = long, unit = "site", trait = "trait", family = gaussian(),
    missing = miss_control(response = "include", predictor = "model"),
    impute = list(x = impute_model(reformulate(if (length(zc)) zc else "1", response = "x"))),
    control = gllvmTMBcontrol(n_init = 1L), silent = TRUE
  )
  cat(
    "convergence", fit$opt$convergence,
    "max|gradient|", max(abs(fit$tmb_obj$gr(fit$opt$par))),
    "parameters", length(fit$opt$par), "\n"
  )
  tab <- imputed(fit)
  ## The same sdreport with the parameters held at their estimates: the
  ## conditional standard deviation alone.
  held <- TMB::sdreport(fit$tmb_obj, par.fixed = fit$opt$par, ignore.parm.uncertainty = TRUE)
  conditional <- sqrt(held$diag.cov.random[names(held$par.random) == "x_mis"])
  site <- tab$model_row
  stopifnot(length(conditional) == length(site), identical(unique(tab$uncertainty_status), "ok"))
  c(
    logLik = as.numeric(logLik(fit)),
    b_x = as.numeric(coef(fit)["x"]),
    sigma_x = as.numeric(fit$report$sigma_mi),
    sigma_eps = as.numeric(fit$report$sigma_eps)[1],
    setNames(tab$estimate, paste0("estimate.", site)),
    setNames(tab$std_error, paste0("std_error.", site)),
    setNames(conditional, paste0("conditional_sd.", site))
  )
}

emit <- function(name, v) {
  writeLines(
    c("\"name\",\"value\"", sprintf("\"%s\",%s", names(v), num(v))),
    file.path(out_dir, paste0(name, "_r.csv"))
  )
}

## Simulated cases. `lambda` is p x K, `gamma` the slopes of the predictor model
## (named by covariate), `mask` sets response cells to NA given the sites with a
## missing x (mx) and the others (ox).
simulate_case <- function(seed, n, a, lambda, gamma, n_missing_x, mask) {
  set.seed(seed)
  p <- nrow(lambda)
  Z <- matrix(rnorm(n * length(gamma)), n, length(gamma), dimnames = list(NULL, names(gamma)))
  x <- 0.2 + drop(Z %*% gamma) + 0.7 * rnorm(n)
  eta <- matrix(rnorm(n * ncol(lambda)), n, ncol(lambda))
  Y <- matrix(a, n, p, byrow = TRUE) + 0.75 * x + eta %*% t(lambda) + 0.45 * matrix(rnorm(n * p), n, p)
  mx <- sort(sample(n, n_missing_x))
  x[mx] <- NA_real_
  Y <- mask(Y, mx, setdiff(seq_len(n), mx))
  colnames(Y) <- paste0("y", seq_len(p))
  data.frame(Y, x = x, Z)
}

cases <- list(
  ## K = 1, x ~ z. Missing responses at sites with and without x, one site with
  ## neither x nor any response, one site with x and no response.
  s1 = list(K = 1L, args = list(
    seed = 22701L, n = 60L, a = c(-0.4, 0.3, 0.8),
    lambda = matrix(c(0.9, -0.4, 0.6), 3, 1), gamma = c(z = -0.5), n_missing_x = 10L,
    mask = function(Y, mx, ox) {
      Y[mx[1], ] <- NA
      Y[mx[2], 2] <- NA
      Y[mx[3], c(1, 3)] <- NA
      Y[ox[2], 1] <- NA
      Y[ox[9], 3] <- NA
      Y[ox[17], ] <- NA
      Y[ox[30], 2] <- NA
      Y
    }
  )),
  ## K = 1, x ~ 1 (no covariate), four traits, complete responses.
  s2 = list(K = 1L, args = list(
    seed = 22702L, n = 50L, a = c(0.5, -0.2, 0.1, 0.7),
    lambda = matrix(c(0.8, -0.5, 0.6, 0.3), 4, 1), gamma = numeric(0), n_missing_x = 9L,
    mask = function(Y, mx, ox) Y
  )),
  ## K = 2, x ~ z + w, six traits, a few missing responses.
  s3 = list(K = 2L, args = list(
    seed = 22703L, n = 120L, a = c(0.3, -0.5, 0.1, 0.6, -0.2, 0.4),
    lambda = cbind(c(0.9, 0.7, 0.5, 0.3, -0.2, -0.6), c(-0.3, 0.4, -0.6, 0.7, 0.8, 0.2)),
    gamma = c(z = 0.6, w = -0.3), n_missing_x = 16L,
    mask = function(Y, mx, ox) {
      Y[mx[1], 4] <- NA
      Y[mx[2], c(1, 6)] <- NA
      Y[ox[5], 2] <- NA
      Y[ox[40], c(3, 5)] <- NA
      Y
    }
  ))
)

if (!nzchar(Sys.getenv("IMPUTED_SE_SOURCE_ONLY"))) {
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  cat("gllvmTMB", as.character(packageVersion("gllvmTMB")), "|", R.version.string, "\n")

  ## The existing Gaussian mi() fixture (seed 1205), data in parity_miss_miss_control.
  fx <- "test/fixtures/parity_miss_miss_control"
  W <- cbind(read.csv(file.path(fx, "y_sites.csv")), read.csv(file.path(fx, "xz.csv")))
  names(W)[1:3] <- paste0("y", 1:3)
  cat("fix: ")
  emit("fix", fit_case(W, 1L))

  for (name in names(cases)) {
    W <- do.call(simulate_case, cases[[name]]$args)
    path <- file.path(out_dir, paste0(name, "_data.csv"))
    write.csv(as.data.frame(lapply(W, num)), path, row.names = FALSE, quote = FALSE)
    ## Fit what the file holds, so both languages read the same numbers.
    cat(name, ": ", sep = "")
    emit(name, fit_case(read.csv(path), cases[[name]]$K))
  }
}
