# Generate the fam_categorical_latent parity fixture.
#
# Model: one unordered categorical trait, K = 3, baseline = category 1,
# η_1 ≡ 0, η_k = β_k + λ_k * u_site, u_site ~ N(0, 1), shared by the
# replicates at that site. gllvmTMB family multinomial() with
# latent(0 + trait | site, d = 1, unique = FALSE). Laplace (TMB default, ML).
#
# Run from the repo root:
#   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
#   R_LIBS_USER=/tmp/r-lib Rscript test/fixtures/fam_categorical_latent/generate.R
#
# Writes data.csv and estimates.csv next to this script. Does not copy
# gllvmTMB source.

args_ok <- TRUE
local({
  suppressPackageStartupMessages(library(gllvmTMB))
  TMB::openmp(1)

  seed <- 1206L
  n_sites <- 80L
  n_rep <- 8L
  n_cat <- 3L
  beta <- c(0.20, -0.35)     # contrasts vs category 1
  lambda <- c(0.85, -0.45)

  set.seed(seed)
  u <- rnorm(n_sites)
  site <- integer(n_sites * n_rep)
  y <- integer(n_sites * n_rep)
  idx <- 1L
  for (i in seq_len(n_sites)) {
    for (r in seq_len(n_rep)) {
      eta <- c(0, beta[1] + lambda[1] * u[i], beta[2] + lambda[2] * u[i])
      pr <- exp(eta - max(eta))
      pr <- pr / sum(pr)
      site[idx] <- i
      y[idx] <- sample.int(n_cat, 1L, prob = pr)
      idx <- idx + 1L
    }
  }

  dat <- data.frame(
    site = factor(site),
    trait = factor("guild"),
    guild = factor(y, levels = 1:3, labels = c("cat1", "cat2", "cat3"))
  )

  fit <- gllvmTMB(
    guild ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE),
    data = dat,
    trait = "trait",
    unit = "site",
    family = multinomial(),
    silent = TRUE
  )

  b <- coef(fit)
  L <- getLoadings(fit)
  stopifnot(identical(names(b), c("traitguild:cat2", "traitguild:cat3")))
  stopifnot(identical(rownames(L), c("guild:cat2", "guild:cat3")))
  stopifnot(fit$convergence_status == "converged")
  stopifnot(isTRUE(fit$sd_report$pdHess))

  out_dir <- "test/fixtures/fam_categorical_latent"
  data_out <- data.frame(site = site, y = y)
  write.csv(data_out, file.path(out_dir, "data.csv"), row.names = FALSE)

  est <- data.frame(
    quantity = c("loglik", "beta_cat2", "beta_cat3", "lambda_cat2", "lambda_cat3"),
    value = c(as.numeric(logLik(fit)), unname(b), unname(L[, 1]))
  )
  est_out <- data.frame(
    quantity = est$quantity,
    value = formatC(est$value, digits = 16, format = "f"),
    stringsAsFactors = FALSE
  )
  write.csv(est_out, file.path(out_dir, "estimates.csv"), row.names = FALSE)

  prov <- c(
    paste("gllvmTMB", as.character(packageVersion("gllvmTMB"))),
    paste("RemoteSha", packageDescription("gllvmTMB")$RemoteSha),
    paste("R", paste(R.version$major, R.version$minor, sep = ".")),
    paste("seed", seed),
    paste("n_sites", n_sites),
    paste("n_rep", n_rep),
    paste("n_cat", n_cat),
    paste("beta_truth", paste(beta, collapse = " ")),
    paste("lambda_truth", paste(lambda, collapse = " ")),
    paste("convergence", fit$convergence_status),
    paste("opt_convergence", fit$opt$convergence),
    paste("pdHess", isTRUE(fit$sd_report$pdHess)),
    paste("estimator", fit$estimator),
    "integration Laplace (TMB random effect z_B, ML, TMB::openmp(1))",
    "formula guild ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE)",
    "family multinomial() baseline cat1 = category 1",
    "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1"
  )
  writeLines(prov, file.path(out_dir, "PROVENANCE.txt"))
  cat(paste(prov, collapse = "\n"), "\n")
  print(est)
})
