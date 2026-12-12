# Data and R oracle for three GLLVModels.jl parity pins: ext_ordiplot, ext_getREsd and
# ext_ordination_uncertainty (deterministic parts only).
#
# Usage: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript generate.R <outdir>
#
# The simulator is the parity scorecard's sim_data.R generator (docs/dev-log/parity-scorecard on the
# scorecard branch), cut down to the three families used here. The draw order is unchanged, so each
# dataset is the scorecard dataset of the same id.
suppressPackageStartupMessages({ library(gllvmTMB); library(TMB) })
TMB::openmp(1)
args <- commandArgs(TRUE); outdir <- if (length(args)) args[1] else "data"
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
`%||%` <- function(a, b) if (is.null(a)) b else a

gen <- function(spec) {
  set.seed(spec$seed)
  p <- spec$p; n <- spec$n; K <- spec$K; fam <- spec$fam
  L <- matrix(0, p, K)
  for (k in seq_len(K)) L[, k] <- seq(0.8, 0.3, length.out = p) * (if (k == 1) 1 else rep(c(-1, 1), length.out = p))
  if (K >= 2) L[1, 2] <- 0
  L <- L * (spec$lscale %||% 1)
  # sim_data.R reads `spec$b`, which R partially matches to `b0`: a spec with b0 gets that one value as
  # the intercept of every trait. Written out here so the datasets are the scorecard ones.
  b <- if (is.null(spec$b0)) seq(-0.3, 0.4, length.out = p) else rep(spec$b0, p)
  Zu <- matrix(rnorm(n * K), n, K)
  x1 <- rnorm(n); x2 <- rnorm(n)                      # drawn and unused, as in sim_data.R
  eta <- matrix(rep(b, each = n), n, p) + Zu %*% t(L)
  Y <- matrix(NA_real_, n, p)
  for (j in seq_len(p)) {
    e <- eta[, j]
    Y[, j] <- switch(fam,
      gaussian = e + rnorm(n, 0, 0.5 + 0.05 * j),
      poisson = rpois(n, exp(e)),
      binomial = rbinom(n, 1, plogis(e)),
      stop("unknown family ", fam))
  }
  colnames(Y) <- paste0("y", seq_len(p))
  Y
}
SPEC <- list(
  gauss     = list(fam = "gaussian", p = 5, n = 150, K = 1, seed = 101),
  gauss_k2  = list(fam = "gaussian", p = 6, n = 200, K = 2, seed = 102),
  pois      = list(fam = "poisson",  p = 5, n = 150, K = 1, seed = 111, b0 = 1.0),
  pois_k2   = list(fam = "poisson",  p = 6, n = 200, K = 2, seed = 112, b0 = 1.0),
  bin_logit = list(fam = "binomial", p = 6, n = 200, K = 1, seed = 121, lscale = 1.5)
)
FAM <- list(gaussian = gaussian(), poisson = poisson(), binomial = binomial(link = "logit"))

# nlminb run to a tight relative tolerance. The default stops about 1e-5 short on the loadings, which
# moves a latent score by a few 1e-6: more than the comparator allows for scores near zero.
TIGHT <- Sys.getenv("PIN_R_CONTROL", "tight") == "tight"
ctl <- if (TIGHT) gllvmTMBcontrol(n_init = 1L, optArgs = list(control = list(rel.tol = 1e-14, eval.max = 5000, iter.max = 5000))) else
  gllvmTMBcontrol(n_init = 1L)

wmat <- function(x, f) write.table(format(x, digits = 17, scientific = TRUE), file.path(outdir, f), sep = ",",
                                   quote = FALSE, row.names = FALSE, col.names = FALSE)
status <- character()
for (id in names(SPEC)) {
  sp <- SPEC[[id]]; Y <- gen(sp); n <- nrow(Y); p <- ncol(Y); K <- sp$K
  write.csv(Y, file.path(outdir, paste0(id, "_Y.csv")), row.names = FALSE)
  tn <- paste0("t", seq_len(p))
  df <- data.frame(site = factor(rep(seq_len(n), each = p)), trait = factor(rep(tn, times = n), levels = tn),
                   value = as.vector(t(Y)))
  fit <- gllvmTMB(as.formula(paste0("value ~ 0 + trait + latent(0 + trait | site, d = ", K, ", unique = FALSE)")),
                  data = df, unit = "site", trait = "trait", family = FAM[[sp$fam]], control = ctl)
  stopifnot(isTRUE(fit$sd_report$pdHess))

  # ext_ordiplot: the list ordiplot() returns (rotate = "none", the R default)
  pdf(NULL); op <- ordiplot(fit); dev.off()
  S <- unname(as.matrix(op$scores)); L <- unname(as.matrix(op$loadings))
  stopifnot(all(dim(S) == c(n, K)), all(dim(L) == c(p, K)))
  sv <- svd(scale(S, center = TRUE, scale = FALSE))$d
  wmat(S, paste0(id, "_ordiplot_scores.csv")); wmat(L, paste0(id, "_ordiplot_loadings.csv"))
  wmat(matrix(sv^2 / sum(sv^2), nrow = 1), paste0(id, "_axis_prop.csv"))   # Julia's axis_prop formula, on the R scores

  # ext_ordination_uncertainty: scores are deterministic on both sides; the R se is a joint-precision
  # delta-method SD (theta uncertainty included), the Julia se a conditional bootstrap SD.
  ou <- ordination_uncertainty(fit, level = "unit")
  wmat(unname(ou$scores), paste0(id, "_ou_scores.csv"))

  # ext_getREsd: Julia's getREsd is the deprecated name of latent_score_sd, the SD of z | y at theta-hat.
  # The TMB quantity with that definition is sdreport(ignore.parm.uncertainty = TRUE).
  sd0 <- TMB::sdreport(fit$tmb_obj, par.fixed = fit$opt$par, ignore.parm.uncertainty = TRUE)
  iz <- which(names(sd0$par.random) == "z_B"); stopifnot(length(iz) == n * K)
  wmat(t(matrix(sqrt(sd0$diag.cov.random[iz]), nrow = K, ncol = n)), paste0(id, "_cond_sd.csv"))
  st <- tryCatch({ getREsd(fit); "ok" }, error = function(e) paste(class(e)[1], collapse = ""))
  status <- c(status, sprintf("%s getREsd(fit): %s", id, st))

  td <- tidy(fit); b <- td$estimate[grepl("^traitt[0-9]+$", td$term)]
  Sg <- extract_Sigma(fit, level = "unit", part = "shared")$Sigma
  wmat(matrix(c(as.numeric(logLik(fit)), b), nrow = 1), paste0(id, "_loglik_beta.csv"))
  wmat(unname(Sg), paste0(id, "_Sshared.csv"))
  if (sp$fam == "gaussian") wmat(matrix(fit$report$sigma_eps, nrow = 1), paste0(id, "_sigma_eps.csv"))
  status <- c(status, sprintf("%s max|grad| %.3g, nlminb iterations %d, code %d (%s)", id, max(abs(fit$tmb_obj$gr(fit$opt$par))), fit$opt$iterations, fit$opt$convergence, fit$opt$message))
}
writeLines(c(
  "R oracle for test/auto/test_parity_ext_ordination_pins_1208.jl. Written by generate.R in this directory.",
  paste0("gllvmTMB ", as.character(packageVersion("gllvmTMB")), " (source commit ", Sys.getenv("PIN_GLLVMTMB_SHA", "not recorded"), "); TMB ",
         as.character(packageVersion("TMB")), "; ", R.version.string, "; ", R.version$platform),
  paste0("control: ", if (TIGHT) "n_init = 1, nlminb rel.tol = 1e-14, eval.max = iter.max = 5000" else "n_init = 1 (nlminb defaults)"),
  status), file.path(outdir, "PROVENANCE.txt"))
cat(readLines(file.path(outdir, "PROVENANCE.txt")), sep = "\n")
