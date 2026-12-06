# Fit gllvmTMB's own mi(x) fixtures (categorical() and cumulative_logit()) and write data + estimates.
# Usage: Rscript generate.R <outdir>
# Designs copied from gllvmTMB tests/testthat/test-missing-predictor-{categorical,ordered}.R @ c6a2bce:
# two traits, Gaussian, 60 sites, 5 sites with the discrete predictor set to NA, NO latent axes.
suppressPackageStartupMessages(library(gllvmTMB))
outdir <- commandArgs(trailingOnly = TRUE)[1]
if (is.na(outdir)) outdir <- "."
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

make_dat <- function(seed, labs, effect, ordered_x, n_sites = 60, miss_idx = c(5L, 14L, 27L, 41L, 53L)) {
  set.seed(seed)
  z <- rnorm(n_sites); w <- rnorm(n_sites)
  if (!ordered_x) {
    score <- sin(seq_len(n_sites) / 4) + 0.45 * z - 0.3 * w
    xi <- ifelse(score < -0.35, 1L, ifelse(score < 0.55, 2L, 3L))
  } else {
    eta_x <- 1.1 * z - 0.7 * w
    xi <- cut(eta_x + rnorm(n_sites, sd = 0.5), breaks = c(-Inf, -0.6, 0.6, Inf), labels = FALSE)
  }
  rows <- list()
  for (s in seq_len(n_sites)) {
    eff <- effect[xi[s]]
    rows[[s]] <- data.frame(site = s, trait = c("t1", "t2"),
      value = c(0.6 + eff - 0.3 * z[s], -0.2 + eff + 0.5 * z[s]) + rnorm(2, sd = 0.30),
      xi = xi[s], z = z[s], w = w[s], stringsAsFactors = FALSE)
  }
  dat <- do.call(rbind, rows)
  dat$site <- factor(dat$site, levels = seq_len(n_sites))
  dat$trait <- factor(dat$trait, levels = c("t1", "t2"))
  dat$x <- factor(labs[dat$xi], levels = labs, ordered = ordered_x)
  dat$x[as.integer(dat$site) %in% miss_idx] <- NA
  dat$xi <- NULL
  dat
}

# wide copy for Julia: one row per site, x as its label (empty = missing)
write_wide <- function(dat, file) {
  w <- reshape(data.frame(site = as.integer(dat$site), trait = dat$trait, value = dat$value), idvar = "site",
               timevar = "trait", direction = "wide")
  names(w) <- sub("^value\\.", "", names(w))
  u <- !duplicated(dat$site)
  w$z <- dat$z[u]; w$w <- dat$w[u]; w$x <- as.character(dat$x[u])
  write.csv(w, file, row.names = FALSE, na = "")
}

fit_case <- function(name, dat, family, ordered_x) {
  fit <- suppressMessages(suppressWarnings(gllvmTMB(
    value ~ 0 + trait + (0 + trait):z + mi(x), data = dat, family = gaussian(),
    impute = list(x = impute_model(x ~ z + w, family = family)),
    missing = miss_control(predictor = "model"), control = gllvmTMBcontrol(se = FALSE))))
  par <- fit$tmb_obj$env$parList(fit$opt$par)
  bf <- unname(par$b_fix); nm <- names(par$b_fix)
  K <- 3L
  # response-side contrasts: treatment (unordered) or contr.poly (ordered factor); both span the same
  # space (likelihood identical). Convert to level effects relative to level 1 (treatment contrasts).
  cx <- grep("^x", nm)
  C <- if (ordered_x) contr.poly(K) else contr.treatment(K)
  eff <- as.vector(C %*% bf[cx])                  # level effects (poly: sum to zero; treatment: level 1 = 0)
  out <- c(ll = as.numeric(logLik(fit)),
           b.t1 = bf[match("traitt1", nm)] + eff[1], b.t2 = bf[match("traitt2", nm)] + eff[1],
           g.t1 = bf[match("traitt1:z", nm)], g.t2 = bf[match("traitt2:z", nm)],
           x.2 = eff[2] - eff[1], x.3 = eff[3] - eff[1],
           sigma = exp(par$log_sigma_eps[1]))
  if (!ordered_x) {
    bm <- matrix(par$beta_mi, nrow = 3, ncol = 2)   # rows: intercept, z, w ; columns: level 2, level 3
    for (k in 2:3) for (j in 1:3) out[sprintf("beta_x.%d.%d", k, j)] <- bm[j, k - 1]
  } else {
    th <- as.numeric(par$theta_ord)
    cuts <- c(th[1], th[1] + exp(th[2]))
    out[c("beta_x.1", "beta_x.2")] <- par$beta_mi
    out[c("cutpoint.1", "cutpoint.2")] <- cuts
  }
  out <- c(out, conv = as.numeric(fit$opt$convergence == 0))
  write.csv(data.frame(key = names(out), value = unname(out)), file.path(outdir, paste0(name, "_fit.csv")), row.names = FALSE)
  print(round(out, 6))
}

d1 <- make_dat(808, c("forest", "grass", "wetland"), c(-0.5, 0.2, 0.8), FALSE)
write_wide(d1, file.path(outdir, "categorical_data.csv"))
fit_case("categorical", d1, categorical(), FALSE)
d2 <- make_dat(707, c("low", "medium", "high"), c(-0.5, 0.2, 0.8), TRUE)
write_wide(d2, file.path(outdir, "ordered_data.csv"))
fit_case("ordered", d2, cumulative_logit(), TRUE)
