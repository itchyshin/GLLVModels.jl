library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
preferred <- "--responses" %in% args
seed <- 928L
stopifnot(as.character(getRversion()) == "4.5.3")

emit <- function(value, name) {
  write.table(value, file.path(out, paste0(name, ".tsv")), sep = "\t",
              quote = FALSE, row.names = FALSE)
}

for (name in c("zi_poisson", "zi_nbinom2", "zi_binomial")) {
  d <- read.csv(file.path("test", "fixtures", paste0(name, "_p1_data.csv")))
  n <- max(d$site)
  family <- getExportedValue("gllvmTMB", name)()
  control <- gllvmTMBcontrol(se = FALSE)
  grouped <- name == "zi_binomial"
  wide <- data.frame(unit = seq_len(n), setNames(as.data.frame(matrix(d$y, nrow = n)), letters[1:3]))
  if (grouped) wide[c("af", "bf", "cf")] <- as.data.frame(matrix(d$trials - d$y, nrow = n))
  lhs <- if (grouped) "a = cbind(a, af), b = cbind(b, bf), c = cbind(c, cf)" else "a, b, c"
  verb <- if (preferred) "responses" else "traits"
  form <- as.formula(sprintf("%s(%s) ~ 1 + latent(1 | unit, d = 1, unique = FALSE)", verb, lhs))
  fit <- gllvmTMB(form, wide, unit = "unit", family = family, control = control)
  stopifnot(fit$opt$convergence == 0L)

  report_fit <- function(fit, prefix, ranks = TRUE) {
    td <- fit$tmb_data
    pars <- fit$opt$par
    lambda <- as.numeric(fit$report$Lambda_B)
    zi <- fit$report$zi
    phi <- if (name == "zi_nbinom2") as.numeric(fit$report$phi_nbinom2) else rep(NA_real_, 3L)
    plotted <- predict(fit)
    fixed <- predict(fit, re_form = ~0)
    positions <- td$trait_id + 1L
    sites <- td$site_id + 1L
    unit_levels <- levels(fit$data[[fit$unit_col]])
    if (is.null(unit_levels)) {
      site_order <- unique(data.frame(site = sites, unit = as.character(plotted$unit)))
      unit_levels <- site_order$unit[order(site_order$site)]
    }
    stopifnot(length(unit_levels) == td$n_sites,
              identical(unit_levels[sites], as.character(plotted$unit)))
    site_order <- data.frame(site = seq_along(unit_levels), unit = unit_levels)
    emit(data.frame(beta = pars[names(pars) == "b_fix"], loading = lambda,
                    logit_zi = pars[names(pars) == "logit_zi"], zi, phi),
         paste0(prefix, "-parameters"))
    emit(data.frame(unit = plotted$unit, trait = plotted$trait, y = td$y, rank_group = sites),
         paste0(prefix, "-rows"))
    emit(site_order, paste0(prefix, "-sites"))
    for (conditional in c(TRUE, FALSE)) {
      label <- if (conditional) "conditional" else "marginal"
      set.seed(17L)
      prior <- .Random.seed
      actual <- simulate(fit, nsim = 3L, seed = seed, condition_on_RE = conditional)
      one <- simulate(fit, seed = seed, condition_on_RE = conditional)
      stopifnot(identical(.Random.seed, prior), identical(actual[, 1L], one[, 1L]))
      if (!conditional) stopifnot(identical(simulate(fit, nsim = 3L, seed = seed), actual))
      set.seed(seed)
      expected <- replicate(3L, {
        eta <- if (conditional) plotted$est else {
          latent <- rnorm(td$n_sites)
          fixed$est + lambda[positions] * latent[sites]
        }
        vapply(seq_along(eta), function(i) {
          t <- positions[i]
          if (rbinom(1L, 1L, zi[t]) == 1L) return(0)
          switch(name, zi_poisson = rpois(1L, exp(eta[i])),
                 zi_nbinom2 = rnbinom(1L, size = phi[t], mu = exp(eta[i])),
                 zi_binomial = rbinom(1L, size = td$n_trials[i], prob = plogis(eta[i])))
        }, numeric(1L))
      })
      stopifnot(identical(as.numeric(actual), as.numeric(expected)))
      emit(actual, paste0(prefix, "-", label))
      if (!ranks) next
      for (subset in c(FALSE, TRUE)) {
        selector <- if (subset) "b" else NULL
        selected <- if (subset) "selected" else "all"
        for (scale in c("normal", "uniform")) {
          rank <- residuals(fit, type = "simulation_rank", scale = scale, trait = selector,
                            nsim = 3, seed = seed, condition_on_RE = conditional)
          subset_draws <- actual[rank$.row, , drop = FALSE]
          less <- rowSums(subset_draws < rank$observed)
          ties <- rowSums(subset_draws == rank$observed)
          set.seed(seed + 1L)
          u <- (less + runif(nrow(rank), min = 0, max = ties + 1L)) / 4
          stopifnot(identical(rank$u, u), all(rank$status == "ok"))
          emit(rank, paste(prefix, label, selected, scale, sep = "-"))
        }
      }
    }
  }
  report_fit(fit, name)

  if (grouped) {
    wide[c("a", "af", "b", "bf", "c", "cf")][1L, ] <- 0L
    wide$a[5L] <- wide$af[5L] <- 0L
    wide$unit <- factor(wide$unit, levels = rev(seq_len(n)))
    wide <- wide[c(seq.int(2L, n, 2L), seq.int(1L, n, 2L)), , drop = FALSE]
    zero <- gllvmTMB(form, wide, unit = "unit", family = family, control = control)
    stopifnot(zero$tmb_data$n_sites == n, length(zero$tmb_data$y) == 3L * n - 4L)
    report_fit(zero, "zi_binomial-reordered-zero")
  }
}
