# Reference MAP fits for the Julia fixed_effect_priors() parity test.
# Usage: Rscript generate_reference.R <dir containing bin_x.csv> <out.csv>
# Needs gllvmTMB at commit c6a2bce (see PROVENANCE.md). Run on Totoro, not the Mac.
args <- commandArgs(TRUE)
dir <- if (length(args) >= 1) args[1] else "."
out <- if (length(args) >= 2) args[2] else file.path(dir, "reference.csv")
suppressPackageStartupMessages(library(gllvmTMB))
W <- read.csv(file.path(dir, "bin_x.csv"))
yc <- grep("^y[0-9]+$", names(W), value = TRUE); p <- length(yc); n <- nrow(W)
tn <- paste0("t", seq_len(p))
df <- data.frame(site = factor(rep(W$unit, each = p)),
                 trait = factor(rep(tn, times = n), levels = tn),
                 value = as.vector(t(as.matrix(W[, yc]))), x1 = rep(W$x1, each = p))
cases <- list(
  default = list(intercept_scale = 1, slope_scale = 1, additional_variance = 0),
  scaled  = list(intercept_scale = 2, slope_scale = 0.5, additional_variance = 0.7))
rows <- list()
for (nm in names(cases)) {
  cs <- cases[[nm]]
  pri <- do.call(fixed_effect_priors, c(list("logit", paste0("trait", tn), "x1", standardized = TRUE), cs))
  fit <- gllvmTMB(value ~ 0 + trait + x1 + latent(0 + trait | site, d = 1, unique = FALSE),
                  data = df, unit = "site", trait = "trait", family = binomial(link = "logit"),
                  control = gllvmTMBcontrol(fixed_effect_priors = pri, se = FALSE, n_init = 1L))
  oc <- fit$objective_components
  b <- fit$opt$par[names(fit$opt$par) == "b_fix"]
  vals <- c(setNames(b, c(paste0("b.t", seq_len(p)), "g.x1")),
            sd.intercept = pri$sd[1], sd.slope = pri$sd[p + 1],
            likelihood_nll = oc$likelihood_nll, prior_nll = oc$fixed_effect_prior_nll,
            optimization_nll = oc$optimization_nll, converged = as.numeric(fit$opt$convergence == 0))
  rows[[nm]] <- data.frame(case = nm, key = names(vals), value = as.numeric(vals))
}
write.csv(do.call(rbind, rows), out, row.names = FALSE)
