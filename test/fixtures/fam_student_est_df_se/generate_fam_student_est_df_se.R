# Regenerate se.csv from the committed student.csv.
# Requires gllvmTMB at c6a2bced70daa1b8cdf2e1fa7679a5ec3fe4d4d9 (see PROVENANCE.txt).
# Environment: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
args <- commandArgs(trailingOnly = TRUE)
root <- if (length(args)) args[[1]] else "."
W <- read.csv(file.path(root, "student.csv"))
suppressPackageStartupMessages(library(gllvmTMB))
TMB::openmp(1)
yc <- grep("^y[0-9]+$", names(W), value = TRUE)
p <- length(yc)
n <- nrow(W)
tn <- paste0("t", seq_len(p))
df <- data.frame(
  site = factor(rep(W$unit, each = p)),
  trait = factor(rep(tn, times = n), levels = tn),
  value = as.vector(t(as.matrix(W[, yc, drop = FALSE])))
)
fit <- gllvmTMB(
  value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE),
  data = df, unit = "site", trait = "trait", family = student(),
  control = gllvmTMBcontrol(n_init = 1L)
)
s <- summary(fit$sd_report)
se <- s[, "Std. Error"]
# sdreport row order for this model: 5 b_fix, 5 theta_rr_B, 5 log_sigma_student, then df.
stopifnot(length(se) >= 15)
terms <- c(
  paste0("beta[", seq_len(p), "]"),
  "Lambda[1,1]", paste0("Lambda[", 2:p, ",1]"),
  paste0("sigma[", seq_len(p), "]")
)
out <- data.frame(term = terms, r_se = se[seq_along(terms)])
write.csv(out, file.path(root, "se.csv"), row.names = FALSE)
cat(sprintf("logLik %.16f\n", as.numeric(logLik(fit))))
