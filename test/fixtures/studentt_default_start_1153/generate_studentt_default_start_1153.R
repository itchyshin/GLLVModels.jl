# Regenerate loglik.csv, the gllvmTMB value behind the -228.1877 pin in
# test/auto/test_studentt_default_start_1153.jl, from the committed Y.csv.
# Requires gllvmTMB at c6a2bced70daa1b8cdf2e1fa7679a5ec3fe4d4d9 (see PROVENANCE.txt).
# Environment: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Usage: Rscript generate_studentt_default_start_1153.R <this directory>
args <- commandArgs(trailingOnly = TRUE)
root <- if (length(args)) args[[1]] else "."
Y <- as.matrix(read.csv(file.path(root, "Y.csv"), header = FALSE)) # traits x sites
suppressPackageStartupMessages(library(gllvmTMB))
invisible(TMB::openmp(1))
p <- nrow(Y)
n <- ncol(Y)
tn <- paste0("t", seq_len(p))
df <- data.frame(
  site = factor(rep(seq_len(n), each = p)),
  trait = factor(rep(tn, times = n), levels = tn),
  value = as.vector(Y)
)
# One start and ten starts, to show the value does not depend on the start count.
out <- do.call(rbind, lapply(c(1L, 10L), function(k) {
  fit <- gllvmTMB(
    value ~ 0 + trait + latent(0 + trait | site, d = 2, unique = FALSE),
    data = df, unit = "site", trait = "trait", family = student(),
    control = gllvmTMBcontrol(n_init = k)
  )
  data.frame(n_init = k, loglik = sprintf("%.13f", as.numeric(logLik(fit))),
             convergence = fit$opt$convergence)
}))
write.csv(out, file.path(root, "loglik.csv"), row.names = FALSE, quote = FALSE)
print(out)
