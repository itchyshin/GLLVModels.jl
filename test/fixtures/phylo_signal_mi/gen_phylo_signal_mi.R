# Fixture generator for test/auto/test_phylo_signal_mi.jl (row miss_miss_control).
# Simulates a species-level predictor x with the gllvmTMB Pagel partition
#   x = alpha + sd_x * g_x + e,  g_x ~ N(0, A),  e ~ N(0, sigma_mi^2)
# and a Gaussian response y[t, s] = a + b_x x_t + lambda_t eta_s + eps (species t
# as the trait axis, sites s as units), then fits the gllvmTMB mi() phylo
# covariate model and writes the reference numbers.
# Run from this directory: Rscript gen_phylo_signal_mi.R
suppressPackageStartupMessages({ library(gllvmTMB); library(ape) })
set.seed(20261216)
p <- 30L; n <- 40L
tree <- ape::rcoal(p); tree$tip.label <- paste0("sp", seq_len(p))
A <- ape::vcv(tree, corr = TRUE)
alpha <- 0.3; sd_x <- 1.2; sigma_mi <- 0.5
g <- as.numeric(t(chol(A + 1e-12 * diag(p))) %*% rnorm(p))
x_sp <- alpha + sd_x * g + rnorm(p, sd = sigma_mi)
a <- 0.4; b_x <- 0.8; lam <- round(runif(p, -0.8, 0.8), 2); sig_eps <- 0.6
eta <- rnorm(n)
Y <- matrix(a + b_x * x_sp, p, n) + outer(lam, eta) + matrix(rnorm(p * n, sd = sig_eps), p, n)
miss <- c(3L, 8L, 14L, 22L, 27L)
x_obs <- x_sp; x_obs[miss] <- NA_real_
dat <- data.frame(site = factor(rep(seq_len(n), each = p)),
                  species = factor(rep(tree$tip.label, n), levels = tree$tip.label),
                  value = as.numeric(Y), x = rep(x_obs, n))
fit <- suppressMessages(suppressWarnings(gllvmTMB(
  value ~ 1 + mi(x) + latent(0 + species | site, d = 1, unique = FALSE),
  data = dat, trait = "species", unit = "site", family = gaussian(),
  impute = list(x = x ~ phylo(1 | species, tree = tree)),
  missing = miss_control(predictor = "model"),
  control = gllvmTMBcontrol(se = FALSE))))
ps <- phylo_signal_mi(fit)
grad <- max(abs(fit$tmb_obj$gr(fit$opt$par)))
write.csv(Y, "Y.csv", row.names = FALSE)
write.csv(data.frame(x = x_obs), "x.csv", row.names = FALSE, na = "NA")
write.csv(A, "A.csv", row.names = FALSE)
out <- data.frame(
  name = c("lambda", "sd_x", "sigma_x", "logLik", "max_abs_gradient", "threshold", "weak",
           "sigma_eps", "alpha"),
  value = c(ps$lambda, ps$sd_x, ps$sigma_x, as.numeric(logLik(fit)), grad, ps$threshold,
            as.numeric(ps$weak), as.numeric(fit$report$sigma_eps)[1],
            as.numeric(fit$report$beta_mi)[1]))
write.csv(out, "r_reference.csv", row.names = FALSE)
cat(sprintf("gllvmTMB %s, %s\n", as.character(packageVersion("gllvmTMB")), R.version.string),
    file = "r_session.txt")
print(out, digits = 10); print(fit$opt$convergence)
mi_coef <- grep("mi", names(fit$opt$par), value = TRUE); print(fit$opt$par[!grepl("^Lambda|theta", names(fit$opt$par))])
