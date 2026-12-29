library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
out <- commandArgs(TRUE)[[1L]]
n <- 16L
p <- 3L
alpha <- c(-1, 0.5, 2)
flat <- simulate_site_trait(n_sites = n, n_species = 1L, n_traits = p,
                            n_predictors = 0L, alpha = alpha, sigma2_eps = 0, seed = 91L)
stopifnot(identical(names(flat), c("data", "truth", "Cphy", "coords")),
          inherits(flat, "gllvmTMB_site_trait_sim"),
          is.null(flat$truth$z_B), is.null(flat$truth$z_W),
          is.null(extract_latent_scores(flat)), is.null(extract_latent_scores(flat, "unit_obs")),
          nrow(flat$data) == n * p, identical(flat$data$value, rep(alpha, n)))
write.csv(flat$data, file.path(out, "flat.csv"), row.names = FALSE)

B <- matrix(c(0.7, -0.3, 0.4), ncol = 1L)
W <- cbind(c(0.6, 0.5, -0.2), c(-0.3, 0.4, 0.8))
beta <- cbind(c(0.25, -0.5, 0.1), c(0.2, -0.1, 0.25))
sim <- simulate_site_trait(n_sites = n, n_species = 4L, n_traits = p,
                           mean_species_per_site = 1000, n_predictors = 2L, alpha = alpha,
                           beta = beta, Lambda_B = B, Lambda_W = W, sigma2_eps = 0, seed = 92L)
dat <- sim$data
ZB <- extract_latent_scores(sim)
ZW <- extract_latent_scores(sim, "unit_obs")
t <- as.integer(dat$trait)
reconstructed <- alpha[t] + rowSums(beta[t, ] * cbind(dat$env_1, dat$env_2)) +
  rowSums(B[t, , drop = FALSE] * ZB[as.character(dat$site), , drop = FALSE]) +
  rowSums(W[t, ] * ZW[as.character(dat$site_species), ])
stopifnot(nrow(dat) == n * 4L * p,
          identical(dim(ZB), c(n, 1L)), identical(dim(ZW), c(n * 4L, 2L)),
          identical(sim, simulate_site_trait(n_sites = n, n_species = 4L, n_traits = p,
                                            mean_species_per_site = 1000, n_predictors = 2L, alpha = alpha,
                                            beta = beta, Lambda_B = B, Lambda_W = W, sigma2_eps = 0, seed = 92L)),
          max(abs(reconstructed - dat$value)) < 1e-12,
          setequal(rownames(ZW), dat$site_species))
write.csv(dat[c("site", "species", "site_species", "trait")], file.path(out, "design.csv"), row.names = FALSE)
cat("Pinned simulator labels and generating equation verified\n")

stopifnot(identical(ZB, sim$truth$z_B), identical(ZW, sim$truth$z_W),
          identical(ZB, suppressWarnings(extract_latent_scores(sim, "B"))),
          identical(ZW, suppressWarnings(extract_latent_scores(sim, "W"))),
          inherits(tryCatch(extract_latent_scores(sim, "unknown"), error = identity), "error"))
unknown <- tryCatch(extract_latent_scores(3), error = identity)
stopifnot(inherits(unknown, "error"), grepl("No method", conditionMessage(unknown)))
write.csv(data.frame(key = rownames(ZB), ZB), file.path(out, "unit-scores.csv"), row.names = FALSE)
write.csv(data.frame(key = rownames(ZW), ZW), file.path(out, "observation-scores.csv"), row.names = FALSE)
for (level in c("unit", "unit_obs")) {
  one_tier <- if (level == "unit") {
    simulate_site_trait(n_sites = 3L, Lambda_B = B, seed = 71L)
  } else {
    simulate_site_trait(n_sites = 3L, Lambda_W = W, seed = 71L)
  }
  absent <- if (level == "unit") "unit_obs" else "unit"
  stopifnot(is.matrix(extract_latent_scores(one_tier, level)),
            is.null(extract_latent_scores(one_tier, absent)))
}
suffix <- simulate_site_trait(n_sites = 12L, n_species = 12L, n_traits = p,
                              mean_species_per_site = 1000, Lambda_W = W, seed = 19L)
suffix_scores <- extract_latent_scores(suffix, "unit_obs")
write.csv(data.frame(key = rownames(suffix_scores)), file.path(out, "two-digit-keys.csv"), row.names = FALSE)
cat("R observation collation:", Sys.getlocale("LC_COLLATE"), "\n")
