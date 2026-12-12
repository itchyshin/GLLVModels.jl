# Run from this directory with R_LIBS_USER pointing to the private R library.
stopifnot(nzchar(Sys.getenv("R_LIBS_USER")))
lib <- normalizePath(Sys.getenv("R_LIBS_USER"), mustWork = TRUE)
pkg <- find.package("gllvmTMB", lib.loc = lib)
provenance <- file.path(pkg, "build-provenance.dcf")
stopifnot(file.exists(provenance))
pin <- "0e60c077003aec9b3b138ace1e6bfd416ac72031"
p <- read.dcf(provenance)
stopifnot("GitSHA" %in% colnames(p), identical(unname(p[1, "GitSHA"]), pin))
library(gllvmTMB, lib.loc = lib)
library(ape)
set.seed(241212)
tree <- rcoal(36)
tree$tip.label <- sprintf("sp%02d", seq_along(tree$tip.label))
write.tree(tree, file = "tree.nwk", digits = 17)
# Re-read precisely the tree Julia receives.
tree <- read.tree("tree.nwk")
C <- vcv.phylo(tree, corr = TRUE)
ns <- length(tree$tip.label); nrep <- 3L; n <- ns * nrep; nt <- 3L
species <- rep(tree$tip.label, each = nrep)
obs <- sprintf("obs%03d", seq_len(n))
x <- seq(-1.3, 1.4, length.out = n) + 0.17 * sin(seq_len(n))
u <- drop(t(chol(C)) %*% rnorm(ns))
loading <- c(1.1, 0.7, -0.45); beta <- c(-0.4, 0.6, 1.2)
Y <- outer(beta, rep(1, n)) + 0.65 * rep(x, each = nt) +
  outer(loading, u[match(species, tree$tip.label)]) + matrix(rnorm(nt * n, sd = 0.45), nt, n)
traits <- sprintf("tr%d", seq_len(nt))
dat <- data.frame(obs = rep(obs, each = nt), species = factor(rep(species, each = nt), levels = tree$tip.label),
                  trait = factor(rep(traits, times = n), levels = traits),
                  x = rep(x, each = nt), value = as.vector(Y))
write.csv(dat, "data.csv", row.names = FALSE, quote = TRUE)
dat <- read.csv("data.csv")
dat$species <- factor(dat$species, levels = tree$tip.label)
dat$trait <- factor(dat$trait, levels = traits)
# Distinct covariate values and explicitly keyed rows test new-data design.
nd <- expand.grid(trait = traits, obs = obs[seq(1L, by = nrep, length.out = 5L)], KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
nd$x <- rep(c(-1.15, -0.35, 0.0, 0.55, 1.25), each = nt)
nd$trait <- factor(nd$trait, levels = traits)
nd$species <- factor(rep(tree$tip.label[1:5], each = nt), levels = tree$tip.label)
write.csv(nd, "newdata.csv", row.names = FALSE, quote = TRUE)
fit <- gllvmTMB(value ~ 0 + trait + x + phylo_latent(species, d = 1, tree = tree, unique = FALSE),
                data = dat, trait = "trait", unit = "obs", family = gaussian(),
                control = gllvmTMBcontrol(n_init = 1L, optimizer_passes = 3L,
                  optArgs = list(control = list(rel.tol = 1e-14, eval.max = 5000, iter.max = 5000))))
stopifnot(isTRUE(fit$opt$convergence == 0L), is.finite(as.numeric(logLik(fit))))
pred <- predict(fit, newdata = nd, re_form = ~0, type = "response")
stopifnot(nrow(pred) == nrow(nd), all(is.finite(pred$est)),
          all(c("obs", "trait") %in% names(pred)),
          identical(as.character(pred$obs), as.character(nd$obs)),
          identical(as.character(pred$trait), as.character(nd$trait)))
write.csv(data.frame(obs = nd$obs, trait = as.character(nd$trait), estimate = pred$est), "r_prediction.csv", row.names = FALSE, quote = TRUE)
write.csv(data.frame(logLik = as.numeric(logLik(fit)), convergence = fit$opt$convergence,
                     pdHess = isTRUE(fit$sd_report$pdHess),
                     gradient_max = max(abs(fit$tmb_obj$gr(fit$opt$par))), git_sha = pin), "r_fit.csv", row.names = FALSE, quote = TRUE)
