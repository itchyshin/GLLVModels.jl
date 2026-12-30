# Generates phylo_latent_poisson_R_reference.csv: gllvmTMB (0.9.0, pinned Rlib of the parity scorecard)
# phylo_latent(species, d = 1, tree, unique = FALSE) with poisson(), on the scorecard dataset
# phylo_latent_poisson_data.csv / phylo_latent_poisson_tree.nwk (sim_data.R, seed 301; 40 species, 4 traits). Run: Rscript this.R <dir>

suppressPackageStartupMessages({library(gllvmTMB); library(ape)})
d <- commandArgs(TRUE)[1]  # directory holding phylo_latent_poisson_data.csv, phylo_latent_poisson_tree.nwk; the reference CSV is written there
W <- read.csv(file.path(d, "phylo_latent_poisson_data.csv")); tree <- read.tree(file.path(d, "phylo_latent_poisson_tree.nwk"))
yc <- grep("^y[0-9]+$", names(W), value = TRUE); p <- length(yc); n <- nrow(W)
tn <- paste0("t", seq_len(p))
df <- data.frame(site = factor(rep(W$unit, each = p)), trait = factor(rep(tn, times = n), levels = tn),
                 value = as.vector(t(as.matrix(W[, yc]))))
df$species <- factor(rep(W$species, each = p), levels = tree$tip.label)
fit <- gllvmTMB(value ~ 0 + trait + phylo_latent(species, d = 1, tree = tree, unique = FALSE), data = df,
                family = poisson(), trait = "trait", unit = "species", cluster = "species")
ll <- as.numeric(logLik(fit)); td <- tidy(fit)
b <- sapply(tn, function(t) td$estimate[td$term == paste0("trait", t)])
S <- extract_Sigma(fit, level = "phy", part = "shared")$Sigma
cat("conv", fit$opt$convergence, "\n"); print(ll, digits = 15); print(b, digits = 15); print(S, digits = 15)
out <- rbind(data.frame(key = "logLik", value = ll), data.frame(key = paste0("beta_", tn), value = b))
for (i in 1:p) for (j in i:p) out <- rbind(out, data.frame(key = sprintf("Sigma_phy_%d_%d", i, j), value = S[i, j]))
out <- rbind(out, data.frame(key = "converged", value = as.numeric(fit$opt$convergence == 0)))
write.csv(out, file.path(d, "phylo_latent_poisson_R_reference.csv"), row.names = FALSE)
