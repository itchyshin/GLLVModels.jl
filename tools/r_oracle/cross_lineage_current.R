library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
out <- commandArgs(TRUE)[[1L]]
src <- "test/fixtures"
d <- read.csv(file.path(src, "cross_lineage_p1_data.csv"))
K_csv <- as.matrix(read.csv(file.path(src, "cross_lineage_p1_K.csv"), check.names = FALSE))
sp <- colnames(K_csv)
dimnames(K_csv) <- list(sp, sp)
tr <- unique(d$trait)
d$site <- factor(d$site, levels = unique(d$site))
d$trait <- factor(d$trait, levels = tr)
d$species <- factor(d$species, levels = sp)
corr1d <- function(n, ell) outer(seq_len(n), seq_len(n), function(i, j) exp(-abs(i-j)/ell))
A_H <- corr1d(8, 2)
A_P <- corr1d(8, 3)
W <- exp(-abs(outer(seq(-1, 1, length.out = 8), seq(-1, 1, length.out = 8), "-")) / 0.35)
dimnames(A_H) <- list(sp[1:8], sp[1:8])
dimnames(A_P) <- list(sp[9:16], sp[9:16])
dimnames(W) <- list(sp[1:8], sp[9:16])
K <- make_cross_kernel(A_H, A_P, W, rho = 0.6)
stopifnot(max(abs(K - K_csv)) < 1e-14)
attr(K_csv, "gllvmTMB_cross_kernel") <- attr(K, "gllvmTMB_cross_kernel")
ctl <- gllvmTMBcontrol(optArgs = list(control = list(rel.tol = 1e-12, sing.tol = 1e-12,
                        x.tol = 1e-12, eval.max = 4000L, iter.max = 3000L)))
fit <- gllvmTMB(value ~ 0 + trait + kernel_latent(species, K = K_csv, d = 3, name = "cross",
                                                unique = FALSE), data = d, unit = "site",
                trait = "trait", family = gaussian(), control = ctl)
stopifnot(fit$opt$convergence == 0L, isTRUE(fit$sd_report$pdHess))
K_eff <- solve(as.matrix(fit$tmb_data$Ainv_phy_rr))
write.table(K_eff, file.path(out, "K-fit.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
writeLines(sprintf("%.16g", as.numeric(logLik(fit))), file.path(out, "loglik.txt"))
gamma <- extract_Gamma(fit, level = "cross", row_traits = tr[2:1], col_traits = tr[4:3])
write.csv(gamma, file.path(out, "gamma.csv"))
modules <- extract_coevolution_modules(fit, level = "cross", row_traits = tr[1:2], col_traits = tr[3:4])
write.csv(modules$modules, file.path(out, "modules.csv"), row.names = FALSE)
write.csv(modules$R, file.path(out, "correlation.csv"))
cross <- predict_cross_covariance(fit, level = "cross", row_levels = sp[c(3, 1)],
                                  col_levels = sp[c(10, 9)], row_traits = tr[2:1], col_traits = tr[4:3])
stopifnot(nrow(cross) == 16L, all(cross$covariance == cross$kernel_value * cross$gamma_shape))
write.csv(cross, file.path(out, "cross.csv"), row.names = FALSE)
cat("Pinned R cross-lineage Gaussian fit and all four extractors succeeded.\n")

default_cross <- predict_cross_covariance(fit, level = "cross",
                                           row_traits = tr[2:1], col_traits = tr[4:3])
alias <- predict_cross_covariance(fit, level = "phy", row_levels = sp[c(3, 1)],
                                   col_levels = sp[c(10, 9)], row_traits = tr[2:1], col_traits = tr[4:3])
stopifnot(nrow(default_cross) == 256L, identical(cross, alias),
          all(default_cross$kernel_includes_rho), all(default_cross$rho == 0.6))
write.csv(default_cross, file.path(out, "cross-defaults.csv"), row.names = FALSE)

K_plain <- K_csv
attr(K_plain, "gllvmTMB_cross_kernel") <- NULL
plain <- gllvmTMB(value ~ 0 + trait + kernel_latent(species, K = K_plain, d = 3,
                 name = "plain", unique = FALSE), data = d, unit = "site",
                 trait = "trait", family = gaussian(), control = ctl)
stopifnot(plain$opt$convergence == 0L, isTRUE(plain$sd_report$pdHess))
plain_cross <- predict_cross_covariance(plain, level = "plain", row_levels = sp[1:2],
                                        col_levels = sp[1:2], row_traits = tr[1:2],
                                        col_traits = tr[1:2])
stopifnot(all(!plain_cross$kernel_includes_rho), all(is.na(plain_cross$rho)))
for (bad in list(
  quote(predict_cross_covariance(plain, level = "plain", row_traits = tr[1], col_traits = tr[2])),
  quote(predict_cross_covariance(plain, level = "missing", row_levels = sp[1], col_levels = sp[2],
                                  row_traits = tr[1], col_traits = tr[2])),
  quote(predict_cross_covariance(plain, level = "plain", row_levels = c("a", "a"), col_levels = sp[2],
                                  row_traits = tr[1], col_traits = tr[2]))
)) {
  stopifnot(inherits(tryCatch(eval(bad), error = identity), "error"))
}
write.csv(plain_cross, file.path(out, "cross-plain.csv"), row.names = FALSE)
cat("Pinned retained, alias, default group, and generic kernel tables succeeded.\n")
