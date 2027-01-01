# Run from the Julia worktree. This writes only into the supplied evidence directory.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L, dir.exists(args[[1L]]))
out <- normalizePath(args[[1L]], mustWork = TRUE)
options(digits = 17)
lib <- Sys.getenv("R_LIBS_USER")
stopifnot(nzchar(lib))
library(gllvmTMB, lib.loc = lib)
prov <- read.dcf(file.path(find.package("gllvmTMB", lib.loc = lib), "build-provenance.dcf"))
stopifnot("GitSHA" %in% colnames(prov), prov[1L, "GitSHA"] == "0e60c077003aec9b3b138ace1e6bfd416ac72031")
lines <- readLines("test/fixtures/nb2_interior_n200_seed46.toml", warn = FALSE)
scalar <- function(name) {
  x <- grep(paste0("^", name, " = "), lines, value = TRUE)
  stopifnot(length(x) == 1L)
  as.integer(sub("^[^=]*= *", "", x))
}
p <- scalar("p"); n <- scalar("n"); K <- scalar("K")
values <- grep("^Y_column_major = ", lines, value = TRUE)
stopifnot(length(values) == 1L)
values <- sub("^Y_column_major = \\[", "", values)
values <- sub("\\]$", "", values)
y <- scan(text = values, what = integer(), sep = ",", quiet = TRUE)
stopifnot(p == 5L, n == 200L, K == 2L, length(y) == p*n, all(y >= 0L))
traits <- paste0("t", seq_len(p))
data <- data.frame(site = factor(rep(seq_len(n), each = p)),
  trait = factor(rep(traits, times = n), levels = traits), value = y)
fit <- gllvmTMB(value ~ 0 + trait + latent(0 + trait | site, d = K, unique = FALSE),
  data = data, unit = "site", trait = "trait", family = gllvmTMB::nbinom2(),
  control = gllvmTMBcontrol(n_init = 1L, se = FALSE,
    optArgs = list(control = list(rel.tol = 1e-14, eval.max = 5000, iter.max = 5000)),
    optimizer_passes = 3L))
par <- fit$tmb_obj$env$parList(fit$opt$par)
r <- exp(as.numeric(par$log_phi_nbinom2))
info <- data.frame(logLik = as.numeric(logLik(fit)), objective = fit$opt$objective,
  convergence = fit$opt$convergence, gradient_max = max(abs(fit$tmb_obj$gr(fit$opt$par))),
  r_min = min(r), r_max = max(r), git_sha = prov[1L, "GitSHA"])
pred <- predict(fit, type = "response", re_form = ~.)
res <- residuals(fit, type = "randomized_quantile", scale = "uniform", seed = 1)
stopifnot(nrow(pred) == nrow(data), nrow(res) == nrow(data),
  all(c("site", "trait", "est") %in% names(pred)),
  all(c(".row", "trait", "cdf_lower", "cdf_upper", "status") %in% names(res)),
  !anyDuplicated(pred[c("site", "trait")]), !anyDuplicated(res$.row),
  setequal(res$.row, seq_len(nrow(data))), all(res$status == "ok"))
res <- res[match(seq_len(nrow(data)), res$.row), ]
stopifnot(identical(as.character(res$trait), as.character(data$trait)),
  all(is.finite(res$cdf_lower)), all(is.finite(res$cdf_upper)),
  all(res$cdf_lower <= res$cdf_upper))
# Match the explicitly requested v=0.5 within each discrete CDF interval.
u <- (res$cdf_lower + res$cdf_upper) / 2
residual <- qnorm(pmin(pmax(u, .Machine$double.eps), 1 - .Machine$double.eps))
stopifnot(identical(as.character(fit$data$trait), as.character(data$trait)),
  identical(as.character(fit$data$site), as.character(data$site)),
  identical(as.numeric(res$observed), as.numeric(data$value)))
res_out <- data.frame(site = data$site, trait = data$trait, residual = residual)
write.table(info, file.path(out, "r-fit.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(data.frame(trait = traits, size = r), file.path(out, "r-dispersion.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(pred[c("site", "trait", "est")], file.path(out, "r-predict.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(res_out, file.path(out, "r-residual.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
print(info)
