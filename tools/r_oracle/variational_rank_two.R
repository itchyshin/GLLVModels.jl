library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
args <- commandArgs(TRUE)
out <- args[[1L]]
wide_verb <- if ("--responses" %in% args) "responses" else "traits"
write_fixture <- function(value, tag, key) {
  write.csv(value, file.path(out, paste0("va-rank-two-public-", tag, "-", key, ".csv")),
            row.names = FALSE, na = "missing")
}
fit_and_record <- function(tag, data, long, formula, missing_policy) {
  ctrl <- gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE)
  fit <- gllvmTMB(formula, long, unit = "unit", trait = "trait", family = binomial(),
                  missing = missing_policy, control = ctrl, silent = TRUE)
  stopifnot(inherits(fit, "gllvmTMB_va"), fit$status == "healthy",
            fit$q == 2L, fit$engine_result$quadrature$order == 7L)
  ord <- extract_ordination(fit)
  post <- getLV(fit, se = TRUE)
  stopifnot(identical(ord$scores, post$scores), all(is.finite(post$se)),
            identical(attr(post$se, "calibrated"), FALSE))
  means <- ord$scores
  sd <- post$se
  summary <- summary(fit)
  stopifnot(sum(summary$estimates$parameter == "L_off") == fit$n,
            max(abs(summary$estimates$estimate[summary$estimates$parameter == "L_off"])) > 0.01)
  write_fixture(data, tag, "data")
  write_fixture(summary$estimates, tag, "parameters")
  write_fixture(data.frame(positions = nobs(fit), elbo = summary$header$elbo), tag, "objective")
  write_fixture(data.frame(unit = ord$row_id, means, sd1 = sd[, 1], sd2 = sd[, 2]), tag, "scores")
  write_fixture(data.frame(response = rownames(ord$loadings), ord$loadings), tag, "loadings")
  fit
}

set.seed(4264L)
n <- 120L
labels <- paste0("r", 1:6)
L <- matrix(c(1.4, 0.9, -1.2, 0.8, 0.1, -0.4, 0.1, 1.3, 0.4, -0.9, 1.1, -1.1), ncol = 2L)
eta <- L %*% matrix(rnorm(2L * n), 2L) + c(-0.1, 0.35, 0.0, -0.4, 0.5, 0.1)
Y <- matrix(rbinom(length(eta), 1L, plogis(eta)), nrow = length(labels))
unit <- sprintf("u%03d", seq_len(n))
wide <- data.frame(unit = unit, setNames(as.data.frame(t(Y)), labels))
long <- data.frame(unit = factor(rep(unit, each = length(labels))),
                   trait = factor(rep(labels, n), levels = labels), y = as.vector(Y))
va <- fit_and_record("binary", wide, long,
                     y ~ 0 + trait + latent(0 + trait | unit, d = 2, unique = FALSE),
                     miss_control())
ctrl <- gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE)
err <- tryCatch(gllvmTMB(y ~ 0 + trait + latent(0 + trait | unit, d = 3, unique = FALSE),
                        long, unit = "unit", trait = "trait", family = binomial(),
                        control = ctrl, silent = TRUE), error = identity)
stopifnot(inherits(err, "error"), grepl("maximum of 2", conditionMessage(err), fixed = TRUE))
# R VA is not in the multi-fit rotation class, even at rank two.
for (rotate in c("varimax", "promax")) {
  stopifnot(inherits(tryCatch(getLoadings(va, rotate = rotate), error = identity), "error"))
}

set.seed(56012L)
n <- 160L
p <- 8L
labels <- paste0("r", seq_len(p))
L <- matrix(c(1.3, 1.1, -0.8, 0.2, 0.1, -0.45, 0.5, -0.2,
              0.1, -0.1, 0.2, 1.25, -1.0, 0.85, 0.1, 0.5), nrow = p)
eta <- L %*% matrix(rnorm(2L * n), 2L) + seq(-0.45, 0.45, length.out = p)
N <- matrix(rep(3:7, length.out = p * n), p)
Y <- matrix(rbinom(p * n, as.vector(N), plogis(eta)), p)
F <- N - Y
idx <- cbind(c(1L, 5L, 7L), c(9L, 15L, 160L))
Y[idx] <- F[idx] <- NA_integer_
unit <- sprintf("u%03d", seq_len(n))
wide <- data.frame(unit = unit)
for (i in seq_len(p)) {
  wide[[paste0("s", i)]] <- Y[i, ]
  wide[[paste0("f", i)]] <- F[i, ]
}
long <- data.frame(unit = factor(rep(unit, each = p)),
                   trait = factor(rep(labels, n), levels = labels),
                   y = as.vector(Y), f = as.vector(F))
grouped <- fit_and_record("grouped", wide, long,
                          cbind(y, f) ~ 0 + trait + latent(0 + trait | unit, d = 2, unique = FALSE),
                          miss_control(response = "include"))
pairs <- paste(sprintf("r%d = cbind(s%d, f%d)", seq_len(p), seq_len(p), seq_len(p)), collapse = ", ")
wide_formula <- as.formula(paste0(wide_verb, "(", pairs, ") ~ 1 + latent(1 | unit, d = 2, unique = FALSE)"))
wide_fit <- gllvmTMB(wide_formula, wide, unit = "unit", family = binomial(),
                      missing = miss_control(response = "include"), control = ctrl, silent = TRUE)
stopifnot(wide_fit$status == "healthy", nobs(wide_fit) == nobs(grouped),
          abs(summary(wide_fit)$header$elbo - summary(grouped)$header$elbo) < 1e-6)
cat("Two pinned rank-two fits, wide paired counts, and rank/rotation refusals passed.\n")
