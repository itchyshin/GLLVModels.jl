library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
set.seed(834L)
units <- sprintf("u%02d", 1:12)
group <- rep(seq_along(units), each = 3L)
K <- 0.45^abs(outer(seq_along(units), seq_along(units), "-"))
K2 <- 0.2^abs(outer(seq_along(units), seq_along(units), "-"))
I12 <- diag(length(units))
dimnames(K) <- dimnames(K2) <- dimnames(I12) <- list(units, units)
Z <- as.numeric(t(chol(K)) %*% rnorm(length(units)))
data <- data.frame(unit = units[group],
                   count_a = rpois(length(group), exp(0.65 + 0.4 * Z[group])),
                   count_b = rpois(length(group), exp(0.90 - 0.5 * Z[group] + 0.25 * cos(group))))
data$count_b[c(3L, 16L)] <- NA_integer_
folds <- rep(rep(1:2, length.out = length(units)), each = 3L)
family <- COMPoisson()
stopifnot(identical(family$family, "compoisson_rate"), identical(family$link, "log"))
ranks <- list(phy = 0L, tip = 0L)
candidate <- "--candidate-names" %in% args
formula <- traits(count_a, count_b) ~ 1 +
  kernel_latent(unit, K = K, unique = TRUE, name = "phy") +
  kernel_latent(unit, K = I12, unique = TRUE, name = "tip")
if (candidate) formula[[2L]][[1L]] <- quote(responses)

write_data <- function(table, name) {
  table[] <- lapply(table, function(x) if (is.double(x)) sprintf("%.17g", x) else x)
  write.table(table, file.path(out, paste0(name, ".tsv")), sep = "\t",
              quote = FALSE, row.names = FALSE)
}
write_data(data, "input")

check_refit <- function(selection, name) {
  fit <- selection$selected_fit
  stopifnot(selection$complete, !selection$provisional,
            inherits(fit, "gllvmTMB_compoisson_rank_fit"),
            identical(names(coef(fit)), c("count_a", "count_b")),
            attr(logLik(fit), "nobs") == nobs(fit),
            is.na(attr(logLik(fit), "df")), is.na(AIC(fit)), is.na(BIC(fit)))
  write_data(selection$folds, paste0(name, "-folds"))
  write_data(data.frame(loglik = as.numeric(logLik(fit)), nobs = nobs(fit),
                        score = selection$table$blocked_cv), paste0(name, "-refit"))
  write_data(data.frame(response = names(coef(fit)), estimate = unname(coef(fit))),
             paste0(name, "-coef"))
}
normal <- select_lv(formula, data, unit = "unit", family = family, ranks = ranks,
                    criterion = "blocked_cv", folds = folds)
check_refit(normal, "identity")
fit <- gllvmTMB(formula, data, unit = "unit", family = family,
                rank_candidates = ranks, rank_criterion = "blocked_cv", rank_folds = folds)
stopifnot(isTRUE(all.equal(logLik(fit), logLik(normal$selected_fit), tolerance = 1e-14)),
          isTRUE(all.equal(coef(fit), coef(normal$selected_fit), tolerance = 1e-14)),
          nobs(fit) == 70L)

# With a fixed diagonal source, ranks are supplied only for the latent term.
# One input row per unit is also admitted by the pinned R route.
alt <- update(formula, . ~ 1 + kernel_indep(unit, K = K, name = "phy") +
                kernel_latent(unit, K = K2, unique = TRUE, name = "tip"))
both <- select_lv(alt, data, unit = "unit", family = family, ranks = list(0L),
                  criterion = "blocked_cv", folds = folds)
check_refit(both, "two-kernels")
keep <- !duplicated(data$unit)
single <- select_lv(alt, data[keep, ], unit = "unit", family = family, ranks = list(tip = 0L),
                    criterion = "blocked_cv", folds = folds[keep])
check_refit(single, "single-row")
write_data(data.frame(name = names(single$selected_fit$parameters),
                      value = unname(single$selected_fit$parameters)), "single-row-parameters")
# Preserve the fitted R endpoint to audit the high-rate objective separately
# from the Julia optimizer.
counts <- as.vector(t(data[keep, c("count_a", "count_b")]))
training <- gllvmTMB:::.compoisson_rank_data(counts, rep(seq_along(units), each = 2L),
  rep(1:2, times = length(units)), list(K, K2), rep(folds[keep] != 2L, each = 2L))
endpoint <- gllvmTMB:::.compoisson_rank_fit(training, c(0L, 0L))
stopifnot(endpoint$converged, max(endpoint$fit$parameters[1:2]) > 50)
write_data(data.frame(name = names(endpoint$fit$parameters),
                      value = unname(endpoint$fit$parameters)), "single-row-fold-2-parameters")
write_data(data.frame(loglik = as.numeric(endpoint$fit$loglik)),
           "single-row-fold-2-training")

refuses <- function(...) inherits(tryCatch(select_lv(formula, data, unit = "unit",
  family = family, ranks = ranks, ...), error = identity), "error")
stopifnot(refuses(criterion = "aic"), refuses(criterion = "blocked_cv", folds = NULL),
          refuses(criterion = "blocked_cv", folds = c(2L, folds[-1L])))
cat("Pinned COM-Poisson formula, folds, named refit estimates and unavailable ICs passed.\n")
