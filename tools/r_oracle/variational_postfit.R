library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
out <- commandArgs(TRUE)[[1L]]

## Use unsorted source unit names. Levels fix the common observation order.
set.seed(3761L)
n <- 100L
labels <- paste0("r", 1:4)
unit <- sprintf("sample-%03d", rev(seq_len(n)))
eta <- outer(c(1.4, 1.1, -1.2, 0.9), rnorm(n)) + c(-0.3, 0.4, 0.2, -0.6)
Y <- matrix(rbinom(length(eta), 1L, plogis(eta)), nrow = 4L)
wide <- data.frame(unit = unit, setNames(as.data.frame(t(Y)), labels))
long <- data.frame(unit = factor(rep(unit, each = 4L), levels = unit),
                   trait = factor(rep(labels, n), levels = labels), y = as.vector(Y))
va <- gllvmTMB(y ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE),
              long, unit = "unit", trait = "trait", family = binomial(),
              control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE), silent = TRUE)
s <- summary(va)
ord <- extract_ordination(va)
se <- getLV(va, se = TRUE)
stopifnot(inherits(va, "gllvmTMB_va"), identical(s$header$status, "healthy"),
          identical(s$header$eval_method, "gh"), !s$header$calibrated,
          identical(names(s$estimates), c("parameter", "estimate")),
          identical(extract_latent_scores(va), ord$scores),
          identical(extract_loadings(va), ord$loadings),
          identical(getLoadings(va, rotate = "none"), ord$loadings),
          identical(getLV(va), ord$scores),
          identical(extract_ordination(va, component = "innovation"), ord),
          all(extract_ordination(va, component = "mean")$scores == 0),
          identical(se$scores, ord$scores),
          nzchar(attr(se$se, "uncertainty_basis")), identical(attr(se$se, "calibrated"), FALSE),
          is.null(getLV(va, level = "unit_obs")),
          is.null(getLoadings(va, level = "unit_obs")),
          is.null(extract_latent_scores(va, level = "unit_obs")),
          is.null(extract_ordination(va, level = "unit_obs")))
refusals <- c("coef", "residuals", "fitted", "predict", "deviance", "df.residual", "weights")
for (name in refusals) {
  error <- tryCatch(get(name)(va), error = identity)
  stopifnot(inherits(error, "error"), grepl("not defined", conditionMessage(error), fixed = TRUE))
}
for (rotate in c("varimax", "promax")) {
  error <- tryCatch(getLoadings(va, rotate = rotate), error = identity)
  stopifnot(inherits(error, "error"))
}
write_fixture <- function(value, suffix) {
  write.csv(value, file.path(out, paste0("va-ordinary-", suffix, ".csv")), row.names = FALSE)
}
write_fixture(wide, "data")
write_fixture(as.data.frame(s$header), "header")
write_fixture(s$estimates, "estimates")
write_fixture(data.frame(unit = rownames(ord$scores), score = as.vector(ord$scores),
                         sd = as.vector(se$se)), "scores")
write_fixture(data.frame(response = rownames(ord$loadings), loading = as.vector(ord$loadings)), "loadings")
