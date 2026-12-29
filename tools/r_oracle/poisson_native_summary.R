# Generate the input with poisson_checkpoint.jl generate INPUT_DIR.
library(gllvmTMB)
args <- commandArgs(TRUE)
stopifnot(length(args) == 4L, args[[3L]] %in% c("pin", "naming"),
          args[[4L]] %in% c("wide", "long"),
          packageVersion("gllvmTMB") == "0.9.3")
expected <- Sys.getenv("GLLVM_POISSON_R_LIBRARY")
stopifnot(nzchar(expected), identical(normalizePath(find.package("gllvmTMB")),
                                   normalizePath(file.path(expected, "gllvmTMB"))))
data <- read.csv(args[[1L]])
dir.create(args[[2L]], recursive = TRUE, showWarnings = FALSE)
options(digits = 17)
for (scenario in c("complete", "include", "drop", "skipped", "rank-zero")) {
  sample <- data
  if (scenario %in% c("include", "drop")) {
    sample$value[c(3L, 31L, 57L)] <- NA
    sample$value[sample$unit == 23L] <- NA
  }
  labels <- c("a", "b", "c", "d")
  sample$response <- factor(sample$response, levels = labels)
  policy <- if (scenario == "drop") "drop" else "include"
  missing <- miss_control(response = policy)
  control <- gllvmTMBcontrol(se = scenario != "skipped")
  rank_zero <- scenario == "rank-zero"
  if (args[[4L]] == "long" && args[[3L]] == "pin") {
    names(sample)[2L] <- "trait"
    formula <- if (rank_zero) value ~ 0 + trait else
      value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE)
    fit <- gllvmTMB(formula, sample, trait = "trait", unit = "unit",
      family = poisson(), missing = missing, control = control, engine = "tmb", REML = FALSE)
  } else if (args[[4L]] == "long") {
    formula <- if (rank_zero) value ~ 0 + response else
      value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE)
    fit <- gllvmTMB(formula, sample, response = "response", unit = "unit",
      family = poisson(), missing = missing, control = control, engine = "tmb", REML = FALSE)
  } else {
    sample <- reshape(sample, idvar = "unit", timevar = "response", direction = "wide")
    names(sample) <- sub("^value\\.", "", names(sample))
    formula <- if (args[[3L]] == "pin") {
      if (rank_zero) traits(a, b, c, d) ~ 1 else
        traits(a, b, c, d) ~ 1 + latent(1 | unit, d = 1, unique = FALSE)
    } else {
      if (rank_zero) responses(a, b, c, d) ~ 1 else
        responses(a, b, c, d) ~ 1 + latent(1 | unit, d = 1, unique = FALSE)
    }
    fit <- gllvmTMB(formula, sample, unit = "unit",
      family = poisson(), missing = missing, control = control, engine = "tmb", REML = FALSE)
  }
  report <- suppressMessages(summary(fit))
  head <- report$header
  stopifnot(identical(fit$convergence_status, "converged"),
            head$convergence == 0L, head$engine == "Laplace", head$estimator == "ML",
            identical(head$use$rr_B, !rank_zero),
            report$se_status$available == (scenario != "skipped"),
            is.null(report$Sigma_W), is.null(report$communality_W), is.null(report$ICC_site),
            identical(report$fixef$status, rep("estimated", 4L)),
            identical(as.character(levels(fit$data[[fit$trait_col]])), labels),
            head$logLik == as.numeric(logLik(fit)),
            all(is.finite(report$fixef$Estimate)))
  stopifnot(all(is.finite(report$fixef$Std.Err)) == (scenario != "skipped"))
  emit <- function(x, field) {
    write.table(x, file.path(args[[2L]], paste0(scenario, "-", field, ".tsv")),
                sep = "\t", quote = FALSE, row.names = FALSE)
  }
  emit(data.frame(n_traits = head$n_traits, n_sites = head$n_sites,
                  nobs = nobs(fit), logLik = head$logLik, se = report$se_status$available),
       "header")
  emit(data.frame(report$fixef, check.names = FALSE), "fixed")
  if (rank_zero) {
    stopifnot(is.null(report$Sigma_B), is.null(report$communality_B))
  } else {
    covariance <- report$Sigma_B$Sigma_B
    rho <- report$Sigma_B$R_B
    stopifnot(identical(dimnames(covariance), list(labels, labels)),
              identical(dimnames(rho), list(labels, labels)), all.equal(rho, cov2cor(covariance)))
    conditional <- exp(fit$report$eta)
    means <- vapply(labels, function(label) mean(conditional[fit$data[[fit$trait_col]] == label]), 0.0)
    share <- diag(covariance) / (diag(covariance) + log1p(1/means))
    stopifnot(isTRUE(all.equal(share, report$communality_B, tolerance = 1e-13)))
    emit(data.frame(row = rep(labels, times = length(labels)),
                    col = rep(labels, each = length(labels)),
                    covariance = as.numeric(covariance), rho = as.numeric(rho)),
         "covariance")
    emit(data.frame(response = labels, mean = unname(means),
                    communality = unname(report$communality_B)), "communality")
  }
  if (scenario %in% c("include", "drop")) {
    stopifnot(report$missing$response == policy)
    keys <- c("n_total", "n_model_rows", "n_observed", "n_missing_response", "n_dropped")
    emit(as.data.frame(report$missing$counts[keys]), "missing")
  } else {
    stopifnot(is.null(report$missing))
  }
  cat(scenario, "passed", "\n")
}
