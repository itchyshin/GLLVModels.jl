# Usage: Rscript --vanilla gaussian_sigma.R matched-gaussian.csv matched-vp.csv
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
files <- commandArgs(TRUE)
stopifnot(length(files) == 2L)
for (with_unique in c(FALSE, TRUE)) {
  data <- read.csv(files[[1L + as.integer(with_unique)]])
  formula <- if (with_unique) {
    traits(a, b, c, d) ~ 1 + latent(1 | id, d = 1, unique = TRUE)
  } else {
    traits(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = FALSE)
  }
  fit <- gllvmTMB(formula, data = data, unit = "id")
  stopifnot(identical(fit$fit_health$convergence_status, "converged"))

  total <- suppressMessages(extract_Sigma(fit))
  shared <- extract_Sigma(fit, part = "shared")
  unique_part <- extract_Sigma(fit, part = "unique")
  psi <- extract_Sigma(fit, part = "psi")
  alias <- suppressWarnings(suppressMessages(extract_Sigma(fit, level = "B")))
  stopifnot(
    identical(names(total), c("Sigma", "R", "level", "part", "note")),
    identical(names(shared), c("Sigma", "level", "part", "note")),
    identical(names(unique_part), c("s", "level", "part", "note")),
    identical(total$level, "unit"), identical(total$part, "total"),
    length(total$note) == as.integer(!with_unique),
    identical(psi, unique_part), identical(alias, total),
    identical(rownames(total$Sigma), names(data)[-1L]),
    identical(colnames(total$Sigma), names(data)[-1L]),
    isTRUE(all.equal(unname(total$Sigma),
                     unname(shared$Sigma) + diag(unname(unique_part$s)))),
    identical(extract_Sigma(fit, level = "unit_obs"), NULL)
  )
  if (with_unique) {
    stopifnot(all(unique_part$s > 0))
  } else {
    stopifnot(all(unique_part$s == 0))
  }
  print(list(with_unique = with_unique, total = total, shared = shared, unique = unique_part),
        digits = 16)
}
