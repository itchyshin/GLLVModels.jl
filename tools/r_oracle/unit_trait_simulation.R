library(gllvmTMB)
out <- commandArgs(TRUE)[[1L]]

write_case <- function(case, name) {
  data <- case$data
  data$value <- sprintf("%.17g", data$value)
  write.table(data, file.path(out, paste0(name, "-data.tsv")),
              sep = "\t", quote = FALSE, row.names = FALSE)
  size <- function(x) length(x)
  truth <- case$truth
  lengths <- vapply(truth, size, integer(1))
  fields <- rep(names(truth), lengths)
  values <- sprintf("%.17g", unlist(truth, use.names = FALSE))
  write.table(data.frame(field = fields, value = values),
              file.path(out, paste0(name, "-truth.tsv")),
              sep = "\t", quote = FALSE, row.names = FALSE)
}

set.seed(741L)
state <- .Random.seed
dims <- list(n_units = 12L, n_obs_per_unit = 3L, n_traits = 3L)
default <- simulate_unit_trait(seed = 917L)
stopifnot(nrow(default$data) == 750L,
          identical(names(default$data),
                    c("unit", "observation", "trait", "value", "unit_observation")),
          all(vapply(default$truth[c("Lambda_B", "Lambda_W", "psi_B", "psi_W")],
                     is.null, logical(1))))
write_case(default, "default")

B <- matrix(c(0.7, -0.3, 0.4, 0.1, 0.2, 0.3), nrow = 3L)
W <- matrix(c(0.1, -0.55, 0.2), ncol = 1L)
alpha <- c(-1, 0.5, 2)
args <- c(dims, list(alpha = alpha, Lambda_B = B, Lambda_W = W,
                     psi_B = c(0, 0.1), psi_W = 0.25,
                     sigma2_eps = c(0, 0.3, 0.75), seed = 917L))
structured <- do.call(simulate_unit_trait, args)
stopifnot(identical(structured, do.call(simulate_unit_trait, args)),
          identical(structured$truth$psi_B, c(0, 0.1, 0)),
          identical(structured$truth$psi_W, rep(0.25, 3L)),
          as.character(structured$data$unit_observation[82L]) == "10_1",
          as.character(structured$data$trait[82L]) == "trait_1")
write_case(structured, "structured")

zero <- do.call(simulate_unit_trait, c(dims, list(alpha = alpha, sigma2_eps = 0, seed = 917L)))
stopifnot(identical(zero$data$value, rep(alpha, 36L)))
write_case(zero, "zero")

mixed <- do.call(simulate_unit_trait, c(dims, list(Lambda_W = W, psi_W = c(0.25, 0),
                                                 sigma2_eps = 0.3, seed = -17L)))
stopifnot(identical(mixed$truth$psi_W, c(0.25, 0, 0.25)),
          identical(state, .Random.seed))
write_case(mixed, "mixed")

refuses <- function(...) inherits(tryCatch(simulate_unit_trait(...), error = identity), "error")
stopifnot(refuses(n_units = 0L), refuses(n_obs_per_unit = 0L), refuses(n_traits = 0L),
          refuses(n_traits = 3L, sigma2_eps = c(0.2, 0.3)),
          refuses(n_traits = 3L, alpha = c(1, 2)),
          refuses(n_traits = 3L, Lambda_B = matrix(0, 2L, 1L)))
cat("Pinned R unit simulator: 1,074 ordered values, six rejected designs and unchanged RNG state.\n")
