# Pass output, bridge_postfit fixtures, Julia project, GLLVModels checkout,
# and Julia's bin directory. Add --responses for the R naming candidate.
library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
args <- commandArgs(TRUE)
out <- args[[1L]]
fixtures <- args[[2L]]
options(gllvmTMB.julia_project = args[[3L]],
        gllvmTMB.GLLVModels.jl.path = args[[4L]],
        gllvmTMB.julia_home = args[[5L]])
wide <- if ("--responses" %in% args) "responses" else "traits"
RNGkind("Mersenne-Twister", "Inversion", "Rejection")

grid <- c(0, 1e-20, .01, .3, 1, 4.3, 9.999999999999998, 10,
          10.000000000000002, 10.1, 12, 16, 23, 40, 100, 1e4, 2^31, 1e12)
rates <- rep(c(rep(grid, each = 4L), grid, rev(grid)), 30L)
for (seed in c(-7L, 0L, 1L, 13L, 104L, 119L, 1226L, 30001L)) {
  set.seed(seed)
  result <- rpois(length(rates), rates)
  following <- runif(32)
  writeLines(sprintf("%.17g\t%.17g", rates, as.double(result)),
             file.path(out, paste0("kernel-", seed, ".tsv")))
  writeLines(sprintf("%.17g", following), file.path(out, paste0("cursor-", seed, ".txt")))
}

for (tag in c("poisson", "poisson-masked")) {
  payload <- function(field) {
    as.matrix(read.table(file.path(fixtures, paste0(tag, "-payload-", field, ".tsv"))))
  }
  y <- payload("y")
  if (tag == "poisson-masked") y[payload("mask") == 0L] <- NA_real_
  dimnames(y) <- list(as.vector(payload("labels")), as.vector(payload("units")))
  y <- y[, sort(colnames(y))]
  data <- data.frame(unit = colnames(y), t(y), check.names = FALSE)
  formula <- as.formula(sprintf("%s(r3,r1,r4,r2) ~ 1 + latent(1 | unit, d=1, unique=FALSE)", wide))
  fit <- gllvmTMB(formula, data, unit = "unit", family = poisson(), engine = "julia",
                  missing = miss_control(response = "include"))
  stopifnot(inherits(fit, "gllvmTMB_julia"))
  fitted_rates <- fitted(fit)
  stopifnot(identical(dimnames(fitted_rates), dimnames(y)),
            any(fitted_rates < 10), any(fitted_rates >= 10))
  write.table(fitted_rates, file.path(out, paste0(tag, "-rates.tsv")), sep = "\t",
              row.names = FALSE, col.names = FALSE)

  set.seed(19L)
  state <- .Random.seed
  sims <- simulate(fit, nsim = 3L, seed = 104L)
  stopifnot(identical(.Random.seed, state),
            identical(sims[, 1L, drop = FALSE], simulate(fit, seed = 104L)),
            identical(as.vector(is.na(sims[, 1L])), as.vector(is.na(y))))
  write.table(cbind(rownames(sims), as.data.frame(sims)),
              file.path(out, paste0(tag, "-draws.tsv")), sep = "\t",
              row.names = FALSE, col.names = FALSE, quote = FALSE)
  for (scale in c("uniform", "normal")) {
    rank <- residuals(fit, type = "simulation_rank", nsim = 3L, seed = 104L, scale = scale)
    stopifnot(identical(.Random.seed, state), identical(rank$.row, which(!is.na(as.vector(y)))))
    write.table(rank[, c(".row", "trait", "unit", "status", "u", "residual")],
                file.path(out, paste0(tag, "-rank-", scale, ".tsv")), sep = "\t",
                row.names = FALSE, col.names = FALSE, quote = FALSE)
  }
}
cat("R Poisson simulation and rank residuals passed genuine JuliaCall for complete and masked data.\n")
