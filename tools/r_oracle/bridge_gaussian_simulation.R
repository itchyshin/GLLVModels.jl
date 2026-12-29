library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
args <- commandArgs(TRUE)
out <- args[[1L]]
embedded <- length(args) > 1L
if (embedded) {
  stopifnot(length(args) %in% c(4L, 5L))
  options(gllvmTMB.julia_project = args[[2L]],
          gllvmTMB.GLLVModels.jl.path = args[[3L]],
          gllvmTMB.julia_home = args[[4L]])
}
wide_verb <- if ("--responses" %in% args) "responses" else "traits"
for (tag in c("complete", "masked")) {
  input <- function(k) as.matrix(read.table(file.path(out, paste0(tag, "-", k, ".tsv"))))
  responses <- as.vector(input("responses"))
  units <- as.vector(input("units"))
  y <- input("y")
  dimnames(y) <- list(responses, units)
  p <- nrow(y)
  n <- ncol(y)
  if (embedded && tag == "complete") {
    data <- data.frame(unit = units, t(y), check.names = FALSE)
    formula <- as.formula(sprintf("%s(r3, r1, r4, r2) ~ 1 + latent(1 | unit, d = 1, unique = FALSE)",
                                  wide_verb))
    fit <- gllvmTMB(formula, data, unit = "unit", engine = "julia")
  } else {
    # Use the actual Julia fit to isolate the post-fit mask from any
    # difference in how the two formula routes estimate masked intercepts.
    payload <- list(
      family = "gaussian", trait_names = responses, unit_names = units,
      n_units = n, n_traits = p, alpha = as.vector(input("alpha")),
      loadings = input("loadings"), scores = input("scores"),
      sigma_eps = as.numeric(input("sigma")), bridge_input = list(y = y),
      response_mask = !is.na(y),
      long_index = cbind(trait = rep(seq_len(p), n), unit = rep(seq_len(n), each = p))
    )
    fit <- structure(gllvmTMB:::.gllvm_julia_normalise_result(payload), class = c("gllvmTMB_julia", "list"))
  }
  stopifnot(inherits(fit, "gllvmTMB_julia"))
  set.seed(19L)
  before <- .Random.seed
  simulated <- simulate(fit, nsim = 3L, seed = 104L)
  stopifnot(identical(.Random.seed, before),
            identical(colnames(simulated), paste0("sim_", 1:3)),
            identical(simulated[, 1L, drop = FALSE], simulate(fit, seed = 104L)),
            inherits(tryCatch(simulate(fit, condition_on_RE = FALSE), error = identity), "error"))
  write.table(cbind(rownames(simulated), as.data.frame(simulated)),
              file.path(out, paste0(tag, "-r-simulation.tsv")),
              sep = "\t", row.names = FALSE, col.names = FALSE, quote = FALSE, na = "NA")
  for (scale in c("uniform", "normal")) {
    rank <- residuals(fit, type = "simulation_rank", seed = 104L, nsim = 3L, scale = scale)
    stopifnot(identical(.Random.seed, before), nrow(rank) == sum(!is.na(y)),
              identical(rank$.row, which(!is.na(as.vector(y)))))
    write.table(rank[, c(".row", "trait", "unit", "status", "u", "residual")],
                file.path(out, paste0(tag, "-r-rank-", scale, ".tsv")),
                sep = "\t", row.names = FALSE, col.names = FALSE, quote = FALSE)
  }
}
cat("Pinned R Gaussian conditional simulation and rank residual reference passed.\n")
