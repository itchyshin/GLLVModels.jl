# Draw two Gaussian panels and fit the native gllvmTMB model on each panel.
# The same observations (including the row keys) are replayed in Julia.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
out <- args[[1L]]
ref_lib <- Sys.getenv("R_LIBS_USER")
stopifnot(nzchar(ref_lib))
library(gllvmTMB, lib.loc = ref_lib)
provenance <- read.dcf(file.path(find.package("gllvmTMB"), "build-provenance.dcf"))
stopifnot(provenance[1L, "GitSHA"] == "0e60c077003aec9b3b138ace1e6bfd416ac72031")
write_tsv <- function(x, path) {
  write.table(x, file.path(out, path), sep = "\t", quote = FALSE, row.names = FALSE)
}

draw_panel <- function(seed, times, cov, step_correlation) {
  set.seed(seed)
  n_times <- length(times)
  trait_names <- paste0("t", 1:3)
  b <- c(2.5, 3.0, 3.6)
  root_cov <- chol(cov)
  series_rows <- lapply(seq_len(40L), function(series) {
    state <- matrix(0, n_times, 3L)
    state[1L, ] <- rnorm(3L) %*% root_cov
    for (j in 2:n_times) {
      rho <- step_correlation(times[j] - times[j - 1L])
      state[j, ] <- rho * state[j - 1L, ] +
        sqrt(1 - rho^2) * (rnorm(3L) %*% root_cov)
    }
    y <- sweep(state, 2L, b, "+") + matrix(rnorm(n_times * 3L, sd = 0.4), n_times)
    data.frame(series = sprintf("s%02d", series),
      occasion = rep(times, 3L), trait = rep(trait_names, each = n_times),
      value = as.vector(y))
  })
  data <- do.call(rbind, series_rows)
  data$series <- factor(data$series)
  data$trait <- factor(data$trait, levels = trait_names)
  data
}

ar1 <- draw_panel(405L, seq_len(12L),
  tcrossprod(c(0.8, 0.5, -0.6)) + diag(c(0.3, 0.2, 0.25)), function(gap) 0.6^gap)
ou <- draw_panel(1461L, cumsum(c(0, rep(c(0.4, 1.1, 0.7), length.out = 11L))),
  matrix(c(0.9, 0.3, -0.2, 0.3, 0.7, 0.3, -0.2, 0.3, 0.8), 3L),
  function(gap) exp(-0.75 * gap))

record <- function(data, formula, id) {
  input_path <- paste0(id, "-input.tsv")
  write_tsv(data, input_path)
  data <- read.delim(file.path(out, input_path))
  data$series <- factor(data$series)
  data$trait <- factor(data$trait, levels = paste0("t", 1:3))
  fit <- gllvmTMB(formula, data = data, unit = "series", family = gaussian(),
    silent = TRUE, control = gllvmTMBcontrol(n_init = 1L, se = FALSE, optimizer = "optim",
      optArgs = list(method = "BFGS", control = list(reltol = 1e-15, maxit = 5000)),
      optimizer_passes = 3L))
  key <- c("series", "occasion", "trait")
  prediction <- predict(fit)
  stopifnot(nrow(prediction) == nrow(data), !anyDuplicated(prediction[key]))
  fit_info <- data.frame(logLik = as.numeric(logLik(fit)),
    convergence = fit$opt$convergence, time_value = extract_temporal(fit)$time$value,
    gradient_max = max(abs(fit$tmb_obj$gr(fit$opt$par))))
  print(fit_info)
  write_tsv(prediction[c(key, "est")], paste0(id, "-predict.tsv"))
  write_tsv(fit_info, paste0(id, "-fit.tsv"))
}

record(ar1, value ~ 0 + trait + temporal_latent(0 + trait | series,
  time = occasion, d = 1, unique = TRUE), "ar1-latent")
record(ou, value ~ 0 + trait + temporal_dep(0 + trait | series,
  time = occasion, structure = "ou"), "ou-dependent")
