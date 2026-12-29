# Rscript --vanilla spatial_simulation.R ASSETS UNIQUE_ORACLE OUTPUT [PLOT_DIR|- [COVARIANCE_DIR]]
library(gllvmTMB)
args <- commandArgs(TRUE)
stopifnot(length(args) %in% 3L:5L)
plot_oracle <- length(args) >= 4L && args[[4L]] != "-"
covariance_oracle <- length(args) == 5L
if (plot_oracle) source("tools/r_oracle/spatial_predictive.R")
if (covariance_oracle) source("tools/r_oracle/spatial_covariance.R")
dir.create(args[[3L]], recursive = TRUE, showWarnings = FALSE)
asset <- function(name) read.csv(file.path(args[[1L]], paste0("spatial-", name, ".csv")))
write_table <- function(x, name) {
  write.table(x, file.path(args[[3L]], paste0(name, ".tsv")),
              sep = "\t", row.names = FALSE, quote = FALSE)
}
nodes <- as.matrix(asset("nodes"))
triangles <- as.matrix(asset("triangles"))
geometry <- fmesher::fm_rcdt_2d_inla(loc = nodes, tv = triangles,
                                     extend = FALSE, refine = FALSE, delaunay = FALSE)
panel <- read.delim(file.path(args[[2L]], "informative-panel.tsv"))
labels <- paste0("t", 1:4)
label <- if ("responses" %in% getNamespaceExports("gllvmTMB")) "response" else "trait"
data <- reshape(panel, varying = labels, v.names = "value", idvar = "unit",
                timevar = label, times = labels, direction = "long")
data[[label]] <- factor(data[[label]], levels = labels)
data <- data[order(match(data$unit, panel$unit), data[[label]]), ]
mesh <- make_mesh(data, c("x", "y"), mesh = geometry)
control <- gllvmTMBcontrol(n_init = 3L, se = FALSE, optimizer = "optim",
    optArgs = list(method = "BFGS", control = list(reltol = 1e-13, maxit = 1600)),
    optimizer_passes = 3L)
grid <- data.frame(unit = c("s2", "interior", "s1", "s2"),
                   response = c("t1", "t3", "t2", "t1"),
                   x = c(panel$x[2L], 0.22, panel$x[1L], panel$x[2L]),
                   y = c(panel$y[2L], 0.32, panel$y[1L], panel$y[2L]))
write_table(grid, "grid")
grid[[label]] <- grid$response
seed <- 584L

for (mode in c("indep", "scalar", "dep", "latent", "unique")) {
  term <- if (mode == "scalar") {
    "spatial(1 | unit, mesh = mesh)"
  } else {
    name <- if (mode == "unique") "latent" else mode
    extra <- if (mode == "unique") ", unique = TRUE" else ""
    sprintf("spatial(0 + %s | coords, mesh = mesh, mode = '%s'%s)", label, name, extra)
  }
  formula <- as.formula(sprintf("value ~ 0 + %s + %s", label, term))
  call <- list(formula, data, unit = "unit", control = control, silent = TRUE)
  call[[label]] <- label
  fit <- do.call(gllvmTMB, call)
  stopifnot(fit$opt$convergence == 0L)
  fitted <- fit$report
  td <- fit$tmb_data
  p <- length(labels)
  tau <- if (td$spde_lv_k == 0L || mode == "unique") {
    rep_len(exp(fitted$log_tau_spde), p)
  } else {
    rep(Inf, p)
  }
  lambda <- if (td$spde_lv_k > 0L) fitted$Lambda_spde else matrix(0, p, 0)
  write_table(data.frame(response = labels, beta = as.numeric(coef(fit)), tau = tau,
                         kappa = fitted$kappa, variance = fitted$sigma_eps[[1L]]^2,
                         lambda), paste0(mode, "-parameters"))
  predicted <- predict(fit)
  stopifnot(identical(as.character(predicted$unit), as.character(data$unit)),
            identical(as.character(predicted[[label]]), as.character(data[[label]])))
  conditional <- simulate(fit, nsim = 2L, seed = seed, condition_on_RE = TRUE)
  marginal <- simulate(fit, nsim = 2L, seed = seed)
  sigma <- fitted$sigma_eps[[1L]]
  set.seed(seed)
  noise <- matrix(rnorm(length(conditional), sd = sigma), nrow(conditional))
  stopifnot(max(abs(conditional - (predicted$est + noise))) < 1e-12)
  stopifnot(max(abs(conditional - marginal)) > 1e-3)
  stopifnot(identical(marginal[, 1L], simulate(fit, seed = seed)[, 1L]))

  kappa <- fitted$kappa
  Q <- as.matrix(kappa^4 * td$spde_M0 + 2 * kappa^2 * td$spde_M1 + td$spde_M2)
  U <- chol(Q)
  row_response <- td$trait_id + 1L
  member <- cbind(seq_along(row_response), row_response)
  set.seed(seed)
  mesh_draws <- function(count) {
    if (count == 0L) return(matrix(0, ncol(td$A_proj), 0L))
    backsolve(U, matrix(rnorm(nrow(Q) * count), nrow(Q), count))
  }
  reference <- replicate(2L, {
    layout <- as.numeric(coef(fit))[row_response]
    if (all(is.finite(tau))) {
      diagonal_fields <- sweep(mesh_draws(p), 2L, tau, "/")
      layout <- layout + as.matrix(td$A_proj %*% diagonal_fields)[member]
    }
    if (ncol(lambda) > 0L) {
      shared_fields <- td$A_proj %*% mesh_draws(ncol(lambda))
      layout <- layout + rowSums(as.matrix(shared_fields) * lambda[row_response, , drop = FALSE])
    }
    layout + rnorm(length(layout), sd = sigma)
  })
  stopifnot(max(abs(reference - marginal)) < 2e-12)
  write_table(data.frame(unit = predicted$unit, response = predicted[[label]],
                         observed = data$value, mean = predicted$est),
              paste0(mode, "-rows"))
  write_table(conditional, paste0(mode, "-conditional"))
  write_table(marginal, paste0(mode, "-marginal"))

  if (mode == "unique") {
    exact <- residuals(fit, scale = "uniform")
    full <- residuals(fit, type = "simulation_rank", nsim = 9L, seed = seed, scale = "uniform")
    rank_call <- list(fit, type = "simulation_rank", ndraws = 9L, seed = seed, scale = "uniform")
    rank_call$trait <- "t3"
    selected <- do.call(residuals, rank_call)
    unconditional <- residuals(fit, type = "simulation_rank", nsim = 9L, seed = seed,
                               condition_on_RE = FALSE)
    stopifnot(max(abs(full$u[selected$.row] - selected$u)) > 1e-3)
    refs <- list(exact = exact, full = full, selected = selected, unconditional = unconditional)
    for (name in names(refs)) {
      result <- refs[[name]]
      key <- if ("response" %in% names(result)) "response" else "trait"
      write_table(data.frame(row = result$.row, response = result[[key]],
                             observed = result$observed, u = result$u,
                             residual = result$residual, status = result$status),
                  paste0("unique-residual-", name))
    }
    fresh <- suppressMessages(predict(fit, newdata = grid))
    set.seed(seed)
    noise <- matrix(rnorm(2L * nrow(grid), sd = sigma), nrow(grid))
    conditional_grid <- suppressMessages(simulate(fit, nsim = 2L, seed = seed,
                                                   newdata = grid, condition_on_RE = TRUE))
    marginal_grid <- suppressMessages(simulate(fit, nsim = 2L, seed = seed, newdata = grid))
    stopifnot(identical(conditional_grid, marginal_grid),
              max(abs(conditional_grid - (fresh$est + noise))) < 1e-12)
    write_table(conditional_grid, "unique-fresh")
    if (plot_oracle) write_spatial_predictive_oracle(fit, args[[4L]], seed)
  }
  if (covariance_oracle) write_spatial_covariance_oracle(fit, mode, args[[5L]])
  cat(mode, "matched rows, seeded draws and conditioning\n")
}
