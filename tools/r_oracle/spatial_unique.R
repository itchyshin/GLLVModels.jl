# Rscript --vanilla spatial_unique.R ASSET_DIR OUTPUT_DIR
library(gllvmTMB)
args <- commandArgs(TRUE)
dir.create(args[[2L]], showWarnings = FALSE, recursive = TRUE)
read_asset <- function(name) read.csv(file.path(args[[1L]], paste0("spatial-", name, ".csv")))
write_fixture <- function(x, name) {
  write.table(x, file.path(args[[2L]], paste0(name, ".tsv")),
              sep = "\t", row.names = FALSE, quote = FALSE)
}
base <- read_asset("panel")
nodes <- as.matrix(read_asset("nodes"))
triangles <- as.matrix(read_asset("triangles"))
geometry <- fmesher::fm_rcdt_2d_inla(loc = nodes, tv = triangles,
                                    extend = FALSE, refine = FALSE, delaunay = FALSE)
modern <- "responses" %in% getNamespaceExports("gllvmTMB")
label <- if (modern) "response" else "trait"
helper <- if (modern) "responses" else "traits"
long_panel <- function(wide, responses) {
  data <- reshape(wide, varying = responses, v.names = "value", idvar = "unit",
                  timevar = label, times = responses, direction = "long")
  data[[label]] <- factor(data[[label]], levels = responses)
  data[order(match(data$unit, wide$unit), data[[label]]), ]
}
precision <- function(mesh, kappa) {
  as.matrix(kappa^4 * mesh$spde$c0 + 2 * kappa^2 * mesh$spde$g1 + mesh$spde$g2)
}
base_long <- long_panel(base, paste0("t", 1:3))
base_mesh <- make_mesh(base_long, c("x", "y"), mesh = geometry)
A <- as.matrix(base_mesh$A_st)[match(base$unit, base_long$unit), , drop = FALSE]
spatial_cov <- A %*% solve(precision(base_mesh, 2.5), t(A))
L <- t(chol((spatial_cov + t(spatial_cov)) / 2 + diag(1e-9, nrow(A))))
loadings <- c(3, -3.6, 3.5, 1.9)
field_sd <- c(4, 4.5, 3, 4.9)
set.seed(438L)
N <- nrow(base)
signal <- L %*% matrix(rnorm(N * 4L), N, 4L) %*%
  chol(tcrossprod(loadings) + diag(field_sd^2)) +
  outer(rep(1, N), seq(-.6, .6, length.out = 4L))
replica <- base
replica$unit <- paste0(replica$unit, "_rep")
informative <- rbind(base, replica)
informative[paste0("t", 1:4)] <- as.data.frame(rbind(signal, signal) +
  matrix(rnorm(2L * N * 4L, sd = 0.25), 2L * N, 4L))
write_fixture(informative, "informative-panel")

control <- gllvmTMBcontrol(n_init = 2L, se = TRUE, optimizer = "optim",
    optArgs = list(method = "BFGS", control = list(reltol = 1e-13, maxit = 1200)),
    optimizer_passes = 2L)
boundary_control <- gllvmTMBcontrol(n_init = 12L, se = TRUE, optimizer = "optim",
    optArgs = list(method = "BFGS", control = list(reltol = 1e-16, maxit = 4000)),
    optimizer_passes = 8L)

predict_rows <- function(f, args = list()) {
  table <- suppressMessages(do.call(predict, c(list(object = f), args)))
  key <- if ("response" %in% names(table)) "response" else "trait"
  table <- table[, c("unit", key, "est")]
  names(table)[2L] <- "response"
  table
}

for (case in c("original", "informative")) {
  wide <- if (case == "original") base else informative
  labels <- setdiff(names(wide), c("unit", "x", "y"))
  p <- length(labels)
  data <- long_panel(wide, labels)
  mesh <- make_mesh(data, c("x", "y"), mesh = geometry)
  A <- as.matrix(mesh$A_st)[match(wide$unit, data$unit), , drop = FALSE]
  for (layout in c("wide", "long")) {
    if (layout == "long") {
      form <- sprintf("value ~ 0 + %s + spatial(0 + %s | coords, mesh = mesh, mode = 'latent', unique = TRUE)",
                      label, label)
      call <- list(as.formula(form), data)
      call[[label]] <- label
    } else {
      form <- sprintf("%s(%s) ~ 1 + spatial_latent(1 | coords, mesh = mesh, unique = TRUE)",
                      helper, paste(labels, collapse = ", "))
      call <- list(as.formula(form), wide)
    }
    selected_control <- if (case == "original") boundary_control else control
    f <- do.call(gllvmTMB, c(call, list(unit = "unit", control = selected_control, silent = TRUE)))
    ll <- suppressWarnings(logLik(f))
    stopifnot(f$opt$convergence == 0L, nobs(f) == nrow(data), attr(ll, "df") == 3L * p + 2L)
    tag <- paste(case, layout, sep = "-")
    write_fixture(data.frame(loglik = as.numeric(ll), nobs = nobs(f), df = attr(ll, "df"),
      kappa = f$report$kappa, variance = f$report$sigma_eps[[1L]]^2), paste0(tag, "-fit"))
    B <- tcrossprod(as.matrix(f$report$Lambda_spde)) + diag(exp(-2 * f$report$log_tau_spde), p)
    U <- A %*% solve(precision(mesh, f$report$kappa), t(A))
    write_fixture(as.data.frame(B), paste0(tag, "-response-cov"))
    write_fixture(as.data.frame(U), paste0(tag, "-unit-cov"))
    write_fixture(predict_rows(f), paste0(tag, "-training"))
    write_fixture(data.frame(response = labels, value = as.numeric(coef(f))), paste0(tag, "-fixed"))

    if (case == "informative" && layout == "long") {
      grid <- data.frame(unit = c("s2", "interior"), x = c(base$x[2L], 0.22),
                         y = c(base$y[2L], 0.32))
      grid$response <- grid$trait <- c("t1", "t3")
      fresh <- predict_rows(f, list(newdata = grid))
      fresh$fixed <- predict_rows(f, list(newdata = grid, re_form = ~0))$est
      write_fixture(fresh, "fresh")
      stopifnot(isTRUE(f$sd_report$pdHess))
      write_fixture(as.data.frame(vcov(f)), "fixed-vcov")
      write_fixture(as.data.frame(confint(f, parm = "b_fix[1]", level = .90, method = "wald")),
                    "fixed-wald")
      write_fixture(as.data.frame(confint(f, parm = "b_fix[1]", level = .90)), "fixed-profile")

      objective <- f$tmb_obj
      theta <- f$opt$par
      move <- function(name, displacement) {
        i <- which(names(theta) == name)[1L]
        replace(theta, i, theta[i] + displacement)
      }
      coordinates <- list(fit = theta, range = move("log_kappa_spde", 0.21),
                          diagonal = move("log_tau_spde", -0.18),
                          loading = move("theta_rr_spde_lv", 0.17),
                          fixed = move("b_fix", 0.29))
      out <- lapply(names(coordinates), function(name) {
        pars <- coordinates[[name]]
        nll <- objective$fn(pars)
        values <- objective$report()
        beta <- as.numeric(pars[names(pars) == "b_fix"])
        psi <- as.numeric(exp(-2 * values$log_tau_spde))
        loading <- as.numeric(values$Lambda_spde[, 1L])
        stopifnot(length(beta) == p, length(psi) == p, length(loading) == p)
        data.frame(point = name, response = labels, beta = beta, psi = psi, loading = loading,
                   kappa = as.numeric(values$kappa), variance = values$sigma_eps[[1L]]^2,
                   nll = as.numeric(nll))
      })
      write_fixture(do.call(rbind, out), "objective")
    }
  }
}
