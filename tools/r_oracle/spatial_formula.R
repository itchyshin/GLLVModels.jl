# Rscript --vanilla spatial_formula.R ASSET_DIR OUTPUT_DIR
library(gllvmTMB)
args <- commandArgs(TRUE)
dir.create(args[[2L]], showWarnings = FALSE, recursive = TRUE)
read_fixture <- function(name) read.csv(file.path(args[[1L]], paste0("spatial-", name, ".csv")))
write_fixture <- function(x, name) {
  write.table(x, file.path(args[[2L]], paste0(name, ".tsv")),
              sep = "\t", row.names = FALSE, quote = FALSE)
}
wide <- read_fixture("panel")
nodes <- as.matrix(read_fixture("nodes"))
triangles <- as.matrix(read_fixture("triangles"))
geometry <- fmesher::fm_rcdt_2d_inla(loc = nodes, tv = triangles,
    extend = FALSE, refine = FALSE, delaunay = FALSE)
stopifnot(identical(as.integer(geometry$graph$tv), as.integer(triangles)))
responses_in_data <- c("t1", "t2", "t3")
modern <- "responses" %in% getNamespaceExports("gllvmTMB")
label <- if (modern) "response" else "trait"
data <- reshape(wide, varying = responses_in_data, v.names = "value",
                idvar = "unit", timevar = label, times = responses_in_data, direction = "long")
data[[label]] <- factor(data[[label]], levels = responses_in_data)
data <- data[order(match(data$unit, wide$unit), data[[label]]), ]
mesh <- make_mesh(data, c("x", "y"), mesh = geometry)
control <- gllvmTMBcontrol(n_init = 8L, se = TRUE, optimizer = "optim",
    optArgs = list(method = "BFGS", control = list(reltol = 1e-13, maxit = 2000)),
    optimizer_passes = 3L)
# The rank-one fixture has a shallow range direction after the other
# parameters settle. Use tighter outer controls to compare covariance at
# similarly optimized points across the two installed runtimes.
latent_control <- gllvmTMBcontrol(n_init = 12L, se = TRUE, optimizer = "optim",
    optArgs = list(method = "BFGS", control = list(reltol = 1e-16, maxit = 4000)),
    optimizer_passes = 8L)
for (mode in c("indep", "dep", "latent")) {
  options <- if (mode == "latent") ", d = 1, unique = FALSE" else ""
  for (layout in c("long", "wide")) {
    if (layout == "long") {
      formula <- sprintf("value ~ 0 + %s + spatial_%s(0 + %s | coords, mesh = mesh, rho = 1%s)",
                         label, mode, label, options)
      call <- list(as.formula(formula), data)
      call[[label]] <- label
    } else {
      helper <- if (modern) "responses" else "traits"
      formula <- sprintf("%s(t1, t2, t3) ~ 1 + spatial_%s(1 | coords, mesh = mesh, rho = 1%s)",
                         helper, mode, options)
      call <- list(as.formula(formula), wide)
    }
    fit <- do.call(gllvmTMB, c(call, list(unit = "unit", family = gaussian(),
                                         control = if (mode == "latent") latent_control else control,
                                         silent = TRUE)))
    stopifnot(fit$opt$convergence == 0L, nobs(fit) == 48L)
    fit_ll <- logLik(fit)
    tag <- paste(mode, layout, sep = "-")
    pred <- predict(fit)
    actual_label <- if ("response" %in% names(pred)) "response" else "trait"
    pred <- pred[c("unit", actual_label, "est")]
    names(pred)[2L] <- "response"
    stopifnot(nrow(pred) == 48L, !anyDuplicated(pred[1:2]))
    write_fixture(pred, paste0(tag, "-prediction"))

    observed <- vcov(fit)
    correlation <- vcov(fit, corr = TRUE)
    stopifnot(all(is.finite(observed)), isTRUE(fit$sd_report$pdHess),
              all(endsWith(colnames(observed), responses_in_data)),
              identical(rownames(observed), colnames(observed)))
    with_se <- predict(fit, se.fit = TRUE)
    fixed_se <- predict(fit, re_form = ~0, se.fit = TRUE)
    stopifnot(identical(with_se$se.fit, fixed_se$se.fit),
              identical(with_se$est, pred$est),
              max(abs(with_se$se.fit - sqrt(diag(observed))[match(pred$response, responses_in_data)])) < 1e-12)
    write_fixture(data.frame(pred[c("unit", "response")], se_fit = with_se$se.fit),
                  paste0(tag, "-training-se"))
    write_fixture(as.data.frame(observed), paste0(tag, "-fixed-vcov"))
    write_fixture(as.data.frame(correlation), paste0(tag, "-fixed-correlation"))

    terms <- names(coef(fit))
    default_ci <- confint(fit, parm = "b_fix[1]", level = .9)
    numeric_ci <- confint(fit, parm = c(3, 1, 3), level = .9, method = "wald")
    wald <- confint(fit, parm = c("b_fix[3]", "b_fix[1]", "b_fix[3]"), level = .9, method = "wald")
    wald_all <- confint(fit, level = .9, method = "wald")
    stopifnot(identical(rownames(default_ci), "b_fix[1]"),
              identical(rownames(wald), c("b_fix[1]", "b_fix[3]")),
              identical(rownames(numeric_ci), terms[c(3, 1, 3)]),
              identical(rownames(wald_all), terms))
    profile_index <- which(names(fit$opt$par) == "b_fix")[1L]
    trace <- TMB::tmbprofile(fit$tmb_obj, name = profile_index,
       ystep = .5, ytol = stats::qchisq(.9, 1)/2 + 1, trace = FALSE)
    write_fixture(data.frame(coordinate = trace[[1]], nll = trace$value), paste0(tag, "-profile-trace"))
    write_fixture(data.frame(target=rownames(default_ci), lower=default_ci[,1], upper=default_ci[,2],
                              estimate=fit$opt$par[profile_index], nll=fit$opt$objective),
                  paste0(tag, "-profile-ci"))
    write_fixture(data.frame(target=rownames(wald_all), lower=wald_all[,1], upper=wald_all[,2]),
                  paste0(tag, "-wald-ci"))

    if (mode == "latent" && layout == "wide") {
      unusable <- fit
      unusable$sd_report$pdHess <- FALSE
      stopifnot(all(is.na(suppressWarnings(vcov(unusable)))),
                all(is.na(suppressWarnings(predict(unusable, se.fit = TRUE)$se.fit))))
    }

    grid <- data.frame(unit = c("s1", "interior", "outside", "interior", "s1"),
                       x = c(0, .22, 3, .22, .22), y = c(0, .32, 3, .32, .32),
                       est = -999)
    grid$trait <- grid$response <- c("t1", "t2", "t3", "t1", "t1")
    read_prediction <- function(args, warning_class = character()) {
      warnings <- character()
      out <- suppressMessages(withCallingHandlers(do.call(predict, c(list(object = fit), args)),
        warning = function(w) {
          warnings <<- c(warnings, class(w)[1L])
          invokeRestart("muffleWarning")
        }))
      stopifnot(identical(warnings, warning_class))
      out$est
    }
    fresh <- read_prediction(list(newdata = grid), "gllvmTMB_predict_newdata_outside_mesh")
    fixed <- read_prediction(list(newdata = grid, re_form = ~0, type = "response"))
    coords_only <- grid[, setdiff(names(grid), "unit"), drop = FALSE]
    stopifnot(identical(fresh, read_prediction(list(newdata = coords_only),
                        "gllvmTMB_predict_newdata_outside_mesh")))
    without_xy <- grid[, setdiff(names(grid), c("x", "y")), drop = FALSE]
    stopifnot(identical(fixed, read_prediction(list(newdata = without_xy),
                        "gllvmTMB_predict_newdata_re_dropped")))
    stopifnot(fresh[3L] == fixed[3L], fresh[4L] == fresh[5L])
    failed <- tryCatch(predict(fit, newdata = grid, se.fit = TRUE), error = identity)
    stopifnot(inherits(failed, "gllvmTMB_predict_se_newdata_unsupported"))
    write_fixture(data.frame(fresh, fixed), paste0(tag, "-fresh"))
    kappa <- as.numeric(fit$report$kappa)
    A <- as.matrix(mesh$A_st)[match(wide$unit, data$unit), , drop = FALSE]
    Q <- as.matrix(kappa^4 * mesh$spde$c0 + 2 * kappa^2 * mesh$spde$g1 + mesh$spde$g2)
    spatial_covariance <- A %*% solve(Q, t(A))
    response_covariance <- if (mode == "indep") {
      diag(exp(-2 * fit$report$log_tau_spde))
    } else {
      tcrossprod(as.matrix(fit$report$Lambda_spde))
    }
    write_fixture(as.data.frame(kronecker(spatial_covariance, response_covariance)),
                  paste0(tag, "-covariance"))
    write_fixture(data.frame(loglik = as.numeric(fit_ll), measured = nobs(fit),
                             df = attr(fit_ll, "df"), kappa = as.numeric(fit$report$kappa),
                             variance = fit$report$sigma_eps[[1L]]^2),
                  paste0(tag, "-fit"))
  }
}

# Exercise the public unified marker after producing the explicit-mode receipts.
fit_unified <- function(term, layout = "long", selected_control = control) {
  if (layout == "long") {
    call <- list(as.formula(sprintf("value ~ 0 + %s + %s", label, term)), data)
    call[[label]] <- label
  } else {
    helper <- if (modern) "responses" else "traits"
    call <- list(as.formula(sprintf("%s(t1, t2, t3) ~ 1 + %s", helper, term)), wide)
  }
  suppressWarnings(do.call(gllvmTMB, c(call, list(unit = "unit", family = gaussian(),
    control = selected_control, silent = TRUE))))
}
unified_predictions <- function(fit, fixed = FALSE) {
  out <- if (fixed) predict(fit, re_form = ~0) else predict(fit)
  key <- if ("response" %in% names(out)) "response" else "trait"
  out <- out[c("unit", key, "est")]
  names(out)[2L] <- "response"
  out[order(out$unit, out$response), ]
}
for (mode in c("indep", "dep", "latent", "diag")) {
  f <- fit_unified(sprintf("spatial(0 + %s | coords, mesh = mesh, mode = '%s')", label, mode),
      selected_control = if (mode == "latent") latent_control else control)
  reference <- if (mode == "diag") "indep" else mode
  tag <- paste0(reference, "-long")
  exact <- read.delim(file.path(args[[2L]], paste0(tag, "-fit.tsv")))
  exact_pred <- read.delim(file.path(args[[2L]], paste0(tag, "-prediction.tsv")))
  exact_pred <- exact_pred[order(exact_pred$unit, exact_pred$response), ]
  pred <- unified_predictions(f)
  stopifnot(f$opt$convergence == 0L, nobs(f) == exact$measured,
            abs(as.numeric(suppressWarnings(logLik(f))) - exact$loglik) < 1e-7,
            identical(as.character(pred$unit), exact_pred$unit),
            identical(as.character(pred$response), exact_pred$response),
            max(abs(pred$est - exact_pred$est)) < 1e-5)
}
for (layout in c("wide", "long")) {
  f <- fit_unified("spatial(1 | unit, mesh = mesh)", layout)
  explicit <- fit_unified("spatial(1 | unit, mesh = mesh, mode = 'scalar')", layout)
  ll <- suppressWarnings(logLik(f))
  stopifnot(f$opt$convergence == 0L, explicit$opt$convergence == 0L, nobs(f) == 48L,
            abs(as.numeric(ll - suppressWarnings(logLik(explicit)))) < 1e-8,
            max(abs(unified_predictions(f)$est - unified_predictions(explicit)$est)) < 1e-8)
  tag <- paste0("unified-scalar-", layout)
  write_fixture(unified_predictions(f), paste0(tag, "-prediction"))
  write_fixture(data.frame(loglik = as.numeric(ll), measured = nobs(f), df = attr(ll, "df"),
                           kappa = as.numeric(f$report$kappa),
                           variance = f$report$sigma_eps[[1L]]^2,
                           field_precision = f$report$log_tau_spde[[1L]]), paste0(tag, "-fit"))
}
for (mode in c("indep", "dep", "latent")) {
  failure <- tryCatch(fit_unified(sprintf("spatial(1 | unit, mesh = mesh, mode = '%s')", mode), "wide"),
                      error = identity)
  stopifnot(inherits(failure, "error"), grepl("degenerate when LHS is", conditionMessage(failure)))
}
for (term in c(sprintf("spatial(0 + %s | coords, mesh = mesh)", label),
               sprintf("spatial(0 + %s | coords, mesh = mesh, mode = 'scalar')", label))) {
  stopifnot(inherits(tryCatch(fit_unified(term), error = identity), "error"))
}

# A nondefault rank changes the number of estimated loadings.
rank_two <- fit_unified(sprintf("spatial(0 + %s | coords, mesh = mesh, mode = 'latent', d = 2)", label),
                        selected_control = latent_control)
rank_two_ll <- suppressWarnings(logLik(rank_two))
rank_two_kappa <- as.numeric(rank_two$report$kappa)
rank_two_loadings <- as.matrix(rank_two$report$Lambda_spde)
stopifnot(rank_two$opt$convergence == 0L, identical(dim(rank_two_loadings), c(3L, 2L)))
rank_two_A <- as.matrix(mesh$A_st)[match(wide$unit, data$unit), , drop = FALSE]
rank_two_Q <- as.matrix(rank_two_kappa^4 * mesh$spde$c0 +
    2 * rank_two_kappa^2 * mesh$spde$g1 + mesh$spde$g2)
rank_two_V <- rank_two_A %*% solve(rank_two_Q, t(rank_two_A))
write_fixture(data.frame(loglik = as.numeric(rank_two_ll), measured = nobs(rank_two),
                         df = attr(rank_two_ll, "df")), "unified-latent-rank-two-fit")
write_fixture(as.data.frame(kronecker(rank_two_V, tcrossprod(rank_two_loadings))),
              "unified-latent-rank-two-covariance")
write_fixture(unified_predictions(rank_two), "unified-latent-rank-two-prediction")

# An informative shared-variance control. The original panel is nearly flat
# in this model's spatial scale and range. Generate one labelled data set
# from a finite-range Gaussian field, then use those exact rows in Julia.
A_scalar <- as.matrix(mesh$A_st)[match(wide$unit, data$unit), , drop = FALSE]
kappa_scalar <- 4
Q_scalar <- as.matrix(kappa_scalar^4 * mesh$spde$c0 +
                     2 * kappa_scalar^2 * mesh$spde$g1 + mesh$spde$g2)
V_scalar <- A_scalar %*% solve(Q_scalar, t(A_scalar))
L_scalar <- t(chol((V_scalar + t(V_scalar)) / 2 + diag(1e-9, nrow(V_scalar))))
set.seed(8134L)
values <- L_scalar %*% matrix(rnorm(48L), 16L, 3L) / 0.14 +
  matrix(rnorm(48L, sd = 0.20), 16L, 3L) + outer(rep(1, 16L), c(.3, -.5, .7))
wide[responses_in_data] <- as.data.frame(values)
data <- reshape(wide, varying = responses_in_data, v.names = "value",
                idvar = "unit", timevar = label, times = responses_in_data, direction = "long")
data[[label]] <- factor(data[[label]], levels = responses_in_data)
data <- data[order(match(data$unit, wide$unit), data[[label]]), ]
write_fixture(wide, "informative-scalar-panel")
for (layout in c("wide", "long")) {
  fit <- fit_unified("spatial(1 | unit, mesh = mesh)", layout)
  kappa <- as.numeric(fit$report$kappa)
  log_tau <- fit$report$log_tau_spde
  sigma2 <- fit$report$sigma_eps[[1L]]^2
  stopifnot(fit$opt$convergence == 0L, isTRUE(fit$sd_report$pdHess),
            1 < kappa, kappa < 12, sigma2 > 0.01, length(unique(log_tau)) == 1L)
  Q <- as.matrix(kappa^4 * mesh$spde$c0 + 2 * kappa^2 * mesh$spde$g1 + mesh$spde$g2)
  V <- exp(-2 * log_tau[1L]) * A_scalar %*% solve(Q, t(A_scalar))
  ll <- logLik(fit)
  tag <- paste0("informative-scalar-", layout)
  write_fixture(data.frame(loglik = as.numeric(ll), measured = nobs(fit),
                           df = attr(ll, "df"), kappa = kappa, variance = sigma2),
                paste0(tag, "-fit"))
  pred <- unified_predictions(fit)
  pred$fixed <- unified_predictions(fit, fixed = TRUE)$est
  write_fixture(pred, paste0(tag, "-prediction"))
  write_fixture(as.data.frame(kronecker(V, diag(3L))), paste0(tag, "-covariance"))
}
