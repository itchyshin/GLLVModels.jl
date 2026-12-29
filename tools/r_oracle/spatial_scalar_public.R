# Rscript --vanilla spatial_scalar_public.R ASSET_DIR OUTPUT_DIR
library(gllvmTMB)
args <- commandArgs(TRUE)
stopifnot(length(args) == 2L)
dir.create(args[[2L]], showWarnings = FALSE, recursive = TRUE)
options(gllvmTMB.quiet_grammar_notes = FALSE)

asset <- function(name) {
  read.csv(file.path(args[[1L]], paste0("spatial-", name, ".csv")))
}
save_table <- function(x, name) {
  write.table(x, file.path(args[[2L]], paste0(name, ".tsv")),
              sep = "\t", row.names = FALSE, quote = FALSE)
}
wide <- asset("panel")
nodes <- as.matrix(asset("nodes"))
triangles <- as.matrix(asset("triangles"))
geometry <- fmesher::fm_rcdt_2d_inla(loc = nodes, tv = triangles,
    extend = FALSE, refine = FALSE, delaunay = FALSE)
stopifnot(identical(as.integer(geometry$graph$tv), as.integer(triangles)))

labels <- c("t1", "t2", "t3")
modern <- "responses" %in% getNamespaceExports("gllvmTMB")
label <- if (modern) "response" else "trait"
helper <- if (modern) "responses" else "traits"
long_panel <- function(wide) {
  out <- reshape(wide, varying = labels, v.names = "value", idvar = "unit",
                 timevar = label, times = labels, direction = "long")
  out[[label]] <- factor(out[[label]], levels = labels)
  out[order(match(out$unit, wide$unit), out[[label]]), ]
}
data <- long_panel(wide)
mesh <- make_mesh(data, c("x", "y"), mesh = geometry)
A <- as.matrix(mesh$A_st)[match(wide$unit, data$unit), , drop = FALSE]
unit_covariance <- function(kappa) {
  Q <- as.matrix(kappa^4 * mesh$spde$c0 + 2 * kappa^2 * mesh$spde$g1 + mesh$spde$g2)
  A %*% solve(Q, t(A))
}
V <- unit_covariance(4)
L <- t(chol((V + t(V)) / 2 + diag(1e-9, nrow(V))))
set.seed(8134L)
n <- nrow(wide)
p <- length(labels)
values <- L %*% matrix(rnorm(n * p), n, p) / 0.14 +
  matrix(rnorm(n * p, sd = 0.20), n, p) + outer(rep(1, n), c(.3, -.5, .7))
wide[labels] <- as.data.frame(values)
data <- long_panel(wide)
save_table(wide, "panel")

control <- gllvmTMBcontrol(n_init = 8L, se = TRUE, optimizer = "optim",
    optArgs = list(method = "BFGS", control = list(reltol = 1e-13, maxit = 2000)),
    optimizer_passes = 3L)
fit_term <- function(term, layout) {
  lhs <- if (layout == "wide") sprintf("%s(t1, t2, t3) ~ 1", helper) else
    sprintf("value ~ 0 + %s", label)
  call <- list(as.formula(paste(lhs, term, sep = " + ")),
               if (layout == "wide") wide else data)
  if (layout == "long") call[[label]] <- label
  deprecated <- character()
  fit <- withCallingHandlers(
    do.call(gllvmTMB, c(call, list(unit = "unit", family = gaussian(), control = control,
                                 silent = TRUE))),
    warning = function(w) {
      if (grepl("is soft-deprecated", conditionMessage(w), fixed = TRUE)) {
        deprecated <<- c(deprecated, conditionMessage(w))
        invokeRestart("muffleWarning")
      }
    }
  )
  list(fit = fit, deprecated = deprecated)
}
predictions <- function(fit, fixed = FALSE) {
  out <- if (fixed) predict(fit, re_form = ~0) else predict(fit)
  out <- out[c("unit", label, "est")]
  names(out)[2L] <- "response"
  out[order(out$unit, out$response), ]
}
check_alias <- function(reference, alias, name, replacement, first_use) {
  stopifnot(reference$fit$opt$convergence == 0L, alias$fit$opt$convergence == 0L,
            length(alias$deprecated) == as.integer(first_use),
            all(grepl(name, alias$deprecated, fixed = TRUE)),
            all(grepl(replacement, alias$deprecated, fixed = TRUE)),
            isTRUE(all.equal(reference$fit$opt$par, alias$fit$opt$par, tolerance = 1e-8)),
            identical(nobs(reference$fit), nobs(alias$fit)),
            isTRUE(all.equal(predictions(reference$fit), predictions(alias$fit), tolerance = 1e-8)))
}
for (layout in c("wide", "long")) {
  bar <- if (layout == "wide") "1 | coords" else sprintf("0 + %s | coords", label)
  common <- fit_term(sprintf("spatial_indep(%s, mesh = mesh, common = TRUE)", bar), layout)
  scalar <- fit_term(sprintf("spatial_scalar(%s, mesh = mesh)", bar), layout)
  indep <- fit_term(sprintf("spatial_indep(%s, mesh = mesh)", bar), layout)
  unique <- fit_term(sprintf("spatial_unique(%s, mesh = mesh)", bar), layout)
  check_alias(common, scalar, "spatial_scalar", "spatial_indep", layout == "wide")
  check_alias(indep, unique, "spatial_unique", "*_indep", layout == "wide")
  stopifnot(length(common$deprecated) == 0L, length(indep$deprecated) == 0L)
  fit <- common$fit
  ll <- logLik(fit)
  kappa <- fit$report$kappa
  log_tau <- fit$report$log_tau_spde
  sigma2 <- fit$report$sigma_eps[[1L]]^2
  stopifnot(nobs(fit) == n * p, attr(ll, "df") == p + 3L,
            isTRUE(fit$sd_report$pdHess), length(unique(log_tau)) == 1L,
            1 < kappa, kappa < 12, sigma2 > .01)
  U <- exp(-2 * log_tau[[1L]]) * unit_covariance(kappa)
  stopifnot(min(diag(U)) > .01)
  save_table(data.frame(loglik = as.numeric(ll), nobs = nobs(fit), df = attr(ll, "df"),
                        kappa = kappa, sigma2 = sigma2, tau = exp(log_tau[[1L]])), paste0(layout, "-fit"))
  save_table(as.data.frame(kronecker(U, diag(p))), paste0(layout, "-covariance"))
  pred <- predictions(fit)
  pred$fixed <- predictions(fit, fixed = TRUE)$est
  stopifnot(!anyDuplicated(pred[1:2]))
  save_table(pred, paste0(layout, "-prediction"))
  cat(layout, "alias warnings:", length(scalar$deprecated), length(unique$deprecated), "\n")
  cat(scalar$deprecated, "\n", unique$deprecated, "\n")
}

failure <- tryCatch(fit_term("spatial_indep(1 + x | coords, mesh = mesh, common = TRUE)",
                             "wide"), error = identity)
stopifnot(inherits(failure, "error"), grepl("intercept-only", conditionMessage(failure)))
