## gllvmTMB Gaussian REML reference values for GLLVModels.jl tests.
## Run:
##   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript gllvmTMB_reml_models.R <output directory>
## The stored JSON keeps only the fields the tests read, and leaves out the three latent-only fits
## with several observations per unit, which have no counterpart in GLLVModels.jl.
suppressPackageStartupMessages({library(gllvmTMB); library(jsonlite)})
TMB::openmp(1)
out_dir <- commandArgs(TRUE)[1]
out <- file.path(out_dir, "gllvmTMB_reml_models.json")
t_all <- Sys.time()
traits <- paste0("t", 1:5)
p <- length(traits)
beta <- c(0.5, -0.3, 0.2, 0.8, -0.6)
LB <- matrix(c(0.9, 0.6, -0.5, 0.4, 0.3,  0, 0.7, 0.4, -0.3, 0.5), p, 2)
psiB <- c(0.50, 0.60, 0.45, 0.55, 0.65)
LW <- c(0.5, -0.4, 0.3, 0.45, -0.35)
psiW <- c(0.45, 0.35, 0.50, 0.40, 0.55)

## Replicated data: unit (B) latent d = 2 + unique; unit-obs (W) latent d = 1 + unique.
sim_rep <- function(seed, n_obs_by_unit) {
  set.seed(seed)
  n <- length(n_obs_by_unit)
  u <- matrix(rnorm(2 * n), n) %*% t(LB) + sweep(matrix(rnorm(p * n), n), 2, psiB, `*`)
  unit_of_obs <- rep(seq_len(n), n_obs_by_unit)
  m <- length(unit_of_obs)
  w <- outer(rnorm(m), LW) + sweep(matrix(rnorm(p * m), m), 2, psiW, `*`)
  Y <- sweep(u[unit_of_obs, ] + w, 2, beta, `+`)
  d <- data.frame(unit = rep(unit_of_obs, each = p), obs = rep(seq_len(m), each = p),
                  trait = rep(1:p, m), value = as.vector(t(Y)))
  d
}
## One row per unit per trait.
sim_one <- function(seed, n) {
  set.seed(seed)
  Y <- matrix(rnorm(2 * n), n) %*% t(LB) + sweep(matrix(rnorm(p * n), n), 2, psiB, `*`) +
    matrix(rnorm(p * n, 0, 0.3), n)
  Y <- sweep(Y, 2, beta, `+`)
  data.frame(unit = rep(seq_len(n), each = p), obs = rep(seq_len(n), each = p),
             trait = rep(1:p, n), value = as.vector(t(Y)))
}
punch <- function(d, seed, frac = 0.08) {
  set.seed(seed)
  d$value[sample(nrow(d), round(frac * nrow(d)))] <- NA
  d
}
set.seed(4103)
n_unbal <- sample(1:6, 40, replace = TRUE)
datasets <- list(
  balanced_40x3 = sim_rep(4101, rep(3L, 40)),
  unbalanced_40 = sim_rep(4102, n_unbal),
  complete_60x1 = sim_one(4104, 60),
  missing8_40x3 = punch(sim_rep(4105, rep(3L, 40)), 4106),
  missing8_60x1 = punch(sim_one(4107, 60), 4108)
)

models <- list(
  latent_shared = list(f = value ~ 0 + trait + latent(0 + trait | unit, d = 2, unique = FALSE),
                       data = names(datasets)),
  latent_unique_onerow = list(f = value ~ 0 + trait + latent(0 + trait | unit, d = 2, unique = TRUE),
                              data = c("complete_60x1", "missing8_60x1")),
  latent_unique_rep = list(f = value ~ 0 + trait + latent(0 + trait | unit, d = 2, unique = TRUE),
                           data = c("balanced_40x3", "unbalanced_40", "missing8_40x3")),
  indep_rep = list(f = value ~ 0 + trait + indep(0 + trait | unit),
                   data = c("balanced_40x3", "unbalanced_40", "missing8_40x3")),
  dep_rep = list(f = value ~ 0 + trait + dep(0 + trait | unit),
                 data = c("balanced_40x3", "unbalanced_40", "missing8_40x3")),
  two_level = list(f = value ~ 0 + trait + latent(0 + trait | unit, d = 2, unique = TRUE) +
                     latent(0 + trait | obs, d = 1, unique = TRUE),
                   data = c("balanced_40x3", "unbalanced_40", "missing8_40x3"))
)

ctl <- gllvmTMBcontrol(n_init = 8L, init_jitter = 0.3, se = FALSE,
  optArgs = list(control = list(rel.tol = 1e-14, x.tol = 1e-12, sing.tol = 1e-14,
                                eval.max = 5000L, iter.max = 3000L)))

## Newton polish on gllvmTMB's own REML objective.
polish <- function(obj, par, maxit = 15L) {
  val <- obj$fn(par); g <- obj$gr(par)
  for (i in seq_len(maxit)) {
    if (max(abs(g)) < 1e-8) break
    H <- stats::optimHess(par, obj$fn, obj$gr)
    e <- eigen((H + t(H)) / 2, symmetric = TRUE)
    lam <- pmax(abs(e$values), 1e-6)
    step <- drop(e$vectors %*% (crossprod(e$vectors, drop(g)) / lam))
    ok <- FALSE
    for (a in 0.5^(0:12)) {
      cand <- par - a * step
      v <- obj$fn(cand)
      if (is.finite(v) && v <= val + 1e-10) {
        gc <- obj$gr(cand)
        if (v < val - 1e-12 || max(abs(gc)) < max(abs(g))) { ok <- TRUE; break }
      }
    }
    if (!ok) break
    par <- cand; val <- v; g <- gc
  }
  H <- stats::optimHess(par, obj$fn, obj$gr)
  e <- eigen((H + t(H)) / 2, symmetric = TRUE)
  gain <- 0.5 * sum(drop(crossprod(e$vectors, drop(g)))^2 / pmax(abs(e$values), 1e-6))
  list(par = par, value = val, grad = max(abs(g)), gain = gain,
       grad_at = names(par)[which.max(abs(g))], min_eigen = min(e$values))
}

## Julia objective f, built densely from the implied Sigmas (independent check).
dense_f <- function(d, b, SB, SW, sigma_eps) {
  d <- d[!is.na(d$value), ]
  X <- outer(d$trait, 1:p, `==`) * 1
  V <- SB[d$trait, d$trait] * outer(d$unit, d$unit, `==`)
  if (!is.null(SW)) V <- V + SW[d$trait, d$trait] * outer(d$obs, d$obs, `==`)
  diag(V) <- diag(V) + sigma_eps^2
  L <- chol(V)
  Xs <- backsolve(L, X, transpose = TRUE); ys <- backsolve(L, d$value, transpose = TRUE)
  XtX <- crossprod(Xs)
  bh <- solve(XtX, crossprod(Xs, ys))
  r <- ys - Xs %*% bh
  list(f = 0.5 * ((nrow(d) - p) * log(2 * pi) + 2 * sum(log(diag(L))) +
                    as.numeric(determinant(XtX)$modulus) + sum(r^2)),
       beta = drop(bh))
}

level_parts <- function(rep, level, fit) {
  S <- rep[[paste0("Sigma_", level)]]
  sd <- rep[[paste0("sd_", level)]]
  has_lat <- isTRUE(fit$use[[paste0("rr_", level)]])
  has_diag <- isTRUE(fit$use[[paste0("diag_", level)]])
  if (!has_lat && !has_diag) return(NULL)
  shared <- if (has_lat) matrix(S, p, p) else matrix(0, p, p)
  uniq <- if (has_diag) as.numeric(sd)^2 else rep(0, p)
  list(shared = shared, unique_var = uniq, total = shared + diag(uniq),
       Lambda = if (has_lat) matrix(rep[[paste0("Lambda_", level)]], p) else NULL)
}

res <- list()
for (mn in names(models)) for (dn in models[[mn]]$data) {
  if (difftime(Sys.time(), t_all, units = "mins") > 18) stop("time budget exceeded before ", mn, " ", dn)
  d <- datasets[[dn]]
  dd <- d
  dd$unit <- factor(dd$unit); dd$obs <- factor(dd$obs)
  dd$trait <- factor(traits[dd$trait], levels = traits)
  msgs <- character(0)
  set.seed(20261231)
  t0 <- Sys.time()
  fit <- withCallingHandlers(
    gllvmTMB(models[[mn]]$f, data = dd, trait = "trait", unit = "unit", unit_obs = "obs",
             family = gaussian(), REML = TRUE, control = ctl, silent = TRUE),
    message = function(m) { msgs <<- c(msgs, conditionMessage(m)); invokeRestart("muffleMessage") },
    warning = function(w) { msgs <<- c(msgs, conditionMessage(w)); invokeRestart("muffleWarning") })
  obj <- fit$tmb_obj
  raw_ll <- as.numeric(logLik(fit))
  raw_grad <- max(abs(obj$gr(fit$opt$par)))
  pl <- polish(obj, fit$opt$par)
  obj$fn(pl$par)
  full <- obj$env$last.par
  rp <- obj$report(full)
  b <- unname(full[names(full) == "b_fix"])
  B <- level_parts(rp, "B", fit); W <- level_parts(rp, "W", fit)
  se <- as.numeric(rp$sigma_eps)[1]
  chk <- dense_f(d, b, if (is.null(B)) matrix(0, p, p) else B$total,
                 if (is.null(W)) NULL else W$total, se)
  secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  key <- paste(mn, dn, sep = "__")
  res[[key]] <- list(
    model = mn, data = dn, formula = paste(deparse(models[[mn]]$f, width.cutoff = 500), collapse = " "),
    N_observed = sum(!is.na(d$value)), q = p,
    logLik = -pl$value, df = attr(logLik(fit), "df"),
    sigma_eps = se, sigma_eps_fixed = !("log_sigma_eps" %in% names(pl$par)),
    beta = b, Sigma_unit = B, Sigma_unit_obs = W,
    convergence = fit$opt$convergence, message = fit$opt$message,
    max_gradient = pl$grad, newton_predicted_gain = pl$gain, max_gradient_param = pl$grad_at,
    hessian_min_eigen = pl$min_eigen, logLik_before_polish = raw_ll, max_gradient_before_polish = raw_grad,
    opt_par = list(name = names(pl$par), value = unname(pl$par)),
    restart_objectives = tryCatch(fit$restart_history$objective, error = function(e) NULL),
    dense_check = list(logLik = -chk$f, diff = -chk$f - (-pl$value),
                       max_beta_diff = max(abs(chk$beta - b))),
    messages = unique(msgs), seconds = secs)
  cat(sprintf("%-38s ll=%.10f se=%.6f conv=%d grad=%.2e->%.2e dense_diff=%.2e beta_diff=%.1e %.1fs\n",
              key, -pl$value, se, fit$opt$convergence, raw_grad, pl$grad,
              res[[key]]$dense_check$diff, res[[key]]$dense_check$max_beta_diff, secs))
  cat(sprintf("    newton_gain=%.1e grad_at=%s min_eig=%.2e\n", pl$gain, pl$grad_at, pl$min_eigen))
  write_json(list(
    provenance = list(R = R.version.string, gllvmTMB = as.character(packageVersion("gllvmTMB")),
      gllvmTMB_commit = "309322dd86126c00cc967950d65bdd9a992332fc (inferred: build source identical to that checkout)",
      library = dirname(find.package("gllvmTMB")), TMB = as.character(packageVersion("TMB")),
      generated = format(Sys.time(), tz = "UTC", usetz = TRUE), traits = traits,
      column_order_note = "trait, unit, obs are 1-based integers; value null = missing"),
    data = datasets, fits = res),
    out, digits = I(17), auto_unbox = TRUE, na = "null", null = "null", dataframe = "columns")
}
cat("total minutes:", as.numeric(difftime(Sys.time(), t_all, units = "mins")), "\n")
