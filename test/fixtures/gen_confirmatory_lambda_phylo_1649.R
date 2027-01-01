## Regenerates confirmatory_lambda_phylo_1649.json and the CSVs beside it.
## NOT run by CI.
##
## Phylogenetic-level confirmatory loadings. Two Gaussian fits of the same
## data, family = gaussian(), REML = FALSE:
##
##   free : value ~ 0 + trait + phylo_latent(species, d = 2, tree = tree)
##   conf : the same, with lambda_constraint = list(phy = M)
##
## M pins four strictly-lower-triangle entries to 0 (a simple-structure
## pattern that respects the engine's lower-triangular packing; gllvmTMB
## refuses any non-zero pin above the diagonal and treats a zero there as
## already satisfied):
##
##          f1   f2
##   t1     NA   .      (row 1, column 2 is structural zero)
##   t2     NA   NA
##   t3     NA    0
##   t4      0   NA
##   t5     NA    0
##   t6      0   NA
##
## The data are drawn from a loading matrix with exactly that zero pattern,
## so the constrained model is correctly specified and its Hessian is
## well conditioned. The tree is ape::rcoal(40) with the seed below; it and
## the responses are written at 17 significant digits so both engines fit the
## same doubles. The response CSV is traits x observations, the orientation
## fit_phylo_latent_gllvm reads; species.csv holds the species label of each
## observation column.
##
##   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
##     Rscript test/fixtures/gen_confirmatory_lambda_phylo_1649.R
##
## PROVENANCE: gllvmTMB 0.9.1 at the SHA recorded in the JSON.
## TMB::openmp(1) before any fit. nlminb rel.tol = x.tol = sing.tol = 1e-10,
## n_init = 1, init_jitter = 0.

local({
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  script <- if (length(file_arg)) {
    normalizePath(sub("^--file=", "", file_arg[1]))
  } else {
    normalizePath("test/fixtures/gen_confirmatory_lambda_phylo_1649.R")
  }
  root <- normalizePath(file.path(dirname(script), "..", ".."))
  setwd(root)
})

Sys.setenv(OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1")
suppressPackageStartupMessages(library(gllvmTMB))
suppressPackageStartupMessages(library(jsonlite))
TMB::openmp(1L)

sha <- tryCatch(
  system2("git", c("-C", "/tmp/gllvmTMB", "rev-parse", "HEAD"), stdout = TRUE),
  error = function(e) NA_character_
)
if (length(sha) != 1L || !nzchar(sha)) sha <- "unknown"

mat_json <- function(m) {
  m <- as.matrix(m)
  lapply(seq_len(nrow(m)), function(i) {
    lapply(seq_len(ncol(m)), function(j) {
      z <- m[i, j]
      if (is.na(z)) NULL else as.numeric(z)
    })
  })
}

n_sp <- 40L
n_tr <- 6L
reps <- 2L
d <- 2L
set.seed(164931L)
tree0 <- ape::rcoal(n_sp)
tree0$tip.label <- sprintf("sp%02d", seq_len(n_sp))
newick <- ape::write.tree(tree0, digits = 17L)
tree <- ape::read.tree(text = newick)
tips <- tree$tip.label
A <- ape::vcv(tree, corr = TRUE)[tips, tips]
traits <- sprintf("t%d", seq_len(n_tr))

beta <- c(0.4, -0.2, 0.3, 0.1, -0.5, 0.2)
Lam_true <- rbind(
  c(1.00,  0.00),
  c(0.50,  0.90),
  c(0.80,  0.00),
  c(0.00,  0.70),
  c(0.60,  0.00),
  c(0.00, -0.80)
)
sd_eps <- 0.4
L <- t(chol(A))
G <- sapply(seq_len(d), function(k) as.numeric(L %*% rnorm(n_sp)))
obs_sp <- rep(seq_len(n_sp), each = reps)
m <- length(obs_sp)
Y <- matrix(beta, n_tr, m) + Lam_true %*% t(G[obs_sp, , drop = FALSE]) +
  matrix(rnorm(n_tr * m, sd = sd_eps), n_tr, m)
fmt <- function(x) sprintf("%.17g", x)
Y <- matrix(as.numeric(fmt(Y)), n_tr, m)

df <- data.frame(
  observation = rep(seq_len(m), each = n_tr),
  species = factor(rep(tips[obs_sp], each = n_tr), levels = tips),
  trait = factor(rep(traits, times = m), levels = traits),
  value = as.numeric(Y)
)

ctl <- gllvmTMBcontrol(
  n_init = 1L, init_jitter = 0, optimizer = "nlminb",
  optArgs = list(control = list(
    rel.tol = 1e-10, sing.tol = 1e-10, x.tol = 1e-10,
    eval.max = 3000L, iter.max = 2000L))
)
fml <- value ~ 0 + trait + phylo_latent(species, d = 2, tree = tree)
fitp <- function(...) {
  suppressMessages(suppressWarnings(gllvmTMB(
    fml, data = df, trait = "trait", unit = "species", cluster = "species",
    family = gaussian(), REML = FALSE, control = ctl, silent = TRUE, ...)))
}

M <- matrix(NA_real_, n_tr, d)
M[3, 2] <- 0
M[4, 1] <- 0
M[5, 2] <- 0
M[6, 1] <- 0

f_free <- fitp()
f_conf <- fitp(lambda_constraint = list(phy = M))
for (f in list(f_free, f_conf)) {
  stopifnot(f$opt$convergence == 0L, isTRUE(f$sd_report$pdHess))
}

## nlminb stops with the gradient around 1e-3 on this objective. Newton steps
## on the TMB gradient and the finite-difference Hessian bring it to the
## solver's noise floor, so the reference sits at the optimum and not
## a few 1e-3 away from it. A step is kept only when it lowers the objective.
polish <- function(f, steps = 8L) {
  obj <- f$tmb_obj
  par <- f$opt$par
  val <- as.numeric(obj$fn(par))
  for (s in seq_len(steps)) {
    g <- as.numeric(obj$gr(par))
    H <- stats::optimHess(par, obj$fn, obj$gr)
    step <- tryCatch(as.numeric(solve(H, g)), error = function(e) NULL)
    if (is.null(step)) break
    cand <- par - step
    cand_val <- as.numeric(obj$fn(cand))
    if (!is.finite(cand_val) || cand_val > val + 1e-12) break
    par <- cand
    val <- cand_val
  }
  list(par = par, objective = val)
}

info <- function(f) {
  pol <- polish(f)
  invisible(f$tmb_obj$fn(pol$par))
  par_best <- f$tmb_obj$env$last.par.best
  rep <- f$tmb_obj$report(par_best)
  gr <- as.numeric(f$tmb_obj$gr(pol$par))
  sdr <- TMB::sdreport(f$tmb_obj, par.fixed = pol$par)
  stopifnot(isTRUE(sdr$pdHess))
  sdr_fixed <- summary(sdr, "fixed")
  rows <- which(rownames(sdr_fixed) == "theta_rr_phy")
  n_packed <- n_tr * d - (d * (d - 1L)) %/% 2L
  map <- f$tmb_obj$env$map[["theta_rr_phy"]]
  free_idx <- if (is.null(map)) seq_len(n_packed) else which(!is.na(as.integer(map)))
  stopifnot(length(rows) == length(free_idx))
  theta <- as.numeric(rep$Lambda_phy[cbind(
    c(seq_len(d), unlist(lapply(seq_len(d), function(k) if (k < n_tr) (k + 1L):n_tr))),
    c(seq_len(d), unlist(lapply(seq_len(d), function(k) rep(k, n_tr - k)))))])
  se_full <- rep(NA_real_, n_packed)
  se_full[free_idx] <- sdr_fixed[rows, "Std. Error"]
  list(
    loglik = -pol$objective,
    loglik_as_fitted = as.numeric(stats::logLik(f)),
    max_grad = max(abs(gr)),
    sigma_eps = exp(pol$par[["log_sigma_eps"]]),
    beta = unname(pol$par[names(pol$par) == "b_fix"]),
    lambda = mat_json(rep$Lambda_phy),
    sigma_phy = mat_json(rep$Sigma_phy),
    packed_theta = theta,
    packed_se = lapply(se_full, function(z) if (is.na(z)) NULL else z),
    n_free_theta_rr_phy = length(free_idx)
  )
}

I_free <- info(f_free)
I_conf <- info(f_conf)

csv_path <- "test/fixtures/confirmatory_lambda_phylo_1649_Y.csv"
sp_path <- "test/fixtures/confirmatory_lambda_phylo_1649_species.csv"
write.table(Y, csv_path, sep = ",", row.names = FALSE, col.names = FALSE)
write.table(tips[obs_sp], sp_path, sep = ",", row.names = FALSE, col.names = FALSE,
            quote = FALSE)

payload <- list(
  provenance = list(
    generator = "test/fixtures/gen_confirmatory_lambda_phylo_1649.R",
    responses = csv_path,
    species = sp_path,
    seed = 164931L,
    n_species = n_sp,
    reps = reps,
    n_traits = n_tr,
    d = d,
    gllvmtmb_commit = unname(sha),
    gllvmtmb_version = as.character(packageVersion("gllvmTMB")),
    r_version = R.version.string,
    tmb_version = as.character(packageVersion("TMB")),
    openmp = 1L,
    formula = paste(deparse(fml), collapse = " "),
    family = "gaussian",
    REML = FALSE,
    baseline = "nlminb rel.tol = x.tol = sing.tol = 1e-10, n_init = 1, init_jitter = 0; then up to 8 Newton steps (TMB gradient, optimHess) kept only when the objective drops; sdreport at the polished parameters",
    command = "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript test/fixtures/gen_confirmatory_lambda_phylo_1649.R"
  ),
  newick = newick,
  species_levels = tips,
  traits = traits,
  constraint = mat_json(M),
  free = I_free,
  confirmatory = I_conf
)

json_path <- "test/fixtures/confirmatory_lambda_phylo_1649.json"
writeLines(
  jsonlite::toJSON(payload, pretty = TRUE, digits = 17, auto_unbox = TRUE, null = "null"),
  json_path
)
cat("wrote ", json_path, "\n", sep = "")
cat("free loglik ", I_free$loglik, " conf loglik ", I_conf$loglik, "\n", sep = "")
cat("max_grad free ", I_free$max_grad, " conf ", I_conf$max_grad, "\n", sep = "")
