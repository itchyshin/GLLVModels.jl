# rows_r.R -- R-side row definitions. ROW[[id]] <- function(DATADIR) -> named list of numeric quantities
# KEY CONVENTION (identical on the Julia side):  ll ; b.t<j> trait intercepts ; g.<name> shared covariate effects ;
# se.<key> standard errors ; S.<i>.<j> (i<=j) implied covariance Lambda Lambda' (rotation-invariant; factor loadings are NOT compared directly) ;
# d.<name> dispersion-type parameters ; .rule  integration rule string.
ROW <- list()
fit_vals <- function(f) { v <- fitted(f); if (is.data.frame(v)) v$est else v }   # a data frame in older gllvmTMB builds, a numeric vector since gllvmTMB issue 1919
`%||%` <- function(a, b) if (is.null(a)) b else a
rd <- function(DATADIR, id) read.csv(file.path(DATADIR, paste0(id, ".csv")))
ycols <- function(W) grep("^y[0-9]+$", names(W), value = TRUE)
longify <- function(W, extra = c("x1", "x2", "N", "g")) {
  yc <- ycols(W); p <- length(yc); n <- nrow(W)
  tn <- paste0("t", seq_len(p))
  df <- data.frame(site = factor(rep(W$unit, each = p)), trait = factor(rep(tn, times = n), levels = tn),
                   value = as.vector(t(as.matrix(W[, yc, drop = FALSE]))))
  df$obs <- factor(rep(seq_len(n), each = p))
  for (e in intersect(extra, names(W))) df[[e]] <- rep(W[[e]], each = p)
  cc <- grep("^c[0-9]+$", names(W), value = TRUE)
  if (length(cc)) df$cens <- as.vector(t(as.matrix(W[, cc, drop = FALSE])))
  df
}
# canonical quantities from a gllvmTMB fit
std_out <- function(fit, p, sigma = TRUE) {
  o <- list(ll = as.numeric(logLik(fit)))
  td <- tidy(fit)
  for (i in seq_len(nrow(td))) {
    tm <- td$term[i]
    key <- if (grepl("^traitt[0-9]+$", tm)) sub("^trait", "b.", tm) else paste0("g.", tm)
    o[[key]] <- td$estimate[i]; o[[paste0("se.", key)]] <- td$std.error[i]
  }
  if (sigma) {
    S <- extract_Sigma(fit, level = "unit", part = "shared")$Sigma
    for (i in seq_len(nrow(S))) for (j in i:ncol(S)) o[[sprintf("S.%d.%d", i, j)]] <- S[i, j]
  }
  o$conv <- as.numeric(fit$opt$convergence == 0)
  o
}
fitrow <- function(id, fam, K = 1, rhs = "", xcols = c("x1", "x2", "N", "g"), weights_fn = NULL,
                   disp = NULL, rule = "Laplace", data_fix = NULL, extra_args = list(), lhs = "value",
                   ctl = gllvmTMBcontrol(n_init = 1L)) {
  force(id); force(fam); force(K)
  function(DATADIR) {
    W <- rd(DATADIR, id); if (!is.null(data_fix)) W <- data_fix(W)
    df <- longify(W, xcols); p <- length(ycols(W))
    df <- df[!is.na(df$value), , drop = FALSE]
    wt <- if (!is.null(weights_fn)) weights_fn(df, W) else NULL
    f <- paste0(lhs, " ~ 0 + trait", rhs, " + latent(0 + trait | site, d = ", K, ", unique = FALSE)")
    args <- c(list(formula = as.formula(f), data = df, unit = "site", trait = "trait", family = fam,
                   control = ctl), if (!is.null(wt)) list(weights = wt), extra_args)
    fit <- do.call(gllvmTMB, args)
    o <- std_out(fit, p)
    if (!is.null(disp)) o <- c(o, disp(fit))
    o$npar <- attr(logLik(fit), "df")   # kept only for NPAR_ROWS (end of file)
    fv <- tryCatch(as.numeric(fit_vals(fit))[1:6], error = function(e) NULL); if (!is.null(fv)) for (i in 1:6) o[[paste0("fv.", i)]] <- fv[i]   # kept only for FV_ROWS
    o$.rule <- rule
    o
  }
}
# converged flag (1/0) that compare.py checks against Julia; several fits in one row count as converged only if all did
conv_r <- function(...) as.numeric(all(vapply(list(...), function(f) f$opt$convergence == 0, logical(1))))
rep_ <- function(v, nm) { names(v) <- NULL; setNames(as.list(as.numeric(v)), paste0(nm, ".", seq_along(v))) }

ROW[["fam_gaussian_identity"]] <- fitrow("gauss", gaussian(), 1, rule = "exact",
  disp = function(f) list(d.sigma_eps = f$report$sigma_eps))
ROW[["fam_gaussian_k2"]] <- fitrow("gauss_k2", gaussian(), 2, rule = "exact",
  disp = function(f) list(d.sigma_eps = f$report$sigma_eps))
ROW[["fam_poisson_log"]] <- fitrow("pois", poisson(), 1)
ROW[["fam_poisson_log_k2"]] <- fitrow("pois_k2", poisson(), 2)
ROW[["fam_binomial_logit"]] <- fitrow("bin_logit", binomial(link = "logit"), 1)
ROW[["fam_binomial_probit"]] <- fitrow("bin_probit", binomial(link = "probit"), 1)
ROW[["fam_binomial_cloglog"]] <- fitrow("bin_cloglog", binomial(link = "cloglog"), 1)
ROW[["fam_binomial_trials"]] <- fitrow("bin_n10", binomial(link = "logit"), 1,
  weights_fn = function(df, W) df$N)
ROW[["fam_nbinom2"]] <- fitrow("nb2", nbinom2(), 1,
  disp = function(f) rep_(f$report$phi_nbinom2, "d.phi"))
ROW[["fam_beta_logit"]] <- fitrow("beta", Beta(), 1, disp = function(f) rep_(f$report$phi_beta, "d.phi"))
ROW[["fam_gamma_log"]] <- fitrow("gamma", Gamma(link = "log"), 1, disp = function(f) rep_(f$report$phi_gamma, "d.phi"))
ROW[["fam_lognormal"]] <- fitrow("lognormal", lognormal(), 1, disp = function(f) rep_(f$report$sigma_lognormal_delta, "d.sigma"))

ROW[["fam_gamma_log"]] <- fitrow("gamma", Gamma(link = "log"), 1, disp = function(f) rep_(f$report$phi_gamma, "d.phi"))
ROW[["fam_lognormal"]] <- fitrow("lognormal", lognormal(), 1, disp = function(f) list(d.sigma = f$report$sigma_eps))
ROW[["fam_nbinom1"]] <- fitrow("nb1", nbinom1(), 1, disp = function(f) rep_(f$report$phi_nbinom1, "d.phi"))
ROW[["fam_student_fixed_df"]] <- fitrow("student", student(df = 4), 1, disp = function(f) rep_(f$report$sigma_student, "d.sigma"))
ROW[["fam_student_est_df"]] <- fitrow("student", student(), 1, disp = function(f) c(rep_(f$report$sigma_student, "d.sigma"), rep_(f$report$df_student, "d.df")))
ROW[["fam_tweedie"]] <- fitrow("tweedie", tweedie(p = 1.5), 1, disp = function(f) rep_(f$report$phi_tweedie, "d.phi"))   # power pinned (logit_p_tweedie mapped out)
ROW[["fam_ordinal_probit"]] <- fitrow("ord_probit", ordinal_probit(), 1, disp = function(f) rep_(f$report$ordinal_cutpoints, "d.cut"))
# nlminb default rel.tol stops ~1.5e-8 short of the optimum on this flat ordinal-logit likelihood (S.1.2 off by 1.5e-4 relative);
# convergence setting only (R now reaches the same optimum as Julia at g_tol 1e-9); the comparison tolerance is untouched.
ROW[["fam_ordinal_logit"]] <- fitrow("ord_logit", ordinal_logit(), 1, disp = function(f) rep_(f$report$ordinal_cutpoints, "d.cut"),
  ctl = gllvmTMBcontrol(n_init = 1L, optArgs = list(control = list(rel.tol = 1e-14, eval.max = 2000, iter.max = 2000))))
ROW[["fam_betabinomial"]] <- fitrow("betabin", betabinomial(), 1, weights_fn = function(df, W) df$N, disp = function(f) rep_(f$report$phi_betabinom, "d.phi"))
ROW[["fam_truncated_poisson"]] <- fitrow("trpois", truncated_poisson(), 1)
ROW[["fam_truncated_nbinom2"]] <- fitrow("trnb2", truncated_nbinom2(), 1, disp = function(f) rep_(f$report$phi_truncnb2, "d.phi"))
ROW[["fam_truncated_nbinom1"]] <- fitrow("trnb1", truncated_nbinom1(), 1, disp = function(f) rep_(f$report$phi_nbinom1, "d.phi"))
ROW[["fam_censored_poisson"]] <- fitrow("cenpois", censored_poisson(), 1, lhs = "cbind(value, cens)",
  xcols = c("x1", "x2", "N", "g", "cens"), data_fix = function(W) { yc <- ycols(W); W })
ROW[["fam_delta_gamma"]] <- fitrow("dgamma", delta_gamma(), 1)
ROW[["fam_delta_lognormal"]] <- fitrow("dlnorm", delta_lognormal(), 1)
ROW[["fam_delta_beta"]] <- fitrow("dbeta", delta_beta(), 1)
ROW[["fam_zi_poisson"]] <- fitrow("zip", zi_poisson(), 1, disp = function(f) rep_(f$report$zi, "d.zi"))
ROW[["fam_zi_nbinom2"]] <- fitrow("zinb", zi_nbinom2(), 1, disp = function(f) c(rep_(f$report$zi, "d.zi"), rep_(f$report$phi_nbinom2, "d.phi")))
ROW[["fam_zi_binomial"]] <- fitrow("zib", zi_binomial(), 1, lhs = "cbind(value, N - value)", xcols = c("x1", "x2", "N", "g"),
  data_fix = function(W) W, disp = function(f) rep_(f$report$zi, "d.zi"))

ROW[["cov_gaussian_x"]] <- fitrow("gauss_x", gaussian(), 1, rhs = " + x1", rule = "exact", disp = function(f) list(d.sigma_eps = f$report$sigma_eps))
ROW[["cov_poisson_x"]] <- fitrow("pois_x", poisson(), 1, rhs = " + x1")
ROW[["cov_binomial_x"]] <- fitrow("bin_x", binomial(), 1, rhs = " + x1")
ROW[["cov_nbinom2_x"]] <- fitrow("nb2_x", nbinom2(), 1, rhs = " + x1", disp = function(f) rep_(f$report$phi_nbinom2, "d.phi"))
ROW[["cov_ordinal_x"]] <- fitrow("ord_x", ordinal_probit(), 1, rhs = " + x1")
ROW[["cov_gaussian_pertrait_slope"]] <- fitrow("gauss_x", gaussian(), 1, rhs = " + (0 + trait):x1", rule = "exact", disp = function(f) list(d.sigma_eps = f$report$sigma_eps))
ROW[["fam_gaussian_missing_cells"]] <- fitrow("gauss_na", gaussian(), 1, rule = "exact", disp = function(f) list(d.sigma_eps = f$report$sigma_eps))
ROW[["cov_gaussian_weights"]] <- fitrow("gauss", gaussian(), 1, rule = "exact", weights_fn = function(df, W) rep(c(1, 2), length.out = nrow(df)), disp = function(f) list(d.sigma_eps = f$report$sigma_eps))
ROW[["cov_gaussian_offset"]] <- fitrow("gauss_x", gaussian(), 1, rhs = " + offset(0.3 * x1)", rule = "exact", disp = function(f) list(d.sigma_eps = f$report$sigma_eps))

## ---- structured rows ------------------------------------------------------------------------------
Smat <- function(S, key = "S") { o <- list(); for (i in seq_len(nrow(S))) for (j in i:ncol(S)) o[[sprintf("%s.%d.%d", key, i, j)]] <- S[i, j]; o }
tidy_b <- function(fit) { td <- tidy(fit); o <- list(); for (i in seq_len(nrow(td))) { tm <- td$term[i]; if (grepl("^traitt[0-9]+$", tm)) { k <- sub("^trait", "b.", tm); o[[k]] <- td$estimate[i]; o[[paste0("se.", k)]] <- td$std.error[i] } }; o }
phylo_long <- function(DATADIR, id = "phylo") {
  W <- rd(DATADIR, id); tree <- ape::read.tree(file.path(DATADIR, "phylo.nwk"))
  df <- longify(W); df$species <- factor(W$species[match(df$site, W$unit)], levels = tree$tip.label)
  list(df = df, tree = tree)
}
phy_row <- function(id, rhs, level = "phy", unique_extra = FALSE) function(DATADIR) {
  L <- phylo_long(DATADIR, id); df <- L$df; tree <- L$tree
  fit <- gllvmTMB(as.formula(paste0("value ~ 0 + trait + ", rhs)), data = df, trait = "trait", unit = "species", cluster = "species")
  o <- c(list(ll = as.numeric(logLik(fit))), tidy_b(fit), Smat(extract_Sigma(fit, level = level, part = "total")$Sigma))
  o$d.sigma_eps <- fit$report$sigma_eps; o$conv <- as.numeric(fit$opt$convergence == 0); o$.rule <- "exact"; o
}
ROW[["str_phylo_latent_d1"]] <- phy_row("phylo", "phylo_latent(species, d = 1, tree = tree, unique = FALSE)")
ROW[["str_phylo_latent_unique"]] <- phy_row("phylo", "phylo_latent(species, d = 1, tree = tree, unique = TRUE)")
ROW[["str_phylo_indep"]] <- phy_row("phylo", "phylo_indep(0 + trait | species, tree = tree)")
ROW[["str_phylo_dep"]] <- phy_row("phylo", "phylo_dep(0 + trait | species, tree = tree)")
ROW[["str_phylo_latent_poisson"]] <- function(DATADIR) {
  L <- phylo_long(DATADIR, "phylo_pois"); df <- L$df; tree <- L$tree
  fit <- gllvmTMB(value ~ 0 + trait + phylo_latent(species, d = 1, tree = tree, unique = FALSE), data = df, family = poisson(), trait = "trait", unit = "species", cluster = "species",
                 control = gllvmTMBcontrol(optArgs = list(control = list(rel.tol = 1e-14, eval.max = 5000, iter.max = 5000)), optimizer_passes = 3L))
  # Driver control (not a package default): nlminb defaults stop at max |grad| 6.6e-4 on this fixture, leaving
  # S.1.2 1.8e-4 relative from the optimum; the tightened run reaches |grad| 1.4e-6 (gllvm-build-1206, 6 Dec).
  # S = Lambda Lambda' (key convention, line 3): part = "shared". For poisson() part = "total" adds the link residual
  # to the diagonal (gllvm-build-1206, 6 Dec; this row had no Julia twin before draft #1658, so it was never compared).
  o <- c(list(ll = as.numeric(logLik(fit))), tidy_b(fit), Smat(extract_Sigma(fit, level = "phy", part = "shared")$Sigma)); o$.rule <- "Laplace"; o
}
animal_long <- function(DATADIR) {
  W <- rd(DATADIR, "animal"); ped <- read.csv(file.path(DATADIR, "ped.csv"))
  ped2 <- data.frame(id = as.character(ped$id), sire = ifelse(is.na(ped$sire), NA, as.character(ped$sire)), dam = ifelse(is.na(ped$dam), NA, as.character(ped$dam)))
  df <- longify(W); df$individual <- factor(as.character(df$site), levels = ped2$id)
  list(df = df, ped = ped2, A = as.matrix(read.csv(file.path(DATADIR, "animal_A.csv"))))
}
ROW[["str_animal_latent"]] <- function(DATADIR) {
  L <- animal_long(DATADIR); ped <- L$ped
  fit <- gllvmTMB(value ~ 0 + trait + animal_latent(individual, d = 1, pedigree = ped, unique = FALSE), data = L$df, trait = "trait", unit = "individual", cluster = "individual")
  o <- c(list(ll = as.numeric(logLik(fit))), tidy_b(fit), Smat(extract_Sigma(fit, level = "phy", part = "total")$Sigma)); o$d.sigma_eps <- fit$report$sigma_eps; o$.rule <- "exact"; o
}
ROW[["str_kernel_latent"]] <- function(DATADIR) {
  L <- animal_long(DATADIR); K <- L$A; rownames(K) <- colnames(K) <- levels(L$df$individual)
  fit <- gllvmTMB(value ~ 0 + trait + kernel_latent(individual, K = K, d = 1, name = "g", unique = FALSE), data = L$df, trait = "trait", unit = "individual", cluster = "individual")
  o <- c(list(ll = as.numeric(logLik(fit))), tidy_b(fit), Smat(extract_Sigma(fit, level = "g", part = "total")$Sigma)); o$d.sigma_eps <- fit$report$sigma_eps; o$.rule <- "exact"; o
}
rep_long <- function(DATADIR) { Wr <- rd(DATADIR, "gauss_rep"); dr <- longify(Wr); k <- nrow(Wr); dr$unitf <- factor(rep(Wr$unit, each = length(ycols(Wr)))); dr$obsf <- factor(rep(seq_len(k), each = length(ycols(Wr)))); dr }
ROW[["str_twolevel_gaussian"]] <- function(DATADIR) {
  dr <- rep_long(DATADIR)
  fit <- gllvmTMB(value ~ 0 + trait + latent(0 + trait | unitf, d = 1, unique = TRUE) + latent(0 + trait | obsf, d = 1, unique = TRUE), data = dr, unit = "unitf", unit_obs = "obsf", trait = "trait")
  o <- c(list(ll = as.numeric(logLik(fit))), tidy_b(fit))
  Sw <- extract_Sigma(fit, level = "unit_obs", part = "total")$Sigma
  o <- c(o, Smat(extract_Sigma(fit, level = "unit", part = "total")$Sigma, "SB"), Smat(Sw, "SW"))
  o$d.sigma_eps <- fit$report$sigma_eps; o$.rule <- "exact"; o
}
ROW[["str_dep_unit_gaussian"]] <- function(DATADIR) {
  dr <- rep_long(DATADIR)
  fit <- gllvmTMB(value ~ 0 + trait + dep(0 + trait | unitf), data = dr, unit = "unitf", trait = "trait")
  o <- c(list(ll = as.numeric(logLik(fit))), tidy_b(fit), Smat(extract_Sigma(fit, level = "unit", part = "total")$Sigma, "SB")); o$d.sigma_eps <- fit$report$sigma_eps; o$conv <- conv_r(fit); o$.rule <- "exact"; o
}
ROW[["str_indep_unit_gaussian"]] <- function(DATADIR) {
  dr <- rep_long(DATADIR)
  fit <- gllvmTMB(value ~ 0 + trait + indep(0 + trait | unitf), data = dr, unit = "unitf", trait = "trait")
  o <- c(list(ll = as.numeric(logLik(fit))), tidy_b(fit), Smat(extract_Sigma(fit, level = "unit", part = "total")$Sigma, "SB")); o$d.sigma_eps <- fit$report$sigma_eps; o$conv <- conv_r(fit); o$.rule <- "exact"; o
}
ROW[["str_latent_unique_unit_gaussian"]] <- function(DATADIR) {
  dr <- rep_long(DATADIR)
  fit <- gllvmTMB(value ~ 0 + trait + latent(0 + trait | unitf, d = 1, unique = TRUE), data = dr, unit = "unitf", trait = "trait")
  o <- c(list(ll = as.numeric(logLik(fit))), tidy_b(fit), Smat(extract_Sigma(fit, level = "unit", part = "total")$Sigma, "SB")); o$d.sigma_eps <- fit$report$sigma_eps; o$conv <- conv_r(fit); o$.rule <- "exact"; o
}

## ---- feature (method / extractor) rows on a base Poisson latent fit ----------------------------------
base_fit <- function(DATADIR, id = "pois", fam = poisson(), K = 1) {
  W <- rd(DATADIR, id); df <- longify(W)
  gllvmTMB(value ~ 0 + trait + latent(0 + trait | site, d = K, unique = FALSE), data = df, unit = "site", trait = "trait", family = fam, control = gllvmTMBcontrol(n_init = 1L))
}
ci_tab <- function(ci) {
  ci <- as.data.frame(ci); rn <- if (!is.null(ci$term)) ci$term else rownames(ci)
  lo <- ci[[grep("low|2\\.5", names(ci), value = TRUE)[1]]]; hi <- ci[[grep("upp|97\\.5", names(ci), value = TRUE)[1]]]
  k <- grepl("^traitt[0-9]+$", rn); o <- list(); j <- 0
  for (i in which(k)) { j <- j + 1; o[[paste0("lo.b.t", j)]] <- lo[i]; o[[paste0("hi.b.t", j)]] <- hi[i] }
  o
}
ROW[["ext_logLik_AIC_BIC"]] <- function(DATADIR) { f <- base_fit(DATADIR); list(ll = as.numeric(logLik(f)), aic = AIC(f), bic = BIC(f), nobs = nobs(f), df = attr(logLik(f), "df"), .rule = "Laplace") }
ROW[["ext_vcov"]] <- function(DATADIR) { f <- base_fit(DATADIR); V <- vcov(f); o <- list(); for (i in 1:5) o[[paste0("V.", i, ".", i)]] <- V[i, i]; o$V.1.2 <- V[1, 2]; o }
ROW[["ext_standard_errors"]] <- function(DATADIR) { f <- base_fit(DATADIR); td <- tidy(f); o <- list(x.n_rows = nrow(td), n.fixed = sum(grepl("^traitt", td$term))); c(o, tidy_b(f)[grepl("^se\\.", names(tidy_b(f)))]) }
ROW[["ext_fitted"]] <- function(DATADIR) { f <- base_fit(DATADIR); v <- as.numeric(fit_vals(f)); o <- list(n.cells = length(v)); for (i in 1:10) o[[paste0("f.", i)]] <- v[i]; o }
ROW[["ext_predict"]] <- function(DATADIR) { f <- base_fit(DATADIR); pr <- predict(f, type = "response"); v <- as.numeric(pr$est); o <- list(n.cells = length(v)); for (i in 1:10) o[[paste0("p.", i)]] <- v[i]; o }
ROW[["ext_residuals"]] <- function(DATADIR) { f <- base_fit(DATADIR); v <- residuals(f)$residual; list(n.cells = length(v), x.mean = mean(v)) }
ROW[["ext_simulate"]] <- function(DATADIR) { f <- base_fit(DATADIR); s <- simulate(f, nsim = 2, seed = 1); s <- as.matrix(as.data.frame(s)); list(n.cells = nrow(s), x.n_sims = ncol(s), x.mean = mean(s)) }
ROW[["ext_confint_wald"]] <- function(DATADIR) { f <- base_fit(DATADIR); ci_tab(confint(f, method = "wald")) }
ROW[["ext_confint_profile"]] <- function(DATADIR) { f <- base_fit(DATADIR); ci_tab(confint(f, parm = "traitt1", method = "profile")) }
ROW[["ext_extract_Sigma"]] <- function(DATADIR) { f <- base_fit(DATADIR); Smat(extract_Sigma(f, level = "unit", part = "total")$Sigma) }
ROW[["ext_extract_correlations"]] <- function(DATADIR) { f <- base_fit(DATADIR); S <- extract_Sigma(f, level = "unit", part = "total")$Sigma; C <- cov2cor(S); Smat(C, "R") }
ROW[["ext_extract_communality"]] <- function(DATADIR) { f <- base_fit(DATADIR); x <- extract_communality(f, level = "unit"); v <- as.numeric(if (is.data.frame(x)) x[[grep("comm|est|value", names(x))[1]]] else x); setNames(as.list(v), paste0("c.", seq_along(v))) }
ROW[["ext_extract_ordination_getLV"]] <- function(DATADIR) { f <- base_fit(DATADIR); Z <- as.matrix(getLV(f)); L <- as.matrix(getLoadings(f)); P <- Z %*% t(L); o <- list(); for (i in 1:2) for (j in 1:5) o[[sprintf("ZL.%d.%d", i, j)]] <- P[i, j]; o }
ROW[["ext_anova_lrt"]] <- function(DATADIR) { f1 <- base_fit(DATADIR, K = 1); f2 <- base_fit(DATADIR, K = 2); a <- anova(f1, f2); a <- as.data.frame(a); list(n.rows = nrow(a), ll1 = as.numeric(logLik(f1)), ll2 = as.numeric(logLik(f2)), npar.1 = a$npar[1], npar.2 = a$npar[2], dev.1 = a$deviance[1], dev.2 = a$deviance[2], df.2 = a$df[2], lrt = a$LRT[2], lrt.p = a$p.value[2]) }

## ---- behaviour rows on a Gaussian base fit (both sides must run; numeric output not compared) -------
gbase <- function(DATADIR, id = "gauss") { W <- rd(DATADIR, id); df <- longify(W)
  gllvmTMB(value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE), data = df, unit = "site", trait = "trait", control = gllvmTMBcontrol(n_init = 1L)) }
beh_r <- function(expr_fn) function(DATADIR) { f <- gbase(DATADIR); r <- expr_fn(f, DATADIR); list(beh.ok = 1, x.class = class(r)[1]) }
BEH_R <- list(
 ext_coef_tidy = function(f, D) { tidy(f); coef(f) }, ext_update = function(f, D) update(f),
 ext_extract_Sigma_table = function(f, D) extract_Sigma_table(f),
 ext_extract_residual_cov_cor = function(f, D) { extract_residual_cov(f); extract_residual_cor(f) },
 ext_extract_proportions = function(f, D) extract_proportions(f),
 ext_extract_latent_scores = function(f, D) extract_latent_scores(f),
 ext_ordination_uncertainty = function(f, D) ordination_uncertainty(f),
 ext_extract_loadings = function(f, D) extract_loadings(f),
 ext_getREsd = function(f, D) getREsd(f),
 ext_extract_rotated_loadings_table = function(f, D) extract_rotated_loadings_table(f),
 ext_loading_ci = function(f, D) loading_ci(f),
 ext_flag_unreliable_loadings = function(f, D) flag_unreliable_loadings(f),
 ext_profile_targets_tmbprofile = function(f, D) profile_targets(f),
 ext_diagnostics = function(f, D) { gllvmTMB_diagnose(f); check_gllvmTMB(f); sanity_multi(f) },
 ext_confint_inspect = function(f, D) confint_inspect(f),
 ext_select_lv = function(f, D) { W <- rd(D, "gauss"); df <- longify(W); select_lv(value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE), data = df, d_max = 2, unit = "site", trait = "trait") },
 ext_extract_cutpoints = function(f, D) { W <- rd(D, "ord_probit"); df <- longify(W); g <- gllvmTMB(value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE), data = df, unit = "site", trait = "trait", family = ordinal_probit()); extract_cutpoints(g) }
)
for (nm in names(BEH_R)) ROW[[nm]] <- beh_r(BEH_R[[nm]])

## ---- seed-averaged Monte Carlo drivers (5 Dec, antigravity-1205-mc; rule approved by Shinichi 5 Dec 5:40 AM) --------------------
## RULE: a Monte Carlo row runs a FIXED seed set; per seed it computes a statistic; the seed-average must land within MC_Z (=4) Monte Carlo
## standard errors (sd across seeds / sqrt(#seeds)) of a deterministic target both engines can compute. The result is emitted as a 1/0 flag
## (mc.ok.*) so the unchanged compare.py can compare R and Julia; the seed-averaged mean and its SE go in x.* keys (ignored by compare.py).
MC_Z <- 4   # THE multiplier k (provisional, awaits Shinichi's approval): used for the band around a deterministic target AND for the R-vs-Julia |z| test
## Cross-engine test: z = (mean_R - mean_J) / sqrt(se_R^2 + se_J^2) must satisfy |z| <= MC_Z for every seed-averaged quantity (the x.<name>.mean.<idx> / x.<name>.se.<idx> pairs).
## R cannot see Julia's numbers (the two run as separate processes), so the Julia driver reads this R output file and emits the flag; R emits 1 under the same key.
mc_zflags <- function(o) { for (k in grep("^x\\..*\\.mean\\.", names(o), value = TRUE)) o[[sub("^x\\.(.*)\\.mean\\.(.*)$", "mc.zok.\\1.\\2", k)]] <- 1; o }
mc_ok <- function(v, target) { m <- mean(v); se <- stats::sd(v) / sqrt(length(v)); list(ok = as.numeric(abs(m - target) <= MC_Z * se), mean = m, se = se) }
## ext_predictive_check: R stat_grouped (replicate-mean summary, condition_on_RE = FALSE = marginal replicates, like Julia's simulate(fit, n)); 10 seeds x 200 replicates
ROW[["ext_predictive_check"]] <- function(DATADIR) {
  f <- gbase(DATADIR); n <- nrow(rd(DATADIR, "gauss")); a <- as.numeric(coef(f))
  tot <- diag(extract_Sigma(f, level = "unit", part = "total")$Sigma) + f$report$sigma_eps^2   # total trait variance Sigma_tt
  seeds <- 1:10; cen <- spr <- matrix(NA_real_, length(seeds), 5); obs <- NULL
  for (k in seq_along(seeds)) {
    r <- suppressMessages(predictive_check(f, type = "stat_grouped", stat = "mean", nsim = 200, seed = seeds[k], condition_on_RE = FALSE)); d <- r@data
    cen[k, ] <- d$sim_median; spr[k, ] <- (d$sim_high - d$sim_low) / (2 * qnorm(0.975)); obs <- d$observed
  }
  th_sd <- sqrt(tot / n); o <- list(obs = obs, th.cen = a, th.sd = th_sd)
  for (t in 1:5) { c1 <- mc_ok(cen[, t], a[t]); c2 <- mc_ok(spr[, t], th_sd[t])
    o[[sprintf("mc.ok.cen.%d", t)]] <- c1$ok; o[[sprintf("mc.ok.sd.%d", t)]] <- c2$ok
    o[[sprintf("x.cen.mean.%d", t)]] <- c1$mean; o[[sprintf("x.cen.se.%d", t)]] <- c1$se; o[[sprintf("x.sd.mean.%d", t)]] <- c2$mean; o[[sprintf("x.sd.se.%d", t)]] <- c2$se }
  o <- mc_zflags(o); o$.rule <- "exact"; o
}
## ext_simulate_unit_trait: fully specified two-tier truth (so R and Julia defaults do not enter); 30 seeds; targets from the returned truth
ROW[["ext_simulate_unit_trait"]] <- function(DATADIR) {
  nu <- 60L; m <- 3L; p <- 3L; al <- c(0.5, -0.3, 0.2); LB <- matrix(c(0.8, 0.6, 0.4), p, 1); LW <- matrix(c(0.5, -0.4, 0.3), p, 1)
  pB <- c(0.3, 0.2, 0.4); pW <- c(0.25, 0.3, 0.2); s2 <- 0.5; seeds <- 1:30
  est <- lapply(seeds, function(s) {
    r <- simulate_unit_trait(n_units = nu, n_obs_per_unit = m, n_traits = p, alpha = al, Lambda_B = LB, Lambda_W = LW, psi_B = pB, psi_W = pW, sigma2_eps = s2, seed = s)
    A <- array(r$data$value, dim = c(p, m, nu)); yb <- apply(A, c(1, 3), mean)
    Wm <- matrix(0, p, p); for (u in 1:nu) for (oo in 1:m) { d <- A[, oo, u] - yb[, u]; Wm <- Wm + d %o% d }; Wm <- Wm / (nu * (m - 1))
    list(alpha = rowMeans(yb), SW = Wm, SB = stats::cov(t(yb)) - Wm / m, truth = r$truth) })
  tr <- est[[1]]$truth; SBt <- tr$Lambda_B %*% t(tr$Lambda_B) + diag(tr$psi_B); SWt <- tr$Lambda_W %*% t(tr$Lambda_W) + diag(tr$psi_W + tr$sigma2_eps)
  o <- list(th.alpha = tr$alpha)
  for (t in 1:p) { c1 <- mc_ok(sapply(est, function(e) e$alpha[t]), tr$alpha[t]); o[[sprintf("mc.ok.alpha.%d", t)]] <- c1$ok; o[[sprintf("x.alpha.mean.%d", t)]] <- c1$mean; o[[sprintf("x.alpha.se.%d", t)]] <- c1$se }
  for (i in 1:p) for (j in i:p) for (nm in c("B", "W")) {
    Tt <- if (nm == "B") SBt else SWt; v <- sapply(est, function(e) (if (nm == "B") e$SB else e$SW)[i, j]); c1 <- mc_ok(v, Tt[i, j])
    o[[sprintf("th.S%s.%d.%d", nm, i, j)]] <- Tt[i, j]; o[[sprintf("mc.ok.S%s.%d.%d", nm, i, j)]] <- c1$ok
    o[[sprintf("x.S%s.mean.%d.%d", nm, i, j)]] <- c1$mean; o[[sprintf("x.S%s.se.%d.%d", nm, i, j)]] <- c1$se }
  o <- mc_zflags(o); o$.rule <- "exact"; o
}
## ext_ordiplot: ordiplot() has no random element, so the seed set is a single deterministic evaluation; compares the rotation-invariant
## site-score x loading products Z L' (rows 1..3), like ext_extract_latent_scores
ROW[["ext_ordiplot"]] <- function(DATADIR) {
  f <- gbase(DATADIR); pdf(NULL); on.exit(dev.off()); od <- ordiplot(f); P <- as.matrix(od$scores) %*% t(as.matrix(od$loadings)); o <- list()
  for (u in 1:3) for (j in 1:5) o[[sprintf("ZL.%d.%d", u, j)]] <- P[u, j]
  o$n.sites <- nrow(od$scores); o$.rule <- "exact"; o
}
## ext_bootstrap_Sigma: bootstrap_Sigma(level = "unit"); 10 seeds x 40 replicates; off-diagonal Sigma entries (the diagonal differs by the observation
## variance, which R's latent-only Sigma excludes and Julia's sigma_y_site includes); percentile-CI centre must sit within the band around the estimate
ROW[["ext_bootstrap_Sigma"]] <- function(DATADIR) {
  f <- gbase(DATADIR); seeds <- 1:10; res <- lapply(seeds, function(s) suppressWarnings(suppressMessages(bootstrap_Sigma(f, n_boot = 40, level = "unit", what = "Sigma", seed = s, progress = FALSE))))
  o <- list()
  for (i in 1:4) for (j in (i + 1):5) { ctr <- sapply(res, function(b) (b$ci_lower$Sigma_B[i, j] + b$ci_upper$Sigma_B[i, j]) / 2); est <- res[[1]]$point_est$Sigma_B[i, j]
    lo <- sapply(res, function(b) b$ci_lower$Sigma_B[i, j]); hi <- sapply(res, function(b) b$ci_upper$Sigma_B[i, j]); c1 <- mc_ok(ctr, est)
    o[[sprintf("est.%d.%d", i, j)]] <- est; o[[sprintf("mc.ok.ctr.%d.%d", i, j)]] <- c1$ok; o[[sprintf("in.ci.%d.%d", i, j)]] <- as.numeric(mean(lo) <= est && est <= mean(hi))
    o[[sprintf("x.ctr.mean.%d.%d", i, j)]] <- c1$mean; o[[sprintf("x.ctr.se.%d.%d", i, j)]] <- c1$se; o[[sprintf("x.lo.mean.%d.%d", i, j)]] <- mean(lo); o[[sprintf("x.lo.se.%d.%d", i, j)]] <- sd(lo) / sqrt(length(lo)); o[[sprintf("x.hi.mean.%d.%d", i, j)]] <- mean(hi); o[[sprintf("x.hi.se.%d.%d", i, j)]] <- sd(hi) / sqrt(length(hi)) }
  o <- mc_zflags(o); o$.rule <- "exact"; o
}
## ext_confint_bootstrap: since gllvmTMB PR 2176 (23 Dec) confint(method = "bootstrap") on FIXED effects stops with class gllvmTMB_fixef_bootstrap_not_implemented,
## so this driver ends in that error and the row is REFUSED_IN_R (refused_in_r.tsv). Older builds returned the Wald interval with a message (gllvmTMB issue 2073);
## the fallback check below then gives real_bootstrap = 0 and the row FAILs against Julia's real bootstrap.
ROW[["ext_confint_bootstrap"]] <- function(DATADIR) {
  f <- gbase(DATADIR); msgs <- character(0)
  ci <- withCallingHandlers(confint(f, method = "bootstrap", nsim = 100, seed = 1), message = function(m) { msgs <<- c(msgs, conditionMessage(m)); invokeRestart("muffleMessage") })
  w <- suppressMessages(confint(f, method = "wald")); dmax <- max(abs(ci - w))
  fell_back <- any(grepl("falling back", msgs)) || dmax <= 1e-8
  list(real_bootstrap = as.numeric(!fell_back), x.max_abs_diff_vs_wald = dmax, .note = if (fell_back) "R fixed-effect bootstrap falls back to Wald" else "R fixed-effect bootstrap ran", .rule = "exact")
}

## ---- per-trait slopes, weights, Poisson offset ---------------------------------------------------------
ROW[["cov_gaussian_pertrait_slope"]] <- function(DATADIR) {
  W <- rd(DATADIR, "gauss_x"); df <- longify(W)
  f <- gllvmTMB(value ~ 0 + trait + (0 + trait):x1 + latent(0 + trait | site, d = 1, unique = FALSE), data = df, unit = "site", trait = "trait", control = gllvmTMBcontrol(n_init = 1L))
  td <- tidy(f); o <- list(ll = as.numeric(logLik(f)))
  for (i in seq_len(nrow(td))) { tm <- td$term[i]
    k <- if (grepl("^traitt[0-9]+$", tm)) sub("^trait", "b.", tm) else sub("^traitt([0-9]+):x1$", "g.t\\1", tm)
    o[[k]] <- td$estimate[i]; o[[paste0("se.", k)]] <- td$std.error[i] }
  o$.rule <- "exact"; o
}
ROW[["cov_poisson_offset"]] <- function(DATADIR) {
  W <- rd(DATADIR, "pois_x"); df <- longify(W); df$off <- 0.3 * df$x1
  f <- gllvmTMB(value ~ 0 + trait + offset(off) + latent(0 + trait | site, d = 1, unique = FALSE), data = df, unit = "site", trait = "trait", family = poisson(), control = gllvmTMBcontrol(n_init = 1L))
  std_out(f, 5)
}
ROW[["str_repeatability_twolevel"]] <- function(DATADIR) {
  dr <- rep_long(DATADIR)
  fit <- gllvmTMB(value ~ 0 + trait + latent(0 + trait | unitf, d = 1, unique = TRUE) + latent(0 + trait | obsf, d = 1, unique = TRUE), data = dr, unit = "unitf", unit_obs = "obsf", trait = "trait")
  x <- extract_repeatability(fit); v <- as.numeric(if (is.data.frame(x)) x[[grep("repeat|est|R", names(x))[1]]] else x)
  c(setNames(as.list(v), paste0("rep.", seq_along(v))), list(ll = as.numeric(logLik(fit)), .rule = "exact"))
}

ROW[["ext_extract_repeatability"]] <- function(DATADIR) {
  dr <- rep_long(DATADIR)
  fit <- gllvmTMB(value ~ 0 + trait + latent(0 + trait | unitf, d = 1, unique = TRUE) + latent(0 + trait | obsf, d = 1, unique = TRUE), data = dr, unit = "unitf", unit_obs = "obsf", trait = "trait")
  x <- extract_repeatability(fit); v <- as.numeric(if (is.data.frame(x)) x[[grep("repeat|est|R", names(x))[1]]] else x)
  icc <- as.numeric(extract_ICC_site(fit))
  c(setNames(as.list(v), paste0("rep.", seq_along(v))), setNames(as.list(icc), paste0("icc.", seq_along(icc))), list(ll = as.numeric(logLik(fit)), conv = conv_r(fit), .rule = "exact"))
}

ROW[["cov_gaussian_weights"]] <- fitrow("gauss", gaussian(), 1, rule = "exact", weights_fn = function(df, W) rep(c(1, 2), length.out = nrow(df)))
ROW[["ext_extract_phylo_signal"]] <- function(DATADIR) { L <- phylo_long(DATADIR); fit <- gllvmTMB(value ~ 0 + trait + phylo_latent(species, d = 1, tree = L$tree, unique = TRUE), data = L$df, trait = "trait", unit = "species", cluster = "species"); x <- extract_phylo_signal(fit); list(beh.ok = 1, x.class = class(x)[1]) }

## numeric drivers (4 Dec, antigravity)
ROW[["ext_coef_tidy"]] <- function(DATADIR) {
  f <- gbase(DATADIR); cf <- as.numeric(coef(f)); td <- tidy(f)
  o <- list()
  for (j in seq_along(cf)) o[[paste0("b.t", j)]] <- cf[j]
  for (i in seq_len(nrow(td))) {
    tm <- td$term[i]
    if (grepl("^traitt[0-9]+$", tm)) o[[paste0("se.", sub("^trait", "b.", tm))]] <- td$std.error[i]
  }
  o$.rule <- "exact"; o
}
ROW[["ext_extract_Sigma_table"]] <- function(DATADIR) {
  f <- gbase(DATADIR); tb <- extract_Sigma_table(f); o <- list()
  for (k in seq_len(nrow(tb))) {
    ii <- as.integer(tb$i[k]); jj <- as.integer(tb$j[k])
    if (ii <= jj) o[[sprintf("S.%d.%d", ii, jj)]] <- tb$estimate[k]
  }
  o$.rule <- "exact"; o
}
ROW[["ext_extract_residual_cov_cor"]] <- function(DATADIR) {
  f <- gbase(DATADIR)
  c(Smat(extract_residual_cov(f), "S"), Smat(extract_residual_cor(f), "R"), Smat(getResidualCov(f), "gS"), Smat(getResidualCor(f), "gR"), list(.rule = "exact"))   # gS/gR: gllvm-style aliases (6 Dec PM)
}
ROW[["ext_extract_proportions"]] <- function(DATADIR) {
  f <- gbase(DATADIR); pr <- extract_proportions(f)
  sh <- pr[as.character(pr$component) == "shared_unit", , drop = FALSE]
  o <- list()
  for (k in seq_len(nrow(sh))) {
    j <- as.integer(sub("^t", "", as.character(sh$trait[k])))
    o[[sprintf("prop.shared.%d", j)]] <- sh$proportion[k]
  }
  o$x.n_rows <- as.numeric(nrow(pr)); o$.rule <- "exact"; o
}
ROW[["ext_extract_loadings"]] <- function(DATADIR) {
  f <- gbase(DATADIR); L <- as.matrix(extract_loadings(f))
  c(Smat(L %*% t(L), "LL"), list(.rule = "exact"))
}
ROW[["ext_extract_latent_scores"]] <- function(DATADIR) {
  f <- gbase(DATADIR)
  Z <- as.matrix(extract_latent_scores(f)); L <- as.matrix(extract_loadings(f))
  P <- Z %*% t(L); o <- list(x.n_units = as.numeric(nrow(Z)))
  for (u in 1:3) for (j in 1:5) o[[sprintf("ZL.%d.%d", u, j)]] <- P[u, j]
  o$.rule <- "exact"; o
}
ROW[["ext_extract_rotated_loadings_table"]] <- function(DATADIR) {
  f <- gbase(DATADIR); tb <- extract_rotated_loadings_table(f)
  o <- list(axvar = tb$axis_variance[1], axshare = tb$axis_share[1])
  for (k in seq_len(nrow(tb))) {
    j <- as.integer(sub("^t", "", as.character(tb$trait[k])))
    o[[sprintf("AL.%d", j)]] <- tb$abs_loading[k]
  }
  o$.rule <- "exact"; o
}
ROW[["ext_profile_targets_tmbprofile"]] <- function(DATADIR) {
  f <- gbase(DATADIR); pt <- profile_targets(f)
  o <- list(n.targets = as.numeric(nrow(pt)),
            sigma_eps = pt$estimate[pt$parm == "sigma_eps"][1])   # natural scale on both sides since GLLVModels.jl#1693
  for (i in 1:5) o[[paste0("b.t", i)]] <- pt$estimate[pt$parm == sprintf("b_fix[%d]", i)][1]
  o$.rule <- "exact"; o
}
ROW[["ext_diagnostics"]] <- function(DATADIR) {
  f <- gbase(DATADIR)
  d <- gllvmTMB_diagnose(f); chk <- check_gllvmTMB(f); sanity_multi(f)
  s <- d$sanity
  list(pass.conv = as.numeric(isTRUE(s$converged)),
       pd.hessian = as.numeric(isTRUE(s$pd_hessian)),
       rr_B_min_loading = as.numeric(s$rr_B_min_loading),
       x.max_gradient = as.numeric(s$max_gradient),
       x.max_se = as.numeric(s$max_se),
       x.sdreport_ok = as.numeric(isTRUE(s$sdreport_ok)),
       x.check_rows = as.numeric(nrow(chk)),
       .rule = "exact")
}
ROW[["ext_select_lv"]] <- function(DATADIR) {
  W <- rd(DATADIR, "gauss"); df <- longify(W)
  s <- select_lv(value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE),
                 data = df, d_max = 2, unit = "site", trait = "trait")
  tb <- s$table
  list(ll.K1 = tb$logLik[tb$d == 1][1], ll.K2 = tb$logLik[tb$d == 2][1],
       nsel = as.numeric(s$selected_d),
       x.aic.K1 = tb$aic[tb$d == 1][1], x.aic.K2 = tb$aic[tb$d == 2][1],
       x.bic.K1 = tb$bic[tb$d == 1][1], x.bic.K2 = tb$bic[tb$d == 2][1],
       .rule = "exact")
}
ROW[["ext_extract_cutpoints"]] <- function(DATADIR) {
  W <- rd(DATADIR, "ord_probit"); df <- longify(W)
  g <- gllvmTMB(value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE),
                data = df, unit = "site", trait = "trait", family = ordinal_probit(),
                control = gllvmTMBcontrol(n_init = 1L))
  cp <- extract_cutpoints(g); o <- list()
  for (r in seq_len(nrow(cp))) {
    t_idx <- as.integer(sub("^t", "", as.character(cp$trait[r])))
    k_idx <- as.integer(cp$cutpoint_index[r])
    o[[sprintf("cp.%d.%d", t_idx, k_idx)]] <- cp$tau_estimate[r]
  }
  o$.rule <- "Laplace"; o
}
ROW[["ext_confint_inspect"]] <- function(DATADIR) {
  f <- gbase(DATADIR); o <- list()
  for (j in 1:5) {
    b <- confint_inspect(f, parm = sprintf("b_fix[%d]", j))$bounds
    o[[paste0("wl.b.t", j)]] <- b$wald_lower_natural[1]
    o[[paste0("wu.b.t", j)]] <- b$wald_upper_natural[1]
    o[[paste0("pl.b.t", j)]] <- b$lower_natural[1]
    o[[paste0("pu.b.t", j)]] <- b$upper_natural[1]
    o[[paste0("disagree.b.t", j)]] <- as.numeric(isTRUE(b$wald_profile_disagree_lower[1]) ||
                                                 isTRUE(b$wald_profile_disagree_upper[1]))
  }
  o$.rule <- "exact"; o
}

## numeric drivers (4 Dec, claude-lead2-1204)
sgn_fix <- function(v) if (v[1] < 0) -1 else 1   # one-axis loadings are sign-ambiguous: orient so trait 1 is positive on both sides
ROW[["ext_extract_phylo_signal"]] <- function(DATADIR) {
  L <- phylo_long(DATADIR)
  fit <- gllvmTMB(value ~ 0 + trait + phylo_latent(species, d = 1, tree = L$tree, unique = TRUE), data = L$df, trait = "trait", unit = "species", cluster = "species")
  x <- extract_phylo_signal(fit); o <- list()
  for (k in seq_len(nrow(x))) { o[[sprintf("H2.%d", k)]] <- x$H2[k]; o[[sprintf("C2non.%d", k)]] <- x$C2_non[k]; o[[sprintf("Psi.%d", k)]] <- x$Psi[k]; o[[sprintf("Veta.%d", k)]] <- x$V_eta[k] }
  o$.rule <- "exact"; o
}
cross_mats <- function(DATADIR) {
  rm_ <- function(f) as.matrix(read.csv(file.path(DATADIR, f), check.names = FALSE))
  AH <- rm_("cross_AH.csv"); AP <- rm_("cross_AP.csv"); W <- unname(rm_("cross_W.csv"))
  rownames(AH) <- colnames(AH); rownames(AP) <- colnames(AP); dimnames(W) <- list(rownames(AH), rownames(AP))
  list(AH = AH, AP = AP, W = W)
}
ROW[["ext_make_cross_kernel"]] <- function(DATADIR) {
  AH <- cross_mats(DATADIR)$AH; AP <- cross_mats(DATADIR)$AP; W <- cross_mats(DATADIR)$W
  c(Smat(make_cross_kernel(AH, AP, W, rho = 0.5), "K"), Smat(make_cross_kernel(AH, AP, W, rho = -0.3), "Kn"), list(.rule = "exact"))
}
ROW[["ext_extract_lv_effects"]] <- function(DATADIR) {
  W <- rd(DATADIR, "lvx"); df <- longify(W, "x1")
  fit <- gllvmTMB(value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE, lv = ~ x1), data = df, unit = "site", trait = "trait", control = gllvmTMBcontrol(n_init = 1L))
  ef <- extract_lv_effects(fit, type = "trait_effect"); o <- list(ll = as.numeric(logLik(fit)))
  for (k in seq_len(nrow(ef))) { o[[sprintf("B_lv.%d", k)]] <- ef$estimate[k]; o[[sprintf("se.B_lv.%d", k)]] <- ef$std.error[k] }
  o$.rule <- "exact"; o
}
conf_fit <- function(DATADIR) {
  W <- rd(DATADIR, "conf"); df <- longify(W, character(0))
  gllvmTMB(value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE), data = df, unit = "site", trait = "trait",
           lambda_constraint = list(unit = matrix(c(NA, NA, NA, NA, 0), ncol = 1)), control = gllvmTMBcontrol(n_init = 1L))
}
ROW[["ext_loading_ci"]] <- function(DATADIR) {
  f <- conf_fit(DATADIR); ci <- loading_ci(f, level = "unit", method = "wald")
  s <- sgn_fix(ci$estimate); lo <- if (s > 0) ci$lower else -ci$upper; hi <- if (s > 0) ci$upper else -ci$lower
  o <- list(ll = as.numeric(logLik(f)))
  for (k in seq_len(nrow(ci))) { o[[sprintf("lc.est.%d", k)]] <- s * ci$estimate[k]; o[[sprintf("lc.se.%d", k)]] <- ci$se[k]; o[[sprintf("lc.lo.%d", k)]] <- lo[k]; o[[sprintf("lc.hi.%d", k)]] <- hi[k] }
  o$.rule <- "exact"; o
}
ROW[["ext_loading_profile"]] <- function(DATADIR) {
  f <- conf_fit(DATADIR); pf <- loading_profile(f, level = "unit", entries = cbind(2, 1), n_grid = 7)
  est <- pf$estimate[1]; s <- if (est < 0) -1 else 1; ord <- order(s * pf$profile_value)
  o <- list(est.2 = s * est)
  for (k in seq_along(ord)) { o[[sprintf("pv.%d", k)]] <- s * pf$profile_value[ord[k]]; o[[sprintf("dd.%d", k)]] <- pf$delta_deviance[ord[k]] }
  o$.rule <- "exact"; o
}
ROW[["ext_compare_Sigma_table"]] <- function(DATADIR) {
  # Julia compare_fits_Sigma_table compares the implied Sigma_y = Lambda Lambda' + sigma_eps^2 I of two fits; R's extract_Sigma(part = "total")
  # for this unique = FALSE fit is Lambda Lambda' without the observation residual, so add sigma_eps^2 on the diagonal of both sides (x may be a Sigma table data frame).
  f1 <- gbase(DATADIR, "gauss"); f2 <- gbase(DATADIR, "gauss_x")
  tb <- extract_Sigma_table(f1, level = "unit", part = "total", measure = "covariance", entries = "all")
  tb$estimate <- tb$estimate + ifelse(as.character(tb$trait_i) == as.character(tb$trait_j), f1$report$sigma_eps^2, 0)
  S2 <- extract_Sigma(f2, level = "unit", part = "total")$Sigma
  truth <- S2 + diag(f2$report$sigma_eps^2, nrow(S2))
  cmp <- compare_Sigma_table(tb, truth, measure = "covariance", entries = "all")
  list(frobenius = sqrt(sum(cmp$error^2)), max_abs = max(cmp$abs_error), .rule = "exact")
}
ROW[["ext_profile_cross_rho"]] <- function(DATADIR) {
  AH <- cross_mats(DATADIR)$AH; AP <- cross_mats(DATADIR)$AP; W <- cross_mats(DATADIR)$W
  Wd <- rd(DATADIR, "cross"); df <- longify(Wd, character(0)); df$node <- df$site
  refit <- function(K, rho, ...) {
    rownames(K) <- colnames(K) <- levels(df$node)
    gllvmTMB(value ~ 0 + trait + kernel_latent(node, K = K, d = 1, name = "g", unique = FALSE), data = df, trait = "trait", unit = "node", cluster = "node")
  }
  pr <- profile_cross_rho(AH, AP, W, rho = c(-0.6, -0.3, 0, 0.3, 0.6), refit = refit)
  o <- list()
  for (k in seq_len(nrow(pr))) { o[[sprintf("pll.%d", k)]] <- pr$logLik[k]; o[[sprintf("pdd.%d", k)]] <- pr$delta_deviance[k] }
  o$best_rho <- attr(pr, "best_rho")
  ci <- profile_cross_rho_ci(pr); o$ci.est <- ci$estimate; o$ci.lo <- ci$lower; o$ci.hi <- ci$upper
  o$.rule <- "exact"; o
}

## numeric drivers (4 Dec, gllvm-mij-1204 lane A)
ROW[["ext_flag_unreliable_loadings"]] <- function(DATADIR) {
  f <- conf_fit(DATADIR); fl <- flag_unreliable_loadings(f, null_region = c(-0.5, 0.5), level = "unit", method = "wald")
  s <- sgn_fix(fl$estimate); lo <- if (s > 0) fl$lower else -fl$upper; hi <- if (s > 0) fl$upper else -fl$lower
  o <- list(ll = as.numeric(logLik(f)))
  for (k in seq_len(nrow(fl))) {
    o[[sprintf("fl.est.%d", k)]] <- s * fl$estimate[k]; o[[sprintf("fl.se.%d", k)]] <- fl$se[k]
    o[[sprintf("fl.lo.%d", k)]] <- lo[k]; o[[sprintf("fl.hi.%d", k)]] <- hi[k]
    o[[sprintf("fl.unrel.%d", k)]] <- if (is.na(fl$unreliable[k])) -1 else as.numeric(fl$unreliable[k])   # -1 = NA (pinned entry)
  }
  o$.rule <- "exact"; o
}
ROW[["ext_extract_Omega"]] <- function(DATADIR) {
  f <- gbase(DATADIR); o <- c(list(ll = as.numeric(logLik(f))), Smat(extract_Omega(f)$Omega, "Om")); o$conv <- conv_r(f); o$.rule <- "exact"; o
}
## numeric drivers (4 Dec, gllvm-mij-1204 lane B): coevolution rows on the one-axis kernel_latent fit used by ext_profile_cross_rho (rho = 0.5)
cross_fit <- function(DATADIR) {
  m <- cross_mats(DATADIR); df <- longify(rd(DATADIR, "cross"), character(0)); df$node <- df$site
  K <- make_cross_kernel(m$AH, m$AP, m$W, rho = 0.5); rownames(K) <- colnames(K) <- levels(df$node)
  gllvmTMB(value ~ 0 + trait + kernel_latent(node, K = K, d = 1, name = "g", unique = FALSE), data = df, trait = "trait", unit = "node", cluster = "node")
}
ROW[["ext_extract_Gamma"]] <- function(DATADIR) {
  f <- cross_fit(DATADIR); G <- extract_Gamma(f, level = "g", row_traits = c("t1", "t2"), col_traits = c("t3", "t4"))
  o <- list(ll = as.numeric(logLik(f)))
  for (i in 1:2) for (j in 1:2) o[[sprintf("G.%d.%d", i, j)]] <- G[i, j]
  o$conv <- conv_r(f); o$.rule <- "exact"; o
}
ROW[["ext_extract_coevolution_modules"]] <- function(DATADIR) {
  f <- cross_fit(DATADIR); M <- extract_coevolution_modules(f, level = "g", row_traits = c("t1", "t2"), col_traits = c("t3", "t4"), n_modules = 1)
  ra <- M$row_axes$loading; ca <- M$col_axes$loading; s <- if (ra[1] < 0) -1 else 1   # (U, V) axis pair is sign-ambiguous: orient so the first row loading is positive
  o <- list(sv.1 = M$modules$singular_value[1], share.1 = M$modules$squared_share[1])
  for (k in 1:2) { o[[sprintf("row.%d", k)]] <- s * ra[k]; o[[sprintf("col.%d", k)]] <- s * ca[k] }
  for (i in 1:2) for (j in 1:2) o[[sprintf("R.%d.%d", i, j)]] <- M$R[i, j]
  o$conv <- conv_r(f); o$.rule <- "exact"; o
}
## numeric drivers (4 Dec, lane C)
ROW[["ext_predict_missing_imputed"]] <- function(DATADIR) {
  # imputed(): Gaussian x ~ N(mu_x, s_x^2) covariate model, x missing at 30/150 sites; compares logLik, response intercepts, slope b_x, covariate-model
  # mean/sd, residual sd and the conditional mode of x at EVERY site (observed sites return the observed value) from imputed(fit, rows = "all").
  W <- rd(DATADIR, "mi"); df <- longify(W, "x")
  fit <- gllvmTMB(value ~ 0 + trait + mi(x) + latent(0 + trait | site, d = 1, unique = FALSE), data = df, unit = "site", trait = "trait",
                  family = gaussian(), impute = list(x = x ~ 1), missing = miss_control(predictor = "model"), control = gllvmTMBcontrol(n_init = 1L))
  td <- tidy(fit); o <- list(ll = as.numeric(logLik(fit)))
  for (i in 1:5) { o[[sprintf("b.t%d", i)]] <- td$estimate[td$term == paste0("traitt", i)] }
  o$bx <- td$estimate[td$term == "x"]
  o$mux <- as.numeric(fit$report$beta_mi)[1]; o$sdx <- as.numeric(fit$report$sigma_mi)[1]; o$sigeps <- as.numeric(fit$report$sigma_eps)
  im <- imputed(fit, rows = "all")
  for (k in seq_len(nrow(im))) o[[sprintf("xhat.%d", k)]] <- im$estimate[k]
  o$conv <- conv_r(fit); o$.rule <- "exact"; o
}
ROW[["ext_temporal"]] <- function(DATADIR) {
  # AR1 temporal_indep and temporal_latent(d = 1, unique = TRUE) on the same 40 x 12 x 3 panel; compares logLik, trait means, AR1 phi (extract_temporal),
  # the implied per-trait temporal covariance Sigma_T (indep: diag(var); latent: Lambda Lambda' + diag(Psi), rotation free) and sigma_eps.
  W <- rd(DATADIR, "temporal"); tn <- paste0("t", 1:3)
  df <- data.frame(series = factor(rep(W$series, times = 3)), occasion = rep(W$occasion, times = 3), trait = factor(rep(tn, each = nrow(W)), levels = tn),
                   value = c(W$y1, W$y2, W$y3))
  o <- list(conv = 1)
  for (m in c("indep", "latent")) {
    pre <- substr(m, 1, 3)
    term <- if (m == "indep") "temporal_indep(0 + trait | series, time = occasion)" else "temporal_latent(0 + trait | series, time = occasion, d = 1, unique = TRUE)"
    fit <- gllvmTMB(as.formula(paste("value ~ 0 + trait +", term)), data = df, unit = "series", family = gaussian(), silent = TRUE)
    ex <- extract_temporal(fit); td <- tidy(fit)
    o[[paste0(pre, ".ll")]] <- as.numeric(logLik(fit))
    for (i in 1:3) o[[sprintf("%s.b.t%d", pre, i)]] <- td$estimate[td$term == paste0("traitt", i)]
    o[[paste0(pre, ".phi")]] <- ex$time$value
    S <- if (m == "indep") diag(ex$variance$value) else tcrossprod(ex$loadings) + diag(ex$variance$value)
    for (i in 1:3) for (j in i:3) o[[sprintf("%s.S.%d.%d", pre, i, j)]] <- S[i, j]
    o[[paste0(pre, ".sigeps")]] <- as.numeric(fit$report$sigma_eps)
    o$conv <- min(o$conv, conv_r(fit))
    if (m == "latent") o$ll <- as.numeric(logLik(fit))
  }
  o$.rule <- "exact"; o
}
ROW[["ext_isdm"]] <- function(DATADIR) {
  # isdm_sources(gbif = poisson, lit = poisson, survey = binomial(cloglog)); value ~ 0 + trait + trait:env + trait:src + offset(log_support) + latent(d = 1);
  # compares logLik, the fixed coefficients (by name) and the rotation-free trait covariance Lambda Lambda'.
  W <- rd(DATADIR, "isdm"); tn <- paste0("sp", 1:4); sn <- c("gbif", "lit", "survey")
  df <- data.frame(cell_id = factor(paste0("c", W$cell)), trait = factor(tn[W$trait], levels = tn), isdm_source = sn[W$src],
                   src = factor(sn[W$src], levels = sn), env = W$env, log_support = log(W$support), value = W$value)
  fam <- isdm_sources(gbif = poisson(), lit = poisson(), survey = binomial(link = "cloglog"))
  fit <- suppressMessages(gllvmTMB(value ~ 0 + trait + trait:env + trait:src + offset(log_support) + latent(0 + trait | cell_id, d = 1, unique = FALSE),
                                   data = df, trait = "trait", unit = "cell_id", family = fam, silent = TRUE,
                                   control = gllvmTMBcontrol(optArgs = list(control = list(rel.tol = 1e-14, eval.max = 5000, iter.max = 5000)))))
  # Driver control (not a package default; same as str_phylo_latent_poisson, card Q-N2): nlminb defaults stop at
  # max |grad| 6.5e-4 on this fixture, leaving b.traitsp1_srcsurvey 1.8e-4 relative from the optimum (logLik 8e-9 lower).
  # The tightened run reaches |grad| 7.6e-6 and the Julia value (2.8e-7); Julia does not move with g_tol 1e-6 -> 1e-10
  # (day-gllvm-red-1207, 7 Dec).
  o <- list(ll = as.numeric(logLik(fit)))
  bf <- as.numeric(fit$opt$par[names(fit$opt$par) == "b_fix"]); nm <- fit$X_fix_names; o$nfix <- length(bf)
  for (i in seq_along(bf)) o[[paste0("b.", gsub("[^A-Za-z0-9]+", "_", nm[i]))]] <- bf[i]
  L <- fit$report$Lambda_B; S <- tcrossprod(L)
  for (i in 1:4) for (j in i:4) o[[sprintf("S.%d.%d", i, j)]] <- S[i, j]
  o$conv <- as.numeric(fit$opt$convergence == 0)
  o$.rule <- "Laplace"; o
}
## numeric driver (5 Dec, gllvm-red-1205d): the R-to-Julia bridge. gllvm_julia_fit() runs GLLVModels.jl through JuliaCall;
## the Julia side fits the same data natively, so this row checks the bridge marshalling (Y orientation, family, outputs).
ROW[["ext_gllvm_julia_bridge"]] <- function(DATADIR) {
  jl <- Sys.getenv("GLLVMODELS_JL_PATH"); if (nzchar(jl)) options(gllvmTMB.GLLVModels.jl.path = jl)
  W <- rd(DATADIR, "pois"); Y <- t(as.matrix(W[, ycols(W)]))   # traits x units
  res <- gllvm_julia_fit(Y, family = "poisson", num.lv = 1L)
  o <- list(ll = res$loglik)
  for (j in seq_along(res$alpha)) o[[sprintf("b.t%d", j)]] <- unname(res$alpha[j])
  S <- tcrossprod(res$loadings)   # Lambda Lambda' (res$Sigma also carries a link-scale residual on the diagonal)
  for (i in seq_len(nrow(S))) for (j in i:ncol(S)) o[[sprintf("S.%d.%d", i, j)]] <- S[i, j]
  o$conv <- as.numeric(isTRUE(res$converged)); o$.rule <- "Laplace"; o
}

## numeric drivers (6 Dec, gllvm-day-1206): jonly_* rows whose R twin already exists in gllvmTMB c6a2bce.
## Mappings follow the gllvmTMB draft PRs #2069 (VA), #2070 (fourth corner), #2071 (constrained/RRR), #2072 (EM FA/PPCA);
## no gllvmTMB code is involved. Lambda Lambda' (S.i.j) is compared, never the loadings themselves.
S_keys <- function(S, o = list(), pre = "S") { for (i in seq_len(nrow(S))) for (j in i:ncol(S)) o[[sprintf("%s.%d.%d", pre, i, j)]] <- S[i, j]; o }
ROW[["jonly_va"]] <- function(DATADIR) {
  # Poisson K=1 by variational approximation; Julia loglik is the ELBO, R reports it as -score$negative_elbo_gh
  df <- longify(rd(DATADIR, "pois"))
  fit <- suppressMessages(gllvmTMB(value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE), data = df,
                                   unit = "site", trait = "trait", family = poisson(), control = gllvmTMBcontrol(integration = "va")))
  o <- list(ll = -fit[["score"]][["negative_elbo_gh"]])
  o <- S_keys(tcrossprod(as.matrix(getLoadings(fit))), o)
  o$conv <- as.numeric(fit$diagnostics$convergence == 0); o$.rule <- "VA-ELBO"; o
}
ROW[["jonly_fourthcorner"]] <- function(DATADIR) {
  # fourth corner = per-trait intercepts + x1:tr1 + x2:tr1 with a fixed species trait tr1, latent d=1
  df <- longify(rd(DATADIR, "pois_x")); tr1 <- c(t1 = -1, t2 = -0.5, t3 = 0, t4 = 0.5, t5 = 1); df$tr1 <- tr1[as.character(df$trait)]
  fit <- suppressMessages(gllvmTMB(value ~ 0 + trait + x1:tr1 + x2:tr1 + latent(0 + trait | site, d = 1, unique = FALSE), data = df,
                                   unit = "site", trait = "trait", family = poisson(), control = gllvmTMBcontrol(n_init = 1L)))
  cf <- coef(fit); names(cf) <- sub("^tr1:(x[12])$", "\\1:tr1", names(cf))
  o <- list(ll = as.numeric(logLik(fit)), g.x1_tr1 = unname(cf["x1:tr1"]), g.x2_tr1 = unname(cf["x2:tr1"]))
  for (j in 1:5) o[[sprintf("b.t%d", j)]] <- unname(cf[paste0("traitt", j)])
  o <- S_keys(extract_Sigma(fit, level = "unit", part = "shared")$Sigma, o)
  o$conv <- as.numeric(fit$opt$convergence == 0); o$.rule <- "Laplace"; o
}
ROW[["jonly_rrr_constrained"]] <- function(DATADIR) {
  # constrained ordination: latent(d=1, lv = ~ x1) (main ll); full-rank RRR (K = q = 1) = per-trait Poisson GLM 0 + trait + trait:x1 (m.rrr_*)
  df <- longify(rd(DATADIR, "pois_x"))
  fit <- suppressMessages(gllvmTMB(value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE, lv = ~ x1), data = df,
                                   unit = "site", trait = "trait", family = poisson(), control = gllvmTMBcontrol(n_init = 1L)))
  ef <- suppressMessages(extract_lv_effects(fit, type = "trait_effect")); ef <- ef[order(as.character(ef$trait)), , drop = FALSE]
  o <- list(ll = as.numeric(logLik(fit)))
  for (j in 1:5) o[[sprintf("g.lvx1.t%d", j)]] <- ef$estimate[j]
  o <- S_keys(extract_Sigma(fit, level = "unit", part = "shared")$Sigma, o)
  g <- suppressMessages(gllvmTMB(value ~ 0 + trait + trait:x1, data = df, unit = "site", trait = "trait", family = poisson()))
  cf <- coef(g); o$m.rrr_ll <- as.numeric(logLik(g))
  for (j in 1:5) { o[[sprintf("m.rrr_b.t%d", j)]] <- unname(cf[paste0("traitt", j)]); o[[sprintf("m.rrr_slope.t%d", j)]] <- unname(cf[paste0("traitt", j, ":x1")]) }
  o$conv <- as.numeric(fit$opt$convergence == 0 && g$opt$convergence == 0); o$.rule <- "Laplace"; o
}
ROW[["jonly_em_fa_ppca"]] <- function(DATADIR) {
  # Gaussian K=1: em_fa = latent(unique = TRUE) (main ll, S, psi); ppca_init = latent(unique = FALSE) (m.ppca_*, d.ppca_sigma).
  # Julia fits centred data; R's ML intercepts are the trait means, so the log-likelihoods are comparable.
  df <- longify(rd(DATADIR, "gauss"))
  fa <- suppressMessages(gllvmTMB(value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = TRUE), data = df,
                                  unit = "site", trait = "trait", family = gaussian()))
  Ssh <- extract_Sigma(fa, level = "unit", part = "shared")$Sigma; Sto <- extract_Sigma(fa, level = "unit", part = "total")$Sigma
  o <- S_keys(Ssh, list(ll = as.numeric(logLik(fa)))); ps <- diag(Sto) - diag(Ssh)
  for (j in seq_along(ps)) o[[sprintf("d.psi.%d", j)]] <- unname(ps[j])
  pp <- suppressMessages(gllvmTMB(value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE), data = df,
                                  unit = "site", trait = "trait", family = gaussian()))
  o$m.ppca_ll <- as.numeric(logLik(pp)); o <- S_keys(extract_Sigma(pp, level = "unit", part = "shared")$Sigma, o, "m.ppca_S")
  o$d.ppca_sigma <- as.numeric(pp$report$sigma_eps)
  o$conv <- as.numeric(fa$opt$convergence == 0 && pp$opt$convergence == 0); o$.rule <- "exact"; o
}

## numeric drivers (6 Dec, gllvm-day-1206, second set): pervar Gaussian and unpenalised 9-node AGHQ.
ROW[["jonly_pervar_gaussian"]] <- function(DATADIR) {
  W <- rd(DATADIR, "gauss"); df <- longify(W)
  fit <- gllvmTMB(value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = TRUE), data = df,
                  unit = "site", trait = "trait", control = gllvmTMBcontrol(n_init = 1L))
  o <- std_out(fit, length(ycols(W)))
  # per-trait residual variance phi2_t = unique variance sd_B^2 + fixed Gaussian floor sigma_eps^2 (floor ~ sd(y)/1000)
  v <- as.numeric(fit$report$sd_B)^2 + fit$report$sigma_eps^2
  o <- c(o, rep_(v, "d.phi2"))
  o$.rule <- "exact"
  o
}
ROW[["jonly_aghq"]] <- fitrow("pois", poisson(), 1, rule = "AGHQ9",
  ctl = gllvmTMBcontrol(n_init = 1L, aghq = 9L, aghq_ridge = Inf))   # unpenalised 9-node adaptive GH, matches Julia (no ridge)

# ---- miss rows with a Julia twin on a draft GLLVModels.jl PR (gllvm-build-1206, 6 Dec): #1677 priors, #1678 screen ----
ROW[["miss_fixed_effect_priors"]] <- function(DATADIR) {
  W <- rd(DATADIR, "bin_x"); df <- longify(W, "x1"); p <- length(ycols(W)); tn <- paste0("t", seq_len(p))
  pri <- fixed_effect_priors("logit", paste0("trait", tn), "x1", standardized = TRUE,
                             intercept_scale = 2, slope_scale = 0.5, additional_variance = 0.7)
  fit <- gllvmTMB(value ~ 0 + trait + x1 + latent(0 + trait | site, d = 1, unique = FALSE), data = df,
                  unit = "site", trait = "trait", family = binomial(link = "logit"),
                  control = gllvmTMBcontrol(fixed_effect_priors = pri, se = FALSE, n_init = 1L))
  oc <- fit$objective_components
  b <- fit$opt$par[names(fit$opt$par) == "b_fix"]       # MAP coefficients: p trait intercepts, then x1
  o <- list(ll = -oc$optimization_nll)                    # penalised (MAP) log-likelihood
  for (j in seq_len(p)) o[[paste0("b.t", j)]] <- b[[j]]
  o[["g.x1"]] <- b[[p + 1]]
  o$d.prior_nll <- oc$fixed_effect_prior_nll; o$d.sd_intercept <- pri$sd[1]; o$d.sd_slope <- pri$sd[p + 1]
  o$conv <- as.numeric(fit$opt$convergence == 0)
  o$.rule <- "Laplace"; o
}
ROW[["miss_screen"]] <- function(DATADIR) {
  W <- rd(DATADIR, "bin_logit"); n <- nrow(W)
  Yw <- as.data.frame(W[, ycols(W), drop = FALSE])            # y1..y6, 0/1 (bin_logit, nsize = 1)
  Yw$y7 <- Yw$y1; Yw$y8 <- 1 - Yw$y2; Yw$y9 <- as.numeric(seq_len(n) <= 3)   # duplicate, complement, rare
  p <- ncol(Yw)
  for (j in seq_len(p)) for (i in seq_len(n)) if ((i * 7 + j * 13) %% 23 == 0) Yw[i, j] <- NA
  df <- cbind(unit = factor(seq_len(n)), Yw)
  f <- as.formula(paste0("traits(", paste(names(Yw), collapse = ", "), ") ~ 1 + latent(1 | unit, d = 1)"))
  scr <- suppressWarnings(screen_gllvmTMB(f, data = df, unit = "unit", family = binomial()))
  tr <- screen_table(scr, "traits"); pr <- screen_table(scr, "pairs")
  sev <- c(none = 0, imbalance = 1, extreme_imbalance = 2, moderate = 3, strong = 4, constant = 5, invalid = 6,
           association = 7, strong_association = 8, duplicate = 9, complement = 10, no_overlap = 11)
  o <- list()
  put <- function(k, v) if (length(v) == 1 && is.finite(v)) o[[k]] <<- as.numeric(v)
  for (j in seq_len(p)) {
    r <- tr[match(names(Yw)[j], tr$trait), ]
    put(paste0("q.prev.t", j), r$prevalence); put(paste0("q.nsucc.t", j), r$n_success)
    put(paste0("q.minority.t", j), r$minority_count); put(paste0("q.nobs.t", j), r$n_obs)
    put(paste0("q.sev.t", j), sev[[r$severity]])
  }
  for (i in 1:(p - 1)) for (j in (i + 1):p) {
    r <- pr[pr$trait_i == names(Yw)[i] & pr$trait_j == names(Yw)[j], ]
    k <- paste0(i, ".", j)
    put(paste0("q.phi.", k), r$phi); put(paste0("q.disc.", k), r$discordant_n)
    put(paste0("q.ham.", k), r$hamming_rate); put(paste0("q.npair.", k), r$n_pair)
    put(paste0("q.psev.", k), sev[[r$severity]])
  }
  o$.rule <- "exact"; o
}
# miss_plot_Sigma: draft #1680 (plot data, gllvmTMB_data attribute)
# miss_plot_Sigma (R side). Data behind plot_Sigma_table / plot_Sigma_heatmap / plot_correlations
# on the gauss_k2 Gaussian latent(d = 2) fit. Keys: q.tab.<k> estimates in plotted order,
# q.tabpair.<k> = 10 * i + j of the k-th plotted row (checks the sort), q.hm.<i>.<j> heatmap cells (correlation),
# q.cor.<k> plot_correlations estimates in plotted order.
ROW[["miss_plot_Sigma"]] <- function(DATADIR) {
  W <- rd(DATADIR, "gauss_k2"); df <- longify(W)
  fit <- gllvmTMB(value ~ 0 + trait + latent(0 + trait | site, d = 2, unique = FALSE), data = df,
                  unit = "site", trait = "trait", family = gaussian(), control = gllvmTMBcontrol(n_init = 1L))
  tab <- attr(plot_Sigma_table(fit), "gllvmTMB_data")
  hm <- attr(plot_Sigma_heatmap(fit), "gllvmTMB_data")
  cr <- attr(plot_correlations(fit, tier = "unit"), "gllvmTMB_data")
  trn <- function(x) as.integer(sub("^t", "", as.character(x)))
  o <- list()
  for (k in seq_len(nrow(tab))) {
    o[[sprintf("q.tab.%d", k)]] <- tab$estimate[k]
    o[[sprintf("q.tabpair.%d", k)]] <- 10 * trn(tab$trait_i[k]) + trn(tab$trait_j[k])
  }
  for (k in seq_len(nrow(hm))) o[[sprintf("q.hm.%d.%d", trn(hm$trait_i[k]), trn(hm$trait_j[k]))]] <- hm$estimate[k]
  for (k in seq_len(nrow(cr))) o[[sprintf("q.cor.%d", k)]] <- cr$correlation[k]
  o$.rule <- "plot data"
  o
}
# miss_categorical: draft #1681 (fit_mi_discrete_gllvm; categorical + cumulative_logit, Gaussian, no latent)
## miss_categorical: ONE missing unordered 3-level predictor, categorical() softmax model, 5 Gaussian traits, no latent axes.
## Data built identically on the Julia side from the harness dataset gauss_x: hab = cut(x1, c(-Inf, -0.5, 0.5, Inf)) -> a/b/c,
## missing at the 15 sites with unit %% 10 == 5. Response: trait intercepts + trait-specific slopes on x2 + mi(hab) contrasts.
## Predictor model: hab ~ x2 (softmax, baseline a). Treatment-contrast level effects g.habb, g.habc are shared across traits.
mi_discrete_row <- function(DATADIR, family, ordered_x) {
  W <- rd(DATADIR, "gauss_x"); df <- longify(W, c("x1", "x2")); p <- length(ycols(W))
  hab <- cut(W$x1, c(-Inf, -0.5, 0.5, Inf), labels = c("a", "b", "c"), ordered_result = ordered_x)
  hab[W$unit %% 10 == 5] <- NA
  df$hab <- rep(hab, each = p)
  f <- gllvmTMB(value ~ 0 + trait + (0 + trait):x2 + mi(hab), data = df, unit = "site", trait = "trait", family = gaussian(),
                impute = list(hab = impute_model(hab ~ x2, family = family)), missing = miss_control(predictor = "model"),
                control = gllvmTMBcontrol(n_init = 1L, se = FALSE,
                                          optArgs = list(control = list(rel.tol = 1e-14, eval.max = 5000, iter.max = 5000)), optimizer_passes = 3L))
  # Driver control (not a package default): nlminb defaults stop at max |grad| 2.5e-3 here (beta_x 1.3e-4 off); tightened 1.7e-5.
  par <- f$tmb_obj$env$parList(f$opt$par); bf <- unname(par$b_fix); nm <- colnames(f$tmb_data$X_fix)
  cx <- grep("^hab", nm)
  eff <- as.vector((if (ordered_x) contr.poly(3) else contr.treatment(3)) %*% bf[cx])   # level effects; ordered uses contr.poly -> back to treatment form
  o <- list(ll = as.numeric(logLik(f)))
  for (j in seq_len(p)) { o[[paste0("b.t", j)]] <- bf[match(paste0("traitt", j), nm)] + eff[1]; o[[paste0("g.t", j)]] <- bf[match(paste0("traitt", j, ":x2"), nm)] }
  o$g.habb <- eff[2] - eff[1]; o$g.habc <- eff[3] - eff[1]
  o$d.sigma_eps <- exp(par$log_sigma_eps[1])
  if (ordered_x) {
    th <- as.numeric(par$theta_ord); o$d.cutpoint.1 <- th[1]; o$d.cutpoint.2 <- th[1] + exp(th[2])
    o$d.beta_x.1 <- as.numeric(par$beta_mi)[1]
  } else {
    bm <- matrix(par$beta_mi, nrow = 2, ncol = 2)   # rows: intercept, x2; columns: level b, level c
    for (k in 1:2) for (j in 1:2) o[[sprintf("d.beta_x.%s.%d", c("b", "c")[k], j)]] <- bm[j, k]
  }
  o$conv <- as.numeric(f$opt$convergence == 0); o$.rule <- "exact"; o
}
# One row covers both families: the cumulative_logit fit's keys are renamed (b.t1 -> b.ord_t1, ll -> m.ord_ll, ...).
mi_ord_rename <- function(k) if (k == "ll") "m.ord_ll" else if (grepl("^[bgd]\\.", k)) sub("^([bgd])\\.", "\\1.ord_", k) else NA_character_
ROW[["miss_categorical"]] <- function(DATADIR) {
  o <- mi_discrete_row(DATADIR, categorical(), FALSE); q <- mi_discrete_row(DATADIR, cumulative_logit(), TRUE)
  for (k in names(q)) { nk <- mi_ord_rename(k); if (!is.na(nk)) o[[nk]] <- q[[k]] }
  o$conv <- min(o$conv, q$conv); o
}

## ---- prior-table MAP routes that exist on GLLVModels.jl main (6 Dec, parity-ext-1206) -----------------------
## Both sides take the same brms-style prior table (prior/class/coef/dpar/scale); R names a trait intercept
## "traitt<j>", Julia "t<j>::(Intercept)". ll is the penalised (MAP) log-likelihood; d.prior_nll the prior part.
ROW[["ext_prior_table_probit"]] <- function(DATADIR) {
  W <- rd(DATADIR, "bin_probit"); df <- longify(W); p <- length(ycols(W))
  pt <- data.frame(prior = c("normal(0, 2)", "student_t(0, 1.5, 4)"), class = "fixef", coef = c("traitt1", "traitt3"),
                   dpar = "mu", scale = "link", stringsAsFactors = FALSE)
  fit <- gllvmTMB(value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE), data = df,
                  unit = "site", trait = "trait", family = binomial(link = "probit"),
                  control = gllvmTMBcontrol(priors = pt, se = FALSE, n_init = 1L))
  oc <- fit$objective_components
  b <- fit$opt$par[names(fit$opt$par) == "b_fix"]
  o <- list(ll = -oc$optimization_nll)
  for (j in seq_len(p)) o[[paste0("b.t", j)]] <- b[[j]]
  S <- extract_Sigma(fit, level = "unit", part = "shared")$Sigma
  for (i in seq_len(nrow(S))) for (j in i:ncol(S)) o[[sprintf("S.%d.%d", i, j)]] <- S[i, j]
  o$d.prior_nll <- oc$fixed_effect_prior_nll
  o$conv <- as.numeric(fit$opt$convergence == 0)
  o$.rule <- "Laplace"; o
}
ROW[["ext_prior_table_gaussian"]] <- function(DATADIR) {
  W <- rd(DATADIR, "gauss"); df <- longify(W); p <- length(ycols(W))
  pt <- data.frame(prior = c("normal(0, 2)", "gamma(0.8, 2)"), class = c("fixef", "residual_sd"),
                   coef = c("traitt1", "(Intercept)"), dpar = c("mu", "sigma"), scale = c("link", "natural_sd"),
                   stringsAsFactors = FALSE)
  fit <- gllvmTMB(value ~ 0 + trait, data = df, unit = "site", trait = "trait", family = gaussian(),
                  control = gllvmTMBcontrol(priors = pt, se = FALSE, n_init = 1L))
  oc <- fit$objective_components
  b <- fit$opt$par[names(fit$opt$par) == "b_fix"]
  o <- list(ll = -oc$optimization_nll)
  for (j in seq_len(p)) o[[paste0("b.t", j)]] <- b[[j]]
  o$d.sigma_eps <- fit$report$sigma_eps
  o$d.prior_nll <- sum(unlist(oc[grepl("prior_nll$", names(oc))]))
  o$conv <- as.numeric(fit$opt$convergence == 0)
  o$.rule <- "exact"; o
}

## ---- parity-ext2-1206 (6 Dec PM): boundary LRT, compare_loadings, rotate_loadings, temporal methods ------------
## chibar2_pvalue/variance_lrt are pure functions: a fixed grid plus the LRT between each side's own K=1 and K=2 fits.
ROW[["ext_boundary_lrt"]] <- function(DATADIR) {
  o <- list()
  for (q in 1:3) for (s in c(0.5, 2, 5, 11)) o[[sprintf("p.q%d.%g", q, s)]] <- chibar2_pvalue(s, q)
  f1 <- base_fit(DATADIR, K = 1); f2 <- base_fit(DATADIR, K = 2)
  v <- variance_lrt(as.numeric(logLik(f2)), as.numeric(logLik(f1)), n_boundary = 2L)
  o$lrt <- v$LRT; o$lrt.p <- v$pvalue; o$.rule <- "Laplace"; o
}
## compare_loadings(Lambda_a, Lambda_b): orthogonal Procrustes of fixed matrices (no fit), so values are exact.
ROW[["ext_compare_loadings"]] <- function(DATADIR) {
  A <- matrix(c(0.9, 0.7, 0.2, -0.3, 0.5, 0.1, 0.4, 0.8, 0.6, -0.2), 5, 2)
  th <- 0.6; Rt <- matrix(c(cos(th), sin(th), -sin(th), cos(th)), 2, 2)
  B <- A %*% Rt + matrix(c(0.05, -0.02, 0.03, 0, 0.01, -0.04, 0.02, 0, 0.03, -0.01), 5, 2)
  cl <- compare_loadings(A, B); o <- list(fro = cl$frobenius)
  for (k in 1:2) o[[sprintf("cor.%d", k)]] <- cl$cor_per_factor[k]
  for (i in 1:2) for (j in 1:2) o[[sprintf("R.%d.%d", i, j)]] <- cl$R[i, j]
  for (i in 1:5) for (k in 1:2) o[[sprintf("Ar.%d.%d", i, k)]] <- cl$Lambda_a_rot[i, k]
  o$.rule <- "exact"; o
}
## rotate_loadings(fit): varimax and promax of the unit-level loadings of the Gaussian K=2 fit (order_axes, sign_anchor auto).
ROW[["ext_rotate_loadings"]] <- function(DATADIR) {
  W <- rd(DATADIR, "gauss_k2"); df <- longify(W)
  f <- gllvmTMB(value ~ 0 + trait + latent(0 + trait | site, d = 2, unique = FALSE), data = df, unit = "site", trait = "trait", control = gllvmTMBcontrol(n_init = 1L))
  o <- list(ll = as.numeric(logLik(f)))
  for (m in c("varimax", "promax")) {
    rl <- rotate_loadings(f, method = m); L <- as.matrix(rl$Lambda)
    for (i in seq_len(nrow(L))) for (k in 1:2) o[[sprintf("%s.L.%d.%d", substr(m, 1, 3), i, k)]] <- L[i, k]
  }
  o$.rule <- "exact"; o
}
## Temporal methods on the ext_temporal panel (40 series x 12 occasions x 3 traits): temporal_dep fit (logLik, phi, Lambda Lambda'),
## forecast_temporal (est, se.fit) for series 1-2 at occasions 13-14, profile_temporal CI of phi, compare_temporal logLik/df/AIC.
ROW[["ext_temporal_methods"]] <- function(DATADIR) {
  W <- rd(DATADIR, "temporal"); tn <- paste0("t", 1:3)
  df <- data.frame(series = factor(rep(W$series, times = 3)), occasion = rep(W$occasion, times = 3), trait = factor(rep(tn, each = nrow(W)), levels = tn),
                   value = c(W$y1, W$y2, W$y3))
  ft <- function(term) gllvmTMB(as.formula(paste("value ~ 0 + trait +", term)), data = df, unit = "series", family = gaussian(), silent = TRUE)
  fi <- ft("temporal_indep(0 + trait | series, time = occasion)")
  fl <- ft("temporal_latent(0 + trait | series, time = occasion, d = 1, unique = TRUE)")
  fd <- ft("temporal_dep(0 + trait | series, time = occasion)")
  o <- list(ll = as.numeric(logLik(fd)))
  ex <- extract_temporal(fd); o$dep.phi <- ex$time$value; S <- tcrossprod(ex$loadings)
  for (i in 1:3) for (j in i:3) o[[sprintf("dep.S.%d.%d", i, j)]] <- S[i, j]
  nd <- expand.grid(trait = factor(tn, levels = tn), occasion = 13:14, series = factor(c("1", "2"), levels = levels(df$series)))
  fc <- forecast_temporal(fi, nd, se.fit = TRUE)
  for (k in seq_len(nrow(fc))) { o[[sprintf("fc.est.%d", k)]] <- fc$est[k]; o[[sprintf("fc.se.%d", k)]] <- fc$se.fit[k] }
  pt <- profile_temporal(fi); o$pr.est <- pt[["estimate"]]; o$pr.lo <- pt[["lower"]]; o$pr.hi <- pt[["upper"]]
  ct <- compare_temporal(indep = fi, latent = fl)
  for (k in 1:2) { o[[sprintf("cmp.ll.%d", k)]] <- ct$logLik[k]; o[[sprintf("cmp.df.%d", k)]] <- ct$df[k]; o[[sprintf("cmp.aic.%d", k)]] <- ct$AIC[k] }
  eo <- extract_ordination(fl); for (i in 1:3) o[[sprintf("ord.L.%d", i)]] <- eo$loadings[i, 1]; for (i in 1:10) o[[sprintf("ord.z.%d", i)]] <- eo$scores[i, 1]
  o$.rule <- "exact"; o
}

## tmbprofile_wrapper (6 Dec PM, parity-ext2-1206): profile CI of b_fix[1], b_fix[2] (estimate, lower, upper) and of sigma_eps on the natural
## scale (R transform = exp; Julia reports the sigma_eps bounds on the natural scale). The Julia sigma_eps estimate is on the log scale, so not compared.
ROW[["ext_tmbprofile_wrapper"]] <- function(DATADIR) {
  f <- gbase(DATADIR); o <- list(ll = as.numeric(logLik(f)))
  for (k in 1:2) { tp <- tmbprofile_wrapper(f, name = "b_fix", which = k)
    o[[sprintf("b%d.est", k)]] <- tp[["estimate"]]; o[[sprintf("b%d.lo", k)]] <- tp[["lower"]]; o[[sprintf("b%d.hi", k)]] <- tp[["upper"]] }
  ts <- tmbprofile_wrapper(f, name = "log_sigma_eps", which = 1L, transform = exp); o$sig.lo <- ts[["lower"]]; o$sig.hi <- ts[["upper"]]
  o$.rule <- "exact"; o
}

## ---- second fixtures (night-gllvm-1206n, 6 Dec): same fitrow call as the base row, on a second dataset (new seed, or ~10% missing
## response cells: R drops the NA rows of the long data, Julia passes a mask). Datasets: SPEC2 in sim_data.R.
ROW[["fam_poisson_log_s2"]] <- fitrow("pois_s2", poisson(), 1)
ROW[["fam_binomial_logit_s2"]] <- fitrow("bin_logit_s2", binomial(link = "logit"), 1)
ROW[["fam_nbinom2_s2"]] <- fitrow("nb2_s2", nbinom2(), 1, disp = function(f) rep_(f$report$phi_nbinom2, "d.phi"))
ROW[["fam_gamma_log_s2"]] <- fitrow("gamma_s2", Gamma(link = "log"), 1, disp = function(f) rep_(f$report$phi_gamma, "d.phi"))
ROW[["fam_beta_logit_s2"]] <- fitrow("beta_s2", Beta(), 1, disp = function(f) rep_(f$report$phi_beta, "d.phi"))
ROW[["fam_gaussian_k2_s2"]] <- fitrow("gauss_k2_s2", gaussian(), 2, rule = "exact", disp = function(f) list(d.sigma_eps = f$report$sigma_eps))
# nlminb default rel.tol stops short on this flat ordinal likelihood (Julia logLik higher by 4e-8, S.1.1 off by 1.2e-4 relative): same
# tightened convergence setting as fam_ordinal_logit; the comparison tolerance is untouched.
ROW[["fam_ordinal_probit_s2"]] <- fitrow("ord_probit_s2", ordinal_probit(), 1, disp = function(f) rep_(f$report$ordinal_cutpoints, "d.cut"),
  ctl = gllvmTMBcontrol(n_init = 1L, optArgs = list(control = list(rel.tol = 1e-14, eval.max = 2000, iter.max = 2000))))
ROW[["fam_poisson_missing_cells"]] <- fitrow("pois_na", poisson(), 1)
ROW[["fam_binomial_missing_cells"]] <- fitrow("bin_na", binomial(link = "logit"), 1)
ROW[["fam_nbinom2_missing_cells"]] <- fitrow("nb2_na", nbinom2(), 1, disp = function(f) rep_(f$report$phi_nbinom2, "d.phi"))
ROW[["fam_gamma_missing_cells"]] <- fitrow("gamma_na", Gamma(link = "log"), 1, disp = function(f) rep_(f$report$phi_gamma, "d.phi"))

## ---- second fixtures, batch B (night-gllvm-1206n, 6 Dec): same calls as the base rows on SPEC3 datasets; plus varying trials
## (bin_ntv, per-unit N in 2..10) and offsets on NB2 (nb2_x) and cloglog Binomial (bin_cloglog); offset 0.3 * x1, as cov_poisson_offset.
ROW[["fam_nbinom1_s2"]] <- fitrow("nb1_s2", nbinom1(), 1, disp = function(f) rep_(f$report$phi_nbinom1, "d.phi"))
ROW[["fam_tweedie_s2"]] <- fitrow("tweedie_s2", tweedie(p = 1.5), 1, disp = function(f) rep_(f$report$phi_tweedie, "d.phi"))
ROW[["fam_lognormal_s2"]] <- fitrow("lognormal_s2", lognormal(), 1, disp = function(f) list(d.sigma = f$report$sigma_eps))
ROW[["fam_truncated_poisson_s2"]] <- fitrow("trpois_s2", truncated_poisson(), 1)
ROW[["fam_betabinomial_s2"]] <- fitrow("betabin_s2", betabinomial(), 1, weights_fn = function(df, W) df$N, disp = function(f) rep_(f$report$phi_betabinom, "d.phi"))
ROW[["fam_zi_poisson_s2"]] <- fitrow("zip_s2", zi_poisson(), 1, disp = function(f) rep_(f$report$zi, "d.zi"))
ROW[["fam_student_fixed_df_s2"]] <- fitrow("student_s2", student(df = 4), 1, disp = function(f) rep_(f$report$sigma_student, "d.sigma"))
ROW[["fam_binomial_probit_s2"]] <- fitrow("bin_probit_s2", binomial(link = "probit"), 1)
ROW[["fam_binomial_cloglog_s2"]] <- fitrow("bin_cloglog_s2", binomial(link = "cloglog"), 1)
ROW[["fam_ordinal_logit_s2"]] <- fitrow("ord_logit_s2", ordinal_logit(), 1, disp = function(f) rep_(f$report$ordinal_cutpoints, "d.cut"),
  ctl = gllvmTMBcontrol(n_init = 1L, optArgs = list(control = list(rel.tol = 1e-14, eval.max = 2000, iter.max = 2000))))   # as fam_ordinal_logit
ROW[["fam_poisson_log_k2_s2"]] <- fitrow("pois_k2_s2", poisson(), 2)
ROW[["fam_binomial_varying_trials"]] <- fitrow("bin_ntv", binomial(link = "logit"), 1, weights_fn = function(df, W) df$N)
offrow <- function(id, fam, disp = NULL) function(DATADIR) {
  W <- rd(DATADIR, id); df <- longify(W); df$off <- 0.3 * df$x1
  f <- gllvmTMB(value ~ 0 + trait + offset(off) + latent(0 + trait | site, d = 1, unique = FALSE), data = df, unit = "site", trait = "trait", family = fam, control = gllvmTMBcontrol(n_init = 1L))
  o <- std_out(f, length(ycols(W))); if (!is.null(disp)) o <- c(o, disp(f)); o$.rule <- "Laplace"; o
}
ROW[["cov_nbinom2_offset"]] <- offrow("nb2_x", nbinom2(), disp = function(f) rep_(f$report$phi_nbinom2, "d.phi"))
ROW[["cov_binomial_offset"]] <- offrow("bin_cloglog", binomial(link = "cloglog"))   # R allows binomial offsets with cloglog only

## ---- second fixtures, batch C (night-gllvm-1206n, 6 Dec): covariate rows on a second dataset (SPEC4), and K = 2 for Binomial, NB2, Gamma.
## CTL_TIGHT: on four of these fits nlminb defaults stop short (Julia logLik higher by 1e-8 to 9e-8; one quantity 1.1e-4 to 2.6e-4 off).
## Same convergence setting as fam_ordinal_logit; the comparison tolerance is untouched.
CTL_TIGHT <- gllvmTMBcontrol(n_init = 1L, optArgs = list(control = list(rel.tol = 1e-14, eval.max = 2000, iter.max = 2000)))
ROW[["cov_poisson_x_s2"]] <- fitrow("pois_x_s2", poisson(), 1, rhs = " + x1")
ROW[["cov_binomial_x_s2"]] <- fitrow("bin_x_s2", binomial(), 1, rhs = " + x1", ctl = CTL_TIGHT)
ROW[["cov_nbinom2_x_s2"]] <- fitrow("nb2_x_s2", nbinom2(), 1, rhs = " + x1", disp = function(f) rep_(f$report$phi_nbinom2, "d.phi"), ctl = CTL_TIGHT)
ROW[["cov_ordinal_x_s2"]] <- fitrow("ord_x_s2", ordinal_probit(), 1, rhs = " + x1")
ROW[["cov_gaussian_x_s2"]] <- fitrow("gauss_x_s2", gaussian(), 1, rhs = " + x1", rule = "exact", disp = function(f) list(d.sigma_eps = f$report$sigma_eps))
ROW[["fam_binomial_logit_k2"]] <- fitrow("bin_k2", binomial(link = "logit"), 2, ctl = CTL_TIGHT)
ROW[["fam_nbinom2_k2"]] <- fitrow("nb2_k2", nbinom2(), 2, disp = function(f) rep_(f$report$phi_nbinom2, "d.phi"), ctl = CTL_TIGHT)
ROW[["fam_gamma_log_k2"]] <- fitrow("gamma_k2", Gamma(link = "log"), 2, disp = function(f) rep_(f$report$phi_gamma, "d.phi"))

## ---- second fixtures, batch D (night-gllvm-1206n, 6 Dec): structured rows on a second dataset. phylo2 (50-species tree), gauss_rep_unbal
## (1-6 replicates per unit), kern2 (exponential spatial kernel). Same calls as the base rows; helpers take the dataset and file names.
phy_row2 <- function(id, nwk, rhs, level = "phy") function(DATADIR) {
  W <- rd(DATADIR, id); tree <- ape::read.tree(file.path(DATADIR, nwk))
  df <- longify(W); df$species <- factor(W$species[match(df$site, W$unit)], levels = tree$tip.label)
  fit <- gllvmTMB(as.formula(paste0("value ~ 0 + trait + ", rhs)), data = df, trait = "trait", unit = "species", cluster = "species")
  o <- c(list(ll = as.numeric(logLik(fit))), tidy_b(fit), Smat(extract_Sigma(fit, level = level, part = "total")$Sigma))
  o$d.sigma_eps <- fit$report$sigma_eps; o$conv <- as.numeric(fit$opt$convergence == 0); o$.rule <- "exact"; o
}
ROW[["str_phylo_latent_d1_s2"]] <- phy_row2("phylo2", "phylo2.nwk", "phylo_latent(species, d = 1, tree = tree, unique = FALSE)")
ROW[["str_phylo_latent_unique_s2"]] <- phy_row2("phylo2", "phylo2.nwk", "phylo_latent(species, d = 1, tree = tree, unique = TRUE)")
ROW[["str_phylo_indep_s2"]] <- phy_row2("phylo2", "phylo2.nwk", "phylo_indep(0 + trait | species, tree = tree)")
ROW[["str_phylo_dep_s2"]] <- phy_row2("phylo2", "phylo2.nwk", "phylo_dep(0 + trait | species, tree = tree)")
unit_row2 <- function(id, rhs) function(DATADIR) {
  Wr <- rd(DATADIR, id); dr <- longify(Wr); dr$unitf <- factor(rep(Wr$unit, each = length(ycols(Wr))))
  fit <- gllvmTMB(as.formula(paste0("value ~ 0 + trait + ", rhs)), data = dr, unit = "unitf", trait = "trait")
  o <- c(list(ll = as.numeric(logLik(fit))), tidy_b(fit), Smat(extract_Sigma(fit, level = "unit", part = "total")$Sigma, "SB")); o$d.sigma_eps <- fit$report$sigma_eps; o$.rule <- "exact"; o
}
ROW[["str_dep_unit_gaussian_unbal"]] <- unit_row2("gauss_rep_unbal", "dep(0 + trait | unitf)")
ROW[["str_indep_unit_gaussian_unbal"]] <- unit_row2("gauss_rep_unbal", "indep(0 + trait | unitf)")
ROW[["str_latent_unique_unit_gaussian_unbal"]] <- unit_row2("gauss_rep_unbal", "latent(0 + trait | unitf, d = 1, unique = TRUE)")
ROW[["str_kernel_latent_s2"]] <- function(DATADIR) {
  W <- rd(DATADIR, "kern2"); K <- as.matrix(read.csv(file.path(DATADIR, "kern2_K.csv"))); lv <- as.character(W$unit)
  rownames(K) <- colnames(K) <- lv; df <- longify(W); df$individual <- factor(as.character(df$site), levels = lv)
  fit <- gllvmTMB(value ~ 0 + trait + kernel_latent(individual, K = K, d = 1, name = "g", unique = FALSE), data = df, trait = "trait", unit = "individual", cluster = "individual")
  o <- c(list(ll = as.numeric(logLik(fit))), tidy_b(fit), Smat(extract_Sigma(fit, level = "g", part = "total")$Sigma)); o$d.sigma_eps <- fit$report$sigma_eps; o$.rule <- "exact"; o
}

## ---- second fixtures, batch E (night-gllvm-1206n, 6 Dec): <row>_e2 runs the base row's own code unchanged on a data directory in which
## each base dataset (pois, gauss, gauss_k2, gauss_x, pois_x, pois_k2, ord_probit, bin_logit, bin_probit) is an alias of its seed-2 copy
## (<id>_e2, sim_data.R SPEC5); every other file is the original. Rows whose output did not change, and rows that compare only a cell count, were not added.
E2_MAP <- c(gauss = "gauss_e2", pois = "pois_e2", gauss_k2 = "gauss_k2_e2", gauss_x = "gauss_x_e2", pois_x = "pois_x_e2",
            pois_k2 = "pois_k2_e2", ord_probit = "ord_probit_e2", bin_logit = "bin_logit_e2", bin_probit = "bin_probit_e2")
e2_dir <- function(DATADIR) {
  src <- normalizePath(DATADIR); d <- tempfile("e2data"); dir.create(d)
  for (f in list.files(src)) file.symlink(file.path(src, f), file.path(d, f))
  for (k in names(E2_MAP)) { t <- file.path(d, paste0(k, ".csv")); unlink(t); file.symlink(file.path(src, paste0(E2_MAP[[k]], ".csv")), t) }
  d
}
E2_ROWS <- c("ext_logLik_AIC_BIC", "ext_coef_tidy", "ext_vcov", "ext_standard_errors", "ext_fitted", "ext_predict", "ext_confint_wald", "ext_confint_profile", "ext_extract_Sigma", "ext_extract_Sigma_table", "ext_extract_communality", "ext_extract_correlations", "ext_extract_residual_cov_cor", "ext_extract_proportions", "ext_extract_ordination_getLV", "ext_extract_latent_scores", "ext_extract_loadings", "ext_extract_Omega", "ext_extract_cutpoints", "ext_extract_rotated_loadings_table", "ext_select_lv", "ext_anova_lrt", "ext_profile_targets_tmbprofile", "ext_diagnostics", "ext_confint_inspect", "ext_compare_Sigma_table", "ext_prior_table_probit", "ext_prior_table_gaussian", "jonly_va", "jonly_rrr_constrained", "jonly_fourthcorner", "jonly_pervar_gaussian", "jonly_em_fa_ppca", "jonly_aghq", "ext_boundary_lrt", "ext_tmbprofile_wrapper")
for (b in E2_ROWS) local({ base <- b; ROW[[paste0(base, "_e2")]] <<- function(DATADIR) ROW[[base]](e2_dir(DATADIR)) })

## ---- second fixtures, batch F (night-gllvm-1206n, 6 Dec): <row>_seed2 runs the base row code unchanged on a data directory in which every
## file that sim_data.R also wrote to <DATADIR>/seed2 (the whole script rerun with seeds + 1000) is replaced by that copy.
seed2_dir <- function(DATADIR) {
  src <- normalizePath(DATADIR); s2 <- file.path(src, "seed2"); d <- tempfile("seed2data"); dir.create(d)
  for (f in setdiff(list.files(src), "seed2")) file.symlink(if (file.exists(file.path(s2, f))) file.path(s2, f) else file.path(src, f), file.path(d, f))
  d
}
SEED2_ROWS <- c("ext_extract_repeatability", "ext_extract_phylo_signal", "ext_extract_lv_effects", "ext_extract_Gamma", "ext_extract_coevolution_modules", "ext_loading_ci", "ext_loading_profile", "ext_flag_unreliable_loadings", "ext_profile_cross_rho", "ext_make_cross_kernel", "ext_predict_missing_imputed", "ext_temporal", "ext_temporal_methods", "str_animal_latent", "str_repeatability_twolevel")
for (b in SEED2_ROWS) local({ base <- b; ROW[[paste0(base, "_seed2")]] <<- function(DATADIR) ROW[[base]](seed2_dir(DATADIR)) })

## ---- second fixtures, batch G (night-gllvm-1206n, 6 Dec): <row>_seed2 (seed2_dir, batch F) for the last PASS family / covariate rows that had
## no second dataset.
for (b in c("fam_gaussian_identity", "fam_binomial_trials", "fam_truncated_nbinom2", "fam_delta_gamma", "fam_delta_lognormal", "fam_zi_binomial", "cov_gaussian_pertrait_slope")) local({ base <- b; ROW[[paste0(base, "_seed2")]] <<- function(DATADIR) ROW[[base]](seed2_dir(DATADIR)) })

## ---- parameter count (6 Dec PM, parity-ext2-1206): npar = attr(logLik, "df") vs Julia dof(fit), compared only on rows where both
## sides use the generic fitrow helper; every other row drops the key so no one-sided key appears.
NPAR_ROWS <- c("cov_binomial_x", "cov_nbinom2_x", "cov_ordinal_x", "cov_poisson_x", "fam_censored_poisson", "fam_gaussian_missing_cells", "fam_ordinal_logit", "fam_ordinal_probit", "fam_tweedie", "fam_zi_poisson", "fam_betabinomial", "fam_beta_logit", "fam_binomial_cloglog", "fam_binomial_logit", "fam_binomial_probit", "fam_binomial_trials", "fam_gamma_log", "fam_gaussian_identity", "fam_gaussian_k2", "fam_lognormal", "fam_nbinom1", "fam_nbinom2", "fam_poisson_log_k2", "fam_poisson_log", "fam_student_est_df", "fam_student_fixed_df", "fam_truncated_nbinom2", "fam_truncated_poisson")
FV_ROWS <- c("fam_beta_logit", "fam_binomial_cloglog", "fam_binomial_logit", "fam_binomial_probit", "fam_binomial_trials", "fam_gamma_log", "fam_gaussian_identity", "fam_gaussian_k2", "fam_poisson_log_k2", "fam_poisson_log")   # fitted values fv.1-6 (first six cells), 6 Dec PM
NPAR_ROWS <- c(NPAR_ROWS, "fam_poisson_log_s2", "fam_binomial_logit_s2", "fam_nbinom2_s2", "fam_gamma_log_s2", "fam_beta_logit_s2", "fam_gaussian_k2_s2", "fam_ordinal_probit_s2", "fam_poisson_missing_cells", "fam_binomial_missing_cells", "fam_nbinom2_missing_cells", "fam_gamma_missing_cells")   # night-gllvm-1206n second fixtures: base-row lists (missing-cell rows: npar only; R drops NA cells so fv order differs)
FV_ROWS <- c(FV_ROWS, "fam_poisson_log_s2", "fam_binomial_logit_s2", "fam_gamma_log_s2", "fam_beta_logit_s2", "fam_gaussian_k2_s2")
NPAR_ROWS <- c(NPAR_ROWS, "fam_nbinom1_s2", "fam_tweedie_s2", "fam_lognormal_s2", "fam_truncated_poisson_s2", "fam_betabinomial_s2", "fam_zi_poisson_s2", "fam_student_fixed_df_s2", "fam_binomial_probit_s2", "fam_binomial_cloglog_s2", "fam_ordinal_logit_s2", "fam_poisson_log_k2_s2", "fam_binomial_varying_trials")   # night-gllvm-1206n batch B
FV_ROWS <- c(FV_ROWS, "fam_binomial_probit_s2", "fam_binomial_cloglog_s2", "fam_poisson_log_k2_s2")
NPAR_ROWS <- c(NPAR_ROWS, "cov_poisson_x_s2", "cov_binomial_x_s2", "cov_nbinom2_x_s2", "cov_ordinal_x_s2", "fam_binomial_logit_k2", "fam_nbinom2_k2", "fam_gamma_log_k2")   # night-gllvm-1206n batch C
FV_ROWS <- c(FV_ROWS, "fam_binomial_logit_k2", "fam_gamma_log_k2")
for (nm_npar in names(ROW)) ROW[[nm_npar]] <- local({ g <- ROW[[nm_npar]]; keep_np <- nm_npar %in% NPAR_ROWS; keep_fv <- nm_npar %in% FV_ROWS
  function(DATADIR) { o <- g(DATADIR); if (is.list(o)) { if (!keep_np) o$npar <- NULL; if (!keep_fv) o[grepl("^fv\\.", names(o))] <- NULL }; o } })   # own loop name: beh_r() rows read the global nm lazily

## ---- rows of rows5.tsv (22 Dec): cross covariance, separability, slope SD interval, total variance interval, correlation formula.
## They read their own fixtures (rows5_data.R); <row>_seed2 runs the same code on DATADIR/seed2.
source(file.path(here, "rows5_r.R"))
for (b in c("ext_predict_cross_covariance", "ext_diagnose_kernel_separability", "ext_extract_cross_correlations_formula", "ext_slope_sd_ci", "ext_profile_ci_total_variance"))
  local({ base <- b; ROW[[paste0(base, "_seed2")]] <<- function(DATADIR) ROW[[base]](file.path(DATADIR, "seed2")) })
