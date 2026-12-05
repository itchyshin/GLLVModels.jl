# rows_r.R -- R-side row definitions. ROW[[id]] <- function(DATADIR) -> named list of numeric quantities
# KEY CONVENTION (identical on the Julia side):  ll ; b.t<j> trait intercepts ; g.<name> shared covariate effects ;
# se.<key> standard errors ; S.<i>.<j> (i<=j) implied covariance Lambda Lambda' (rotation-invariant; factor loadings are NOT compared directly) ;
# d.<name> dispersion-type parameters ; .rule  integration rule string.
ROW <- list()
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
    o$.rule <- rule
    o
  }
}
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
  fit <- gllvmTMB(value ~ 0 + trait + phylo_latent(species, d = 1, tree = tree, unique = FALSE), data = df, family = poisson(), trait = "trait", unit = "species", cluster = "species")
  o <- c(list(ll = as.numeric(logLik(fit))), tidy_b(fit), Smat(extract_Sigma(fit, level = "phy", part = "total")$Sigma)); o$.rule <- "Laplace"; o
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
  o <- c(list(ll = as.numeric(logLik(fit))), tidy_b(fit), Smat(extract_Sigma(fit, level = "unit", part = "total")$Sigma, "SB")); o$d.sigma_eps <- fit$report$sigma_eps; o$.rule <- "exact"; o
}
ROW[["str_indep_unit_gaussian"]] <- function(DATADIR) {
  dr <- rep_long(DATADIR)
  fit <- gllvmTMB(value ~ 0 + trait + indep(0 + trait | unitf), data = dr, unit = "unitf", trait = "trait")
  o <- c(list(ll = as.numeric(logLik(fit))), tidy_b(fit), Smat(extract_Sigma(fit, level = "unit", part = "total")$Sigma, "SB")); o$d.sigma_eps <- fit$report$sigma_eps; o$.rule <- "exact"; o
}
ROW[["str_latent_unique_unit_gaussian"]] <- function(DATADIR) {
  dr <- rep_long(DATADIR)
  fit <- gllvmTMB(value ~ 0 + trait + latent(0 + trait | unitf, d = 1, unique = TRUE), data = dr, unit = "unitf", trait = "trait")
  o <- c(list(ll = as.numeric(logLik(fit))), tidy_b(fit), Smat(extract_Sigma(fit, level = "unit", part = "total")$Sigma, "SB")); o$d.sigma_eps <- fit$report$sigma_eps; o$.rule <- "exact"; o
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
ROW[["ext_standard_errors"]] <- function(DATADIR) { f <- base_fit(DATADIR); td <- tidy(f); o <- list(x.n_rows = nrow(td), n.fixed = sum(grepl("^traitt", td$term))); o }
ROW[["ext_fitted"]] <- function(DATADIR) { f <- base_fit(DATADIR); v <- as.numeric(fitted(f)$est); o <- list(n.cells = length(v)); for (i in 1:10) o[[paste0("f.", i)]] <- v[i]; o }
ROW[["ext_predict"]] <- function(DATADIR) { f <- base_fit(DATADIR); pr <- predict(f, type = "response"); v <- as.numeric(pr$est); o <- list(n.cells = length(v)); for (i in 1:10) o[[paste0("p.", i)]] <- v[i]; o }
ROW[["ext_residuals"]] <- function(DATADIR) { f <- base_fit(DATADIR); v <- residuals(f)$residual; list(n.cells = length(v), x.mean = mean(v)) }
ROW[["ext_simulate"]] <- function(DATADIR) { f <- base_fit(DATADIR); s <- simulate(f, nsim = 2, seed = 1); s <- as.matrix(as.data.frame(s)); list(n.cells = nrow(s), x.n_sims = ncol(s), x.mean = mean(s)) }
ROW[["ext_confint_wald"]] <- function(DATADIR) { f <- base_fit(DATADIR); ci_tab(confint(f, method = "wald")) }
ROW[["ext_confint_profile"]] <- function(DATADIR) { f <- base_fit(DATADIR); ci_tab(confint(f, parm = "traitt1", method = "profile")) }
ROW[["ext_extract_Sigma"]] <- function(DATADIR) { f <- base_fit(DATADIR); Smat(extract_Sigma(f, level = "unit", part = "total")$Sigma) }
ROW[["ext_extract_correlations"]] <- function(DATADIR) { f <- base_fit(DATADIR); S <- extract_Sigma(f, level = "unit", part = "total")$Sigma; C <- cov2cor(S); Smat(C, "R") }
ROW[["ext_extract_communality"]] <- function(DATADIR) { f <- base_fit(DATADIR); x <- extract_communality(f, level = "unit"); v <- as.numeric(if (is.data.frame(x)) x[[grep("comm|est|value", names(x))[1]]] else x); setNames(as.list(v), paste0("c.", seq_along(v))) }
ROW[["ext_extract_ordination_getLV"]] <- function(DATADIR) { f <- base_fit(DATADIR); Z <- as.matrix(getLV(f)); L <- as.matrix(getLoadings(f)); P <- Z %*% t(L); o <- list(); for (i in 1:2) for (j in 1:5) o[[sprintf("ZL.%d.%d", i, j)]] <- P[i, j]; o }
ROW[["ext_anova_lrt"]] <- function(DATADIR) { f1 <- base_fit(DATADIR, K = 1); f2 <- base_fit(DATADIR, K = 2); a <- anova(f1, f2); a <- as.data.frame(a); list(n.rows = nrow(a), ll1 = as.numeric(logLik(f1)), ll2 = as.numeric(logLik(f2))) }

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
## ext_confint_bootstrap: at the pinned build R's confint(method = "bootstrap") on FIXED effects is not a bootstrap: it informs "Bootstrap on fixed effects is not
## implemented; falling back to wald" and returns the Wald interval. The row therefore compares one thing: is the interval a real bootstrap (1) or the Wald fallback (0)?
## R detects the fallback from the message and from equality with the Wald interval; Julia's confint(method = :bootstrap) is a real bootstrap. The row FAILs on that
## key and is listed in known_gaps.tsv (KNOWN_GAP, on hold pending Shinichi). No Wald-vs-Wald numbers are compared.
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
  c(Smat(extract_residual_cov(f), "S"), Smat(extract_residual_cor(f), "R"), list(.rule = "exact"))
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
            ls.sigma_eps = pt$link_estimate[pt$parm == "sigma_eps"][1])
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
  o$best_rho <- attr(pr, "best_rho"); o$.rule <- "exact"; o
}
