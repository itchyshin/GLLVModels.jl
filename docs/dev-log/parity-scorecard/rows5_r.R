# rows5_r.R <row_id> <datadir> <outdir> -- R side of rows5.tsv. Same row and key conventions as rows_r.R (draft PR 1657):
# ROW[[id]](DATADIR) -> named list; `ll` logLik, `.rule` integration rule, everything else compared key by key.
# Run as a script it writes <outdir>/<row_id>.R.tsv; sourced, it only defines the rows.
if (!exists("ROW")) ROW <- list()
r5_mat <- function(DATADIR, f) unname(as.matrix(read.csv(file.path(DATADIR, f), check.names = FALSE)))
r5_long <- function(W) {   # wide y1..yp -> long, trait fastest
  yc <- grep("^y[0-9]+$", names(W), value = TRUE); tn <- paste0("t", seq_along(yc))
  data.frame(W[rep(seq_len(nrow(W)), each = length(yc)), setdiff(names(W), yc), drop = FALSE], row.names = NULL,
             trait = factor(rep(tn, nrow(W)), levels = tn), value = as.vector(t(as.matrix(W[, yc]))))
}
r5_kernel <- function(DATADIR, rho) {
  A <- r5_mat(DATADIR, "cross_AH.csv"); B <- r5_mat(DATADIR, "cross_AP.csv"); W <- r5_mat(DATADIR, "cross_W.csv")
  dimnames(A) <- rep(list(paste0("h", seq_len(nrow(A)))), 2); dimnames(B) <- rep(list(paste0("q", seq_len(nrow(B)))), 2)
  dimnames(W) <- list(rownames(A), rownames(B)); make_cross_kernel(A, B, W, rho = rho)
}

ROW[["ext_predict_cross_covariance"]] <- function(DATADIR) {
  df <- r5_long(read.csv(file.path(DATADIR, "cross.csv"))); df$node <- factor(df$unit)
  K <- r5_kernel(DATADIR, 0.5); rownames(K) <- colnames(K) <- levels(df$node)
  f <- gllvmTMB(value ~ 0 + trait + kernel_latent(node, K = K, d = 1, name = "g", unique = FALSE), data = df, trait = "trait", unit = "node", cluster = "node")
  P <- predict_cross_covariance(f, level = "g", row_levels = c("7", "1", "24", "2"), col_levels = c("40", "25", "31"),
                                row_traits = c("t2", "t1"), col_traits = c("t3", "t4"))
  o <- list(ll = as.numeric(logLik(f)), nrow = nrow(P))
  for (r in seq_len(nrow(P))) {   # keyed by level and trait, so the two row orders do not matter
    k <- paste(P$row_level[r], P$col_level[r], sub("t", "", P$row_trait[r]), sub("t", "", P$col_trait[r]), sep = ".")
    o[[paste0("cov.", k)]] <- P$covariance[r]; o[[paste0("K.", k)]] <- P$kernel_value[r]; o[[paste0("G.", k)]] <- P$gamma_shape[r]
  }
  o$conv <- as.numeric(f$opt$convergence == 0); o$.rule <- "exact"; o
}

r5_sep_out <- function(o, tag, s) {   # classes and recommendations as codes, because compare.py compares numbers only
  cl <- c("near_orthogonal", "moderate", "high"); rec <- c("separable_candidate", "sensitivity_required", "collapse_or_single_covariance")
  for (r in seq_len(nrow(s$pairs))) {
    k <- paste(tag, s$pairs$level_1[r], s$pairs$level_2[r], sep = ".")
    o[[paste0("sim.", k)]] <- s$pairs$similarity[r]; o[[paste0("class.", k)]] <- match(s$pairs$overlap_class[r], cl)
    o[[paste0("rec.", k)]] <- match(s$pairs$recommendation[r], rec)
  }
  o
}
ROW[["ext_diagnose_kernel_separability"]] <- function(DATADIR) {
  phy <- r5_kernel(DATADIR, 0.5); neg <- r5_kernel(DATADIR, -0.9); dst <- r5_mat(DATADIR, "sep_dist.csv"); rnd <- r5_mat(DATADIR, "sep_rand.csv")
  lab <- rownames(phy); dimnames(neg) <- dimnames(dst) <- dimnames(rnd) <- list(lab, lab); rv <- rev(lab)
  o <- r5_sep_out(list(), "four", diagnose_kernel_separability(phy = phy, neg = neg, dst = dst, rnd = rnd))
  o <- r5_sep_out(o, "reord", diagnose_kernel_separability(phy = phy, dst = dst[rv, rv]))               # same nodes, other order
  o <- r5_sep_out(o, "thr", diagnose_kernel_separability(phy = phy, dst = dst, thresholds = c(near_orthogonal = 0.9, high = 0.95)))
  o <- r5_sep_out(o, "diag", diagnose_kernel_separability(a = diag(5), b = diag(5) * 2, c = matrix(1, 5, 5)))   # no off-diagonal signal
  o$.rule <- "exact"; o
}

ROW[["ext_slope_sd_ci"]] <- function(DATADIR) {   # unique() alone: diagonal route, no shared loadings, so `estimate` is the whole slope SD
  df <- r5_long(read.csv(file.path(DATADIR, "slope.csv"))); df$unit <- factor(df$unit); p <- nlevels(df$trait)
  f <- gllvmTMB(value ~ 0 + trait + (0 + trait):x + unique(0 + trait + (0 + trait):x | unit), data = df, trait = "trait", unit = "unit")
  o <- list(ll = as.numeric(logLik(f)), d.sigma_eps = f$report$sigma_eps[1]); td <- tidy(f); sdB <- as.numeric(f$report$sd_B_slope)
  for (r in seq_len(nrow(td))) o[[sub("^traitt([0-9]+)$", "b.t\\1", sub("^traitt([0-9]+):x$", "g.t\\1", td$term[r]))]] <- td$estimate[r]
  for (j in seq_len(p)) o[[paste0("d.sd_int.", j)]] <- sdB[2 * j - 1]
  for (lv in c(95, 80)) { x <- slope_sd_ci(f, level = lv / 100); x <- x[match(paste0("t", seq_len(p)), x$trait), ]   # rows by trait name
    for (j in seq_len(p)) { k <- paste(lv, j, sep = "."); o[[paste0("est.", k)]] <- x$estimate[j]; o[[paste0("lo.", k)]] <- x$lower[j]
      o[[paste0("hi.", k)]] <- x$upper[j]; o[[paste0("selog.", k)]] <- x$se_theta[j] } }
  o$conv <- as.numeric(f$opt$convergence == 0); o$.rule <- "exact"; o
}

ROW[["ext_profile_ci_total_variance"]] <- function(DATADIR) {   # one row per unit and trait: Sigma = LL' + Psi, sigma_eps fixed near 0 by gllvmTMB
  df <- r5_long(read.csv(file.path(DATADIR, "total_var.csv"))); df$unit <- factor(df$unit); p <- nlevels(df$trait)
  f <- suppressMessages(gllvmTMB(value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = TRUE), data = df, trait = "trait", unit = "unit"))
  o <- list(ll = as.numeric(logLik(f))); td <- tidy(f)
  for (r in seq_len(nrow(td))) o[[sub("^traitt([0-9]+)$", "b.t\\1", td$term[r])]] <- td$estimate[r]
  x <- profile_ci_total_variance(f, level = 0.95); x <- x[match(paste0("t", seq_len(p)), x$trait), ]   # rows by trait name
  stopifnot(x$method == "profile")
  for (j in seq_len(p)) { o[[paste0("est.95.", j)]] <- x$estimate[j]; o[[paste0("lo.95.", j)]] <- x$lower[j]; o[[paste0("hi.95.", j)]] <- x$upper[j] }
  o$conv <- as.numeric(f$opt$convergence == 0); o$.rule <- "exact"; o
}

nominal_fit <- function(DATADIR) {
  d <- read.csv(file.path(DATADIR, "nominal.csv")); d$unit <- factor(d$unit); d$family <- factor(d$family)
  d$trait <- factor(d$trait, levels = c("g1", "g2", "cat"))
  fam <- list(g = gaussian(), m = multinomial()); attr(fam, "family_var") <- "family"
  suppressMessages(gllvmTMB(value ~ 0 + trait + latent(0 + trait | unit, d = 2, unique = TRUE), data = d, family = fam, trait = "trait", unit = "unit"))
}
ROW[["ext_extract_cross_correlations_formula"]] <- function(DATADIR) {
  f <- nominal_fit(DATADIR); o <- list(.rule = "exact")
  for (lr in c("auto", "none")) {
    x <- extract_cross_correlations(f, link_residual = lr)
    for (r in seq_len(nrow(x))) o[[paste("mr", lr, x$partner[r], sep = ".")]] <- x$multiple_r[r]
  }
  o$conv <- as.numeric(f$opt$convergence == 0); o
}

if (sys.nframe() == 0L) {
  a <- commandArgs(TRUE); suppressPackageStartupMessages(library(gllvmTMB))
  base <- sub("_seed2$", "", a[1]); dat <- if (base == a[1]) a[2] else file.path(a[2], "seed2")
  v <- tryCatch(ROW[[base]](dat), error = function(e) list(.error = conditionMessage(e)))
  meta <- names(v) %in% c(".rule", ".note", ".error")
  txt <- vapply(v, function(x) gsub("[\t\n\r]+", " ", if (is.numeric(x)) format(as.numeric(x), digits = 15) else substr(x, 1, 400)), "")
  writeLines(paste0(ifelse(meta, sub("^\\.", "#", names(v)), names(v)), "\t", txt), file.path(a[3], paste0(a[1], ".R.tsv")))
}
