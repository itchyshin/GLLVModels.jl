# Designs from test/fixtures/parity_mi_discrete/generate.R.
suppressPackageStartupMessages(library(gllvmTMB))
make_dat <- function(seed, labs, effect, ordered_x, n_sites = 60, miss_idx = c(5L, 14L, 27L, 41L, 53L)) {
  set.seed(seed)
  z <- rnorm(n_sites); w <- rnorm(n_sites)
  if (!ordered_x) {
    score <- sin(seq_len(n_sites) / 4) + 0.45 * z - 0.3 * w
    xi <- ifelse(score < -0.35, 1L, ifelse(score < 0.55, 2L, 3L))
  } else {
    eta_x <- 1.1 * z - 0.7 * w
    xi <- cut(eta_x + rnorm(n_sites, sd = 0.5), breaks = c(-Inf, -0.6, 0.6, Inf), labels = FALSE)
  }
  rows <- list()
  for (s in seq_len(n_sites)) {
    eff <- effect[xi[s]]
    rows[[s]] <- data.frame(site = s, trait = c("t1", "t2"),
      value = c(0.6 + eff - 0.3 * z[s], -0.2 + eff + 0.5 * z[s]) + rnorm(2, sd = 0.30),
      xi = xi[s], z = z[s], w = w[s], stringsAsFactors = FALSE)
  }
  dat <- do.call(rbind, rows)
  dat$site <- factor(dat$site, levels = seq_len(n_sites))
  dat$trait <- factor(dat$trait, levels = c("t1", "t2"))
  dat$x <- factor(labs[dat$xi], levels = labs, ordered = ordered_x)
  dat$x[as.integer(dat$site) %in% miss_idx] <- NA
  dat$xi <- NULL
  dat
}

args <- commandArgs(TRUE)
dir <- args[[1L]]
named <- args[[2L]] == "candidate"
policy <- args[[3L]]
masked <- args[[4L]] == "masked"
slopes <- length(args) >= 5L && args[[5L]] == "separate"
dir.create(dir, recursive = TRUE, showWarnings = FALSE)
for (ordered in c(FALSE, TRUE)) {
  label <- if (ordered) "ordered" else "categorical"
  levels <- if (ordered) c("low", "medium", "high") else c("forest", "grass", "wetland")
  d <- make_dat(if (ordered) 707 else 808, levels, c(-0.5, 0.2, 0.8), ordered)
  if (masked) {
    d$value[as.integer(d$site) %in% c(12L, 14L) | (as.integer(d$site) == 5L & d$trait == "t1")] <- NA
  }
  names(d)[names(d) == "site"] <- "unit"
  selector <- if (named) "response" else "trait"
  names(d)[names(d) == "trait"] <- selector
  wide_marker <- if (named) "responses" else "traits"
  wide <- reshape(d[, c("unit", selector, "value")], idvar = "unit",
                  timevar = selector, direction = "wide")
  names(wide) <- sub("^value\\.", "", names(wide))
  first <- !duplicated(d$unit)
  wide$z <- d$z[first]
  wide$w <- d$w[first]
  wide$x <- d$x[first]
  pair <- list(
    long = as.formula(sprintf("value ~ 0 + %s + %smi(x)", selector,
                              if (slopes) sprintf("(0 + %s):z + ", selector) else "")),
    wide = as.formula(sprintf("%s(t1,t2) ~ 1 + %smi(x)", wide_marker,
                              if (slopes) "z + " else ""))
  )
  imputation <- impute_model(x ~ z + w, family = if (ordered) cumulative_logit() else categorical())
  for (format in names(pair)) {
    call <- list(pair[[format]], if (format == "long") d else wide, unit = "unit",
                 family = gaussian(), missing = miss_control(response = policy, predictor = "model"),
                 impute = list(x = imputation), control = gllvmTMBcontrol(se = FALSE, n_init = 1L))
    if (format == "long" && named) call$response <- "response"
    fit <- suppressWarnings(do.call(gllvmTMB, call))
    report <- imputed(fit, variable = "x", rows = "missing", se = TRUE)
    cat(label, format, "convergence", fit$opt$convergence,
        "logLik", sprintf("%.17g", as.numeric(logLik(fit))),
        "missing rows", nrow(report), "columns", paste(names(report), collapse = ","), "\n")
    report$estimate <- sprintf("%.17g", report$estimate)
    write.csv(report, file.path(dir, paste(label, format, "imputed.csv", sep = "-")), row.names = FALSE)
    all_rows <- imputed(fit, variable = "x", rows = "all", se = FALSE)
    all_rows$estimate <- sprintf("%.17g", all_rows$estimate)
    write.csv(all_rows, file.path(dir, paste(label, format, "observed.csv", sep = "-")), row.names = FALSE)
    probability <- fit$missing_data$predictors$x$conditional_probabilities
    stopifnot(nrow(probability) == nrow(report), ncol(probability) == length(levels),
              max(abs(rowSums(probability) - 1)) < 2e-15)
    summary <- if (ordered) drop(probability %*% seq_along(levels)) else max.col(probability, ties.method = "first")
    stopifnot(max(abs(summary - as.numeric(report$estimate))) < 2e-15)
    values <- as.data.frame(probability)
    names(values) <- levels
    values[] <- lapply(values, function(x) sprintf("%.17g", x))
    write.csv(cbind(level_id = report$level_id, values),
              file.path(dir, paste(label, format, "posterior.csv", sep = "-")), row.names = FALSE)
    metrics <- data.frame(logLik = sprintf("%.17g", as.numeric(logLik(fit))), nobs = nobs(fit),
                          convergence = fit$opt$convergence)
    write.csv(metrics, file.path(dir, paste(label, format, "metrics.csv", sep = "-")), row.names = FALSE)
    if (slopes) {
      pars <- fit$tmb_obj$env$parList(fit$opt$par)
      design_names <- colnames(fit$tmb_data$X_fix)
      groups <- c("t1", "t2")
      indices <- vapply(groups, function(label) which(endsWith(design_names, paste0(label, ":z"))), 1L)
      expected <- data.frame(response = groups, slope = sprintf("%.17g", pars$b_fix[indices]))
      write.csv(expected, file.path(dir, paste(label, format, "slopes.csv", sep = "-")),
                row.names = FALSE)
    }
    cat("nobs", nobs(fit), "imputed unit labels", paste(report$level_id, collapse = ","), "\n")
    stopifnot(fit$opt$convergence == 0L)
  }
  for (name in c("t1", "t2", "z", "w")) {
    values <- wide[[name]]
    wide[[name]] <- ifelse(is.na(values), NA_character_, sprintf("%.17g", values))
  }
  write.csv(wide, file.path(dir, paste0(label, "-data.csv")), row.names = FALSE)
}
