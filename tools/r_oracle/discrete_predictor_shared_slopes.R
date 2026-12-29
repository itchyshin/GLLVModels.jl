# Input designs from test/fixtures/parity_mi_discrete/generate.R.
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
dir.create(dir, showWarnings = FALSE, recursive = TRUE)
selector <- if (named) "response" else "trait"
marker <- if (named) "responses" else "traits"
summary <- list()
for (ordered in c(FALSE, TRUE)) {
  design <- if (ordered) "ordered" else "categorical"
  levels <- if (ordered) c("low", "medium", "high") else c("forest", "grass", "wetland")
  d <- make_dat(if (ordered) 707 else 808, levels, c(-0.5, 0.2, 0.8), ordered)
  if (masked) {
    d$value[as.integer(d$site) %in% c(12L, 14L) | (as.integer(d$site) == 5L & d$trait == "t1")] <- NA
  }
  names(d)[names(d) == "site"] <- "unit"
  names(d)[names(d) == "trait"] <- selector
  w <- reshape(d[, c("unit", selector, "value")], idvar = "unit",
               timevar = selector, direction = "wide")
  names(w) <- sub("^value\\.", "", names(w))
  first <- !duplicated(d$unit)
  w$z <- d$z[first]; w$w <- d$w[first]; w$x <- d$x[first]
  predictor <- impute_model(x ~ z + w, family = if (ordered) cumulative_logit() else categorical())
  formulas <- c(
    long_shared = sprintf("value ~ 0 + %s + z + mi(x)", selector),
    long_mixed = sprintf("value ~ 0 + %s + z + (0 + %s):w + mi(x)", selector, selector))
  for (kind in names(formulas)) {
    long <- startsWith(kind, "long")
    call <- list(as.formula(formulas[[kind]]), if (long) d else w, unit = "unit",
                 family = gaussian(), impute = list(x = predictor),
                 missing = miss_control(response = policy, predictor = "model"),
                 control = gllvmTMBcontrol(se = FALSE, n_init = 1L))
    if (long && named) call$response <- selector
    result <- tryCatch(suppressWarnings(do.call(gllvmTMB, call)), error = identity)
    stopifnot(result$opt$convergence == 0L)
    report <- imputed(result)
    pars <- result$tmb_obj$env$parList(result$opt$par)
    fixed <- data.frame(term = colnames(result$tmb_data$X_fix),
                        estimate = sprintf("%.17g", pars$b_fix))
    fixed <- fixed[fixed$term == "z" | grepl(":w$", fixed$term), , drop = FALSE]
    fixed$term <- sub(paste0("^", selector), "", fixed$term)
    stopifnot(nrow(fixed) == if (kind == "long_mixed") 3L else 1L)
    write.csv(fixed, file.path(dir, paste(design, kind, "fixed.csv", sep = "-")), row.names = FALSE)
    pred <- result$missing_data$predictors$x$conditional_probabilities
    stopifnot(nrow(pred) == nrow(report), max(abs(rowSums(pred) - 1)) < 2e-15)
    cat(design, kind, "convergence", result$opt$convergence, "likelihood",
        sprintf("%.17g", as.numeric(logLik(result))), "\n")
    stats <- data.frame(design, kind, convergence = result$opt$convergence,
                        logLik = sprintf("%.17g", as.numeric(logLik(result))),
                        nobs = nobs(result))
    summary[[length(summary) + 1L]] <- stats
    pd <- as.data.frame(pred)
    names(pd) <- levels
    pd[] <- lapply(pd, function(x) sprintf("%.17g", x))
    write.csv(cbind(level_id = report$level_id, pd),
              file.path(dir, paste(design, kind, "posterior.csv", sep = "-")),
              row.names = FALSE)
  }
}
write.csv(do.call(rbind, summary), file.path(dir, "summary.csv"), row.names = FALSE)
