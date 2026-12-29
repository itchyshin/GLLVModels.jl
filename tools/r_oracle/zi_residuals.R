library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
preferred <- "--responses" %in% args
seed <- 928L
stopifnot(as.character(getRversion()) == "4.5.3")

emit <- function(value, name) {
  write.table(value, file.path(out, paste0(name, ".tsv")), sep = "\t",
              quote = FALSE, row.names = FALSE)
}

fit_report <- function(fit, name, selected = FALSE) {
  stopifnot(fit$opt$convergence == 0L)
  pars <- fit$opt$par
  phi <- if (startsWith(name, "zi_nbinom2")) as.numeric(fit$report$phi_nbinom2) else rep(NA_real_, 3L)
  emit(data.frame(beta = pars[names(pars) == "b_fix"], loading = as.numeric(fit$report$Lambda_B),
                  logit_zi = pars[names(pars) == "logit_zi"], zi = as.numeric(fit$report$zi), phi),
       paste0(name, "-parameters"))
  set.seed(17L)
  before <- .Random.seed
  uniform <- residuals(fit, scale = "uniform", seed = seed)
  normal <- residuals(fit, seed = seed)
  stopifnot(identical(.Random.seed, before), all(uniform$status == "ok"),
            identical(uniform$.row, seq_len(nrow(uniform))),
            isTRUE(all.equal(normal$residual, qnorm(uniform$u), tolerance = 1e-12)))
  set.seed(seed)
  random <- runif(nrow(uniform))
  stopifnot(max(abs(uniform$u - uniform$cdf_lower -
                      (uniform$cdf_upper - uniform$cdf_lower) * random)) < 1e-14)
  emit(uniform, paste0(name, "-uniform"))
  emit(normal, paste0(name, "-normal"))
  if (selected) {
    selected_b <- residuals(fit, scale = "uniform", seed = seed, trait = "b")
    stopifnot(identical(selected_b$.row, uniform$.row[uniform$trait == "b"]),
              max(abs(selected_b$u - selected_b$cdf_lower -
                        (selected_b$cdf_upper - selected_b$cdf_lower) *
                        random[seq_len(nrow(selected_b))])) < 1e-14)
    emit(selected_b, paste0(name, "-selected"))
  }
  uniform
}

for (name in c("zi_poisson", "zi_nbinom2", "zi_binomial")) {
  d <- read.csv(file.path("test", "fixtures", paste0(name, "_p1_data.csv")))
  n <- max(d$site)
  family <- getExportedValue("gllvmTMB", name)()
  control <- gllvmTMBcontrol(se = FALSE)
  grouped <- name == "zi_binomial"
  wide <- data.frame(unit = seq_len(n), setNames(as.data.frame(matrix(d$y, nrow = n)), letters[1:3]))
  if (grouped) wide[c("af", "bf", "cf")] <- as.data.frame(matrix(d$trials - d$y, nrow = n))
  lhs <- if (grouped) "a = cbind(a, af), b = cbind(b, bf), c = cbind(c, cf)" else "a, b, c"
  verb <- if (preferred) "responses" else "traits"
  form <- as.formula(sprintf("%s(%s) ~ 1 + latent(1 | unit, d = 1, unique = FALSE)", verb, lhs))
  fit <- gllvmTMB(form, wide, unit = "unit", family = family, control = control)
  full <- fit_report(fit, name, selected = TRUE)
  stopifnot(identical(full$observed, as.numeric(t(matrix(d$y, nrow = n)))))
  if (!grouped) next

  d$trait <- d$response <- factor(d$trait, labels = letters[1:3])
  d$unit <- factor(d$site)
  d$failure <- d$trials - d$y
  perm <- c(seq.int(2L, nrow(d), 2L), seq.int(1L, nrow(d), 2L))
  shuffled <- d[perm, ]
  label <- if (preferred) "response" else "trait"
  form_long <- as.formula(sprintf(
    "cbind(y, failure) ~ 0 + %s + latent(0 + %s | unit, d = 1, unique = FALSE)", label, label))
  fit_long <- if (preferred) {
    gllvmTMB(form_long, shuffled, response = "response", unit = "unit", family = family, control = control)
  } else {
    gllvmTMB(form_long, shuffled, trait = "trait", unit = "unit", family = family, control = control)
  }
  long <- fit_report(fit_long, "zi_binomial-long", selected = TRUE)
  stopifnot(identical(long$observed, as.numeric(shuffled$y)),
            identical(long$trait, as.character(shuffled[[label]])))
  emit(data.frame(unit = shuffled$site, response = shuffled[[label]]), "zi_binomial-long-order")

  wide$a[1L] <- wide$af[1L] <- 0L
  fit_zero <- gllvmTMB(form, wide, unit = "unit", family = family, control = control)
  zero <- fit_report(fit_zero, "zi_binomial-zero", selected = TRUE)
  stopifnot(nrow(zero) == nrow(full) - 1L, identical(zero$observed, full$observed[-1L]))
}

set.seed(seed)
before <- .Random.seed
stopifnot(runif(1, 0.5, 0.5) == 0.5, identical(before, .Random.seed))
emit(data.frame(first_uniform = runif(1)), "point-interval")
