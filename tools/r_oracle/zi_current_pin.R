# Replay the committed P1 data on the current gllvmTMB pin.
library(gllvmTMB)
args <- commandArgs(TRUE)
output <- args[[1L]]
preferred <- "--responses" %in% args
stopifnot(as.character(getRversion()) == "4.5.3")
toml_vector <- function(x) paste0("[", paste(sprintf("%.17g", as.numeric(x)), collapse = ", "), "]")
con <- file(file.path(output, "reference.toml"), open = "wt")
links <- c(zi_poisson = "log", zi_nbinom2 = "log", zi_binomial = "logit")
for (name in names(links)) {
  source <- file.path("test", "fixtures", paste0(name, "_p1_data.csv"))
  d <- read.csv(source)
  d$unit <- factor(d$site, levels = sort(unique(d$site)))
  d$response <- factor(d$trait, levels = sort(unique(d$trait)))
  d$trait <- d$response
  grouped <- identical(name, "zi_binomial")
  if (grouped) d$failure <- d$trials - d$y
  form <- if (preferred) {
    if (grouped) cbind(y, failure) ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE)
    else y ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE)
  } else {
    if (grouped) cbind(y, failure) ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE)
    else y ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE)
  }
  constructor <- getExportedValue("gllvmTMB", name)
  family <- constructor()
  stopifnot(identical(family$family, name), identical(family$link, links[[name]]),
            identical(constructor(link = links[[name]])$link, links[[name]]),
            identical(eval(call(name, link = as.name(links[[name]])))$link, links[[name]]))
  r_links <- c("logit", "probit", "cauchit", "cloglog", "identity", "log", "sqrt", "1/mu^2", "inverse")
  stopifnot(all(vapply(r_links, function(link) identical(constructor(link = link)$link, link), logical(1))))
  rejected <- list("", "LOG", "loglog", NA_character_, TRUE, c("log", "logit"))
  stopifnot(all(vapply(rejected, function(link) inherits(tryCatch(constructor(link = link),
                                                                error = identity), "error"), logical(1))))
  fit_model <- function(family) {
    if (preferred) gllvmTMB(form, d, response = "response", unit = "unit", family = family,
                             control = gllvmTMBcontrol(se = FALSE))
    else gllvmTMB(form, d, trait = "trait", unit = "unit", family = family,
                   control = gllvmTMBcontrol(se = FALSE))
  }
  wrong <- constructor(link = if (grouped) "log" else "probit")
  refused <- tryCatch(fit_model(wrong), error = identity)
  stopifnot(inherits(refused, "error"),
            grepl(paste0("only the ", links[[name]], " link"), conditionMessage(refused), fixed = TRUE))
  fit <- fit_model(constructor(link = links[[name]]))
  ll <- as.numeric(logLik(fit))
  stopifnot(fit$opt$convergence == 0L, abs(ll + fit$tmb_obj$fn(fit$opt$par)) < 1e-8)

  # The same measurements through the R wide formula, with no reordering.
  n <- nlevels(d$unit)
  wide <- data.frame(unit = seq_len(n), setNames(as.data.frame(matrix(d$y, nrow = n)), letters[1:3]))
  if (grouped) {
    wide[c("af", "bf", "cf")] <- as.data.frame(matrix(d$failure, nrow = n))
  }
  lhs <- if (grouped) "a = cbind(a, af), b = cbind(b, bf), c = cbind(c, cf)" else "a, b, c"
  lhs_verb <- if (preferred) "responses" else "traits"
  wide_formula <- as.formula(sprintf("%s(%s) ~ 1 + latent(1 | unit, d = 1, unique = FALSE)", lhs_verb, lhs))
  wide_fit <- gllvmTMB(wide_formula, wide, unit = "unit", family = constructor(link = links[[name]]),
                       control = gllvmTMBcontrol(se = FALSE))
  wide_ll <- as.numeric(logLik(wide_fit))
  stopifnot(wide_fit$opt$convergence == 0L, abs(wide_ll - ll) < 1e-6)
  co <- fit$opt$par
  rows <- c(sprintf("[%s]", name),
            sprintf('link = "%s"', family$link),
            sprintf("loglik = %.17g", ll),
            sprintf("wide_loglik = %.17g", wide_ll),
            paste("beta =", toml_vector(co[names(co) == "b_fix"])),
            paste("loadings =", toml_vector(fit$report$Lambda_B)),
            paste("logit_zi =", toml_vector(co[names(co) == "logit_zi"])),
            paste("zi =", toml_vector(fit$report$zi)))
  if (name == "zi_nbinom2") rows <- c(rows, paste("phi =", toml_vector(fit$report$phi_nbinom2)))
  writeLines(c(rows, ""), con)
}
close(con)
