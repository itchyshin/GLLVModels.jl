library(gllvmTMB)

args <- commandArgs(TRUE)
out <- args[[1L]]
oracle_repo <- args[[2L]]
oracle_sha <- "217a2e6b3408e050da44018af4387ef4a8a3dc96"
candidate <- "--candidate-names" %in% args
dir.create(out, recursive = TRUE, showWarnings = FALSE)

poisson_fixture <- function() {
  set.seed(4172)
  labels <- sprintf("u%02d", 1:20)
  group <- rep(seq_along(labels), each = 5L)
  K <- 0.6^abs(outer(seq_along(labels), seq_along(labels), "-"))
  dimnames(K) <- list(labels, labels)
  n <- length(group)
  phy <- t(chol(K)) %*% matrix(rnorm(40L), 20L)
  iid <- matrix(rnorm(40L), 20L)
  eta <- sweep(0.28 * (phy + iid), 2L, c(0.6, 0.9), "+")
  rate <- exp(eta[group, , drop = FALSE])
  present <- matrix(runif(2L * n), n) < rep(c(0.62, 0.73), each = n)
  y <- qpois(exp(-rate) - expm1(-rate) * matrix(runif(2L * n), n), rate) * present
  y[3L, 1L] <- NA
  y[74L, 2L] <- NA
  data <- data.frame(unit = factor(labels[group], levels = labels), a = y[, 1L], b = y[, 2L])
  formula <- traits(a, b) ~ 1 +
    phylo_latent(0 + trait | unit, vcv = K, unique = TRUE) +
    latent(0 + trait | unit, unique = TRUE)
  list(data = data, formula = formula, folds = 1L + (group - 1L) %% 2L)
}

pinned_fixture <- function(name) {
  path <- paste0(oracle_sha, ":tests/testthat/test-select-lv-hurdle-", name, ".R")
  contents <- system2("git", c("-C", shQuote(oracle_repo), "show", shQuote(path)),
                      stdout = TRUE)
  stopifnot(is.null(attr(contents, "status")))
  defs <- new.env()
  # Only instantiate the pinned fixture generator, never run its test file.
  eval(parse(text = contents)[[1L]], defs)
  get(paste0("make_hurdle_", name, "_rank_fixture"), envir = defs)()
}

write_table <- function(x, filename) {
  write.table(x, file.path(out, paste0(filename, ".tsv")), sep = "\t",
              row.names = FALSE, quote = FALSE)
}

run <- function(name, fixture, family, criterion = "bic", case = name) {
  formula <- fixture$formula
  if (candidate) formula[[2L]][[1L]] <- quote(responses)
  unit <- if (name == "poisson") "unit" else "group"
  ranks <- list(phy = 0L, tip = 0L)
  folds <- if (identical(criterion, "blocked_cv")) fixture$folds
  data <- fixture$data
  control <- gllvmTMBcontrol(se = FALSE)
  selected <- select_lv(formula, data, unit = unit, cluster = unit, family = family,
                        ranks = ranks, criterion = criterion, folds = folds, control = control)
  stopifnot(selected$complete, identical(selected$selected_ranks, ranks))
  fit <- selected$selected_fit
  key <- paste(case, criterion, sep = "-")
  spec <- stats::family(fit)
  write_table(data.frame(family = spec$family, link = spec$link), paste0(key, "-family"))
  if (isTRUE(spec$delta)) {
    write_table(data.frame(delta = spec$delta, clean_name = spec$clean_name), paste0(key, "-delta"))
  }
  original_format <- options(digits = 7)
  writeLines(capture.output(print(fit)), file.path(out, paste0(key, "-display.txt")))
  options(original_format)
  write_table(data.frame(loglik = as.numeric(logLik(fit)), df = attr(logLik(fit), "df"),
                         nobs = nobs(fit), aic = AIC(fit), bic = BIC(fit)),
              paste0(key, "-fit"))
  write_table(selected$table, paste0(key, "-attempts"))
  write_table(fit$occurrence, paste0(key, "-occurrence"))
  if (!is.null(folds)) write_table(selected$folds, paste0(key, "-folds"))
  if (criterion == "bic") {
    kernel <- get("K", environment(formula))
    write_table(data, paste0(case, "-data"))
    write_table(data.frame(unit = rownames(kernel), kernel), paste0(case, "-kernel"))
  }
  if (name == "poisson" && criterion == "blocked_cv") {
    shortcut <- gllvmTMB(formula, data, unit = unit, cluster = unit, family = family,
                         rank_candidates = ranks, rank_criterion = criterion,
                         rank_folds = folds, control = control)
    stopifnot(identical(shortcut$select_lv$selected_ranks, ranks),
              isTRUE(all.equal(shortcut$select_lv$folds, selected$folds)),
              isTRUE(all.equal(logLik(shortcut), logLik(fit))))
    write_table(data.frame(fold = folds), "poisson-input-folds")
  }
}

options(digits = 17)
poisson <- poisson_fixture()
run("poisson", poisson, hurdle_poisson())
run("poisson", poisson, hurdle_poisson(), "blocked_cv")
run("nb2", pinned_fixture("nb2"), hurdle_nbinom2())
run("beta", pinned_fixture("beta"), delta_beta())
edge <- poisson
edge$data[edge$data$unit == "u01", c("a", "b")] <- 0
edge$data[edge$data$unit == "u02", c("a", "b")] <- NA
run("poisson", edge, hurdle_poisson(), case = "poisson-coverage")
cat("Pinned hurdle Poisson, NB2 and Beta formula references completed.\n")
