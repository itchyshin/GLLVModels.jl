# Pass output directory, previous Binomial fixtures, Julia project, checkout,
# and Julia bin. Add --pin for the clean R fit and post-fit refusal check.
library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
pin <- "--pin" %in% args
stopifnot(as.character(getRversion()) == "4.5.3")
options(gllvmTMB.julia_project = args[[3L]], gllvmTMB.GLLVModels.jl.path = args[[4L]],
        gllvmTMB.julia_home = args[[5L]])
RNGkind("Mersenne-Twister", "Inversion", "Rejection")
wide <- if (pin) "traits" else "responses"
formula <- as.formula(sprintf(
  "%s(r1=cbind(s1,f1), r2=s2, r3=s3, r4=s4) ~ 1 + latent(1 | unit, d=1, unique=FALSE)", wide
))
input <- read.table(file.path(args[[2L]], "pin", "input.tsv"), sep = "\t",
                    col.names = c("unit", "s1", "f1", "s2", "s3", "s4"))
n <- nrow(input)
count_data <- input
count_data$s1[3L] <- NA_integer_
count_data$s1[57L] <- count_data$f1[57L] <- 0L
count_data[9L, -1L] <- NA_integer_
expected_mask <- matrix(TRUE, 4L, n)
expected_mask[1L, c(3L, 57L)] <- FALSE
expected_mask[, 9L] <- FALSE
encode <- function(x, suffix) {
  write.table(x, file.path(out, paste0(suffix, ".tsv")), sep = "\t", na = "NA",
              row.names = FALSE, col.names = FALSE, quote = FALSE)
}
encode(count_data, "input")
encode(1L * expected_mask, "mask")
set.seed(19L)
for (link in c("logit", "probit", "cloglog")) {
  fit <- gllvmTMB(formula, count_data, unit = "unit", engine = "julia", family = binomial(link),
                  missing = miss_control(response = "include"))
  stopifnot(inherits(fit, "gllvmTMB_julia"), identical(unname(fit$response_mask), expected_mask),
            is.finite(logLik(fit)), nobs(fit) == sum(expected_mask))
  mu <- fitted(fit)
  stopifnot(identical(colnames(mu), count_data$unit))
  encode(mu, paste0(link, "-probabilities"))
  writeLines(sprintf("%.17g", as.numeric(logLik(fit))), file.path(out, paste0(link, "-loglik.txt")))

  if (pin) {
    error <- tryCatch(simulate(fit, nsim = 3L, seed = 104L), error = identity)
    stopifnot(inherits(error, "error"), grepl("trial counts must be positive", conditionMessage(error)))
    cat(link, "clean R pin fits; its post-fit trial validation still refuses masked totals.\n")
    next
  }

  trials <- fit$bridge_input$N
  stopifnot(all(is.na(trials[!expected_mask])))
  trials[!expected_mask & (is.na(trials) | trials == 0)] <- 0
  encode(trials, paste0(link, "-trials"))
  saved <- .Random.seed
  simulations <- simulate(fit, nsim = 3L, seed = 104L)
  stopifnot(identical(.Random.seed, saved), identical(as.vector(is.na(simulations[, 1L])), !as.vector(expected_mask)),
            identical(simulations[, 1L, drop = FALSE], simulate(fit, seed = 104L)))
  set.seed(104L)
  reference <- replicate(3L, {
    cells <- t(vapply(seq_len(4L), function(i) rbinom(n, trials[i, ], mu[i, ]), numeric(n)))
    cells[!expected_mask] <- NA_real_
    as.vector(cells)
  })
  stopifnot(identical(unname(simulations), reference))
  .Random.seed <- saved
  encode(cbind(rownames(simulations), as.data.frame(simulations)), paste0(link, "-draws"))

  for (scale in c("normal", "uniform")) {
    ranks <- residuals(fit, type = "simulation_rank", nsim = 3L, seed = 104L, scale = scale)
    stopifnot(identical(.Random.seed, saved),
              identical(ranks$.row, which(as.vector(expected_mask))))
    selected <- residuals(fit, type = "simulation_rank", nsim = 3L, seed = 104L,
                          scale = scale, trait = "r1")
    stopifnot(identical(selected$u, ranks$u[ranks$trait == "r1"]))
    encode(ranks[, c(".row", "trait", "unit", "observed", "u", "residual")],
           paste0(link, "-ranks-", scale))
  }
  stopifnot(identical(unname(is.na(residuals(fit))), !expected_mask),
            identical(unname(is.na(residuals(fit, type = "pearson"))), !expected_mask))
  if (link == "logit") {
    # The wide rewriter blanks both columns of an unmeasured pair. A
    # direct bridge fit may still carry known trial totals at such cells.
    known <- trials
    known[2:4, 9L] <- 1L
    refit <- gllvm_julia_fit(fit$bridge_input$y, family = "binomial",
                            num.lv = 1L, N = known, mask = expected_mask)
    stopifnot(as.numeric(logLik(refit)) == as.numeric(logLik(fit)))
    known_draw <- simulate(refit, nsim = 3L, seed = 104L)
    stopifnot(identical(as.vector(is.na(known_draw[, 1L])), !as.vector(expected_mask)),
              !identical(unname(known_draw), unname(simulations)))
    set.seed(104L)
    known_reference <- replicate(3L, {
      cells <- t(vapply(seq_len(4L), function(i) rbinom(n, known[i, ], mu[i, ]), numeric(n)))
      cells[!expected_mask] <- NA_real_
      as.vector(cells)
    })
    stopifnot(identical(unname(known_draw), known_reference))
    encode(known_draw, "logit-known-masked-draws")
    encode(known, "logit-known-masked-trials")
  }
  cat(link, "candidate fit, conditional counts and both rank scales passed.\n")
}
