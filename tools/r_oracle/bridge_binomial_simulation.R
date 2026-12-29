# Pass output, Julia project, checkout, and Julia bin. Add --responses for the naming candidate.
# Pass --kernel and an output directory to write the standalone sampler fixtures.
args <- commandArgs(TRUE)
if (identical(args[[1L]], "--kernel")) {
  out <- args[[2L]]
  stopifnot(as.character(getRversion()) == "4.5.3")
  RNGkind("Mersenne-Twister", "Inversion", "Rejection")
  sizes <- as.integer(c(0, 1, 4, 18, 60, 61, 62, 80, 159, 160, 161, 240, 1000, 10000, 1000000, 2^31-2, 2^31-1))
  probs <- c(0, 1e-8, .002, .025, .15, .1875, .2, .375, .45, .5, .55, .625, .8, .8125, .85, .975, .998, 1)
  params <- expand.grid(size = sizes, probability = probs)
  order <- rep(c(seq_len(nrow(params)), rev(seq_len(nrow(params)))), 15)
  size <- params$size[order]
  probability <- params$probability[order]
  for (seed in c(-7L, 0L, 1L, 13L, 104L, 119L, 1226L, 30001L)) {
    set.seed(seed)
    draws <- rbinom(length(size), size, probability)
    writeLines(sprintf("%d\t%.17g\t%.17g", size, probability, draws),
        file.path(out, paste0("kernel-", seed, ".tsv")))
    writeLines(sprintf("%.17g", runif(32)), file.path(out, paste0("uniform-", seed, ".txt")))
  }
  cat(length(size) * 8L, "draws\n")
  quit(save = "no")
}

library(gllvmTMB)
out <- args[[1L]]
if ("--native-mask" %in% args) {
  # The complete-cell bridge run writes the common wide training fixture.
  input <- read.table(file.path(out, "pin", "input.tsv"), sep = "\t",
                      col.names = c("unit", "s1", "f1", "s2", "s3", "s4"))
  model <- traits(r1 = cbind(s1,f1), r2 = s2, r3 = s3, r4 = s4) ~
    1 + latent(1 | unit, d = 1, unique = FALSE)
  for (case in c("missing_success", "zero_trials")) {
    data <- input
    if (case == "missing_success") data$s1[3L] <- NA_integer_
    if (case == "zero_trials") data$s1[3L] <- data$f1[3L] <- 0L
    fit <- gllvmTMB(model, data, unit = "unit", family = binomial(), engine = "tmb",
                    missing = miss_control(response = "include"))
    likelihood <- as.numeric(logLik(fit))
    sims <- as.matrix(simulate(fit, nsim = 3L, seed = 104L, condition_on_RE = TRUE))
    stopifnot(inherits(fit, "gllvmTMB_multi"), is.finite(likelihood), nobs(fit) == 399L,
              identical(dim(sims), c(400L, 3L)),
              all(colSums(is.na(sims)) == 1L), all(is.na(sims[9L, ])))
    writeLines(c(sprintf("%.17g", likelihood), as.character(nobs(fit))),
               file.path(out, paste0(case, "-tmb-fit.txt")))
    cat(case, "TMB retained 400 simulation positions and measured 399.\n")
  }
  quit(save = "no")
}
stopifnot(as.character(getRversion()) == "4.5.3",
          as.character(packageVersion("gllvmTMB")) == "0.9.3")
options(gllvmTMB.julia_project = args[[2L]], gllvmTMB.GLLVModels.jl.path = args[[3L]],
        gllvmTMB.julia_home = args[[4L]])
RNGkind("Mersenne-Twister", "Inversion", "Rejection")
wide <- if ("--responses" %in% args) "responses" else "traits"
formula <- as.formula(sprintf(
  "%s(r1=cbind(s1,f1), r2=s2, r3=s3, r4=s4) ~ 1 + latent(1 | unit, d=1, unique=FALSE)", wide
))
set.seed(1204L)
n <- 100L
score <- rnorm(n)
trials <- sample(c(1L, 4L, 50L, 100L, 160L), n, replace = TRUE)
success <- rbinom(n, trials, plogis(.2 + .8 * score))
data <- data.frame(unit = sprintf("u%03d", seq_len(n)), s1 = success, f1 = trials - success,
                   s2 = rbinom(n, 1L, plogis(-.2 - .7 * score)),
                   s3 = rbinom(n, 1L, plogis(.3 + .6 * score)),
                   s4 = rbinom(n, 1L, plogis(.5 - .7 * score)))
write_fixture <- function(data, name) {
  write.table(data, file.path(out, paste0(name, ".tsv")), sep = "\t",
              row.names = FALSE, col.names = FALSE, quote = FALSE)
}
write_fixture(data, "input")
fit_model <- function(data, link) {
  gllvmTMB(formula, data, unit = "unit", engine = "julia", family = binomial(link),
           missing = miss_control(response = "include"))
}
for (link in c("logit", "probit", "cloglog")) {
  fit <- fit_model(data, link)
  prob <- fitted(fit)
  effective_mean <- trials * pmin(prob[1, ], 1 - prob[1, ])
  stopifnot(inherits(fit, "gllvmTMB_julia"), identical(colnames(prob), data$unit),
            identical(rownames(prob), paste0("r", 1:4)),
            any(effective_mean < 30), any(effective_mean >= 30))
  set.seed(19L)
  saved <- .Random.seed
  simulations <- simulate(fit, nsim = 3L, seed = 104L)
  stopifnot(identical(.Random.seed, saved),
            identical(simulations[, 1L, drop = FALSE], simulate(fit, seed = 104L)))
  write_fixture(prob, paste0(link, "-prob"))
  write_fixture(cbind(rownames(simulations), as.data.frame(simulations)), paste0(link, "-sim"))
  for (scale in c("normal", "uniform")) {
    report <- residuals(fit, type = "simulation_rank", nsim = 3L, seed = 104L, scale = scale)
    stopifnot(identical(.Random.seed, saved), identical(report$.row, seq_len(n * 4L)),
              any(report$observed > 1))
    write_fixture(report[, c(".row", "trait", "unit", "family", "observed", "status", "u", "residual")],
                  paste0(link, "-rank-", scale))
  }
  cat(link, "passed; range of conditional rates", range(prob), "\n")
}
