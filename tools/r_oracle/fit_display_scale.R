library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
args <- commandArgs(TRUE)
out <- args[[1L]]
write_value <- function(value, key) {
  write.csv(value, file.path(out, paste0("fit-display-", key, "-reference.csv")), row.names = FALSE)
}
write_display <- function(value, key) {
  stopifnot(!any(grepl("\\bNULL\\b", value)))
  writeLines(value, file.path(out, paste0("fit-display-", key, "-reference.txt")))
}
check_sigma <- function(fit, cls) {
  stopifnot(inherits(fit, cls))
  error <- tryCatch(stats::sigma(fit), error = identity)
  text <- gsub("[[:space:]]+", " ", conditionMessage(error))
  stopifnot(inherits(error, "error"), grepl("not defined", text, fixed = TRUE),
            grepl("single residual standard deviation", text, fixed = TRUE))
}
if (length(args) > 1L && args[[2L]] == "bridge") {
  bridge <- structure(as.list(read.csv(file.path(out, "fit-display-bridge-payload.csv"))),
                      class = c("gllvmTMB_julia", "list"))
  bridge$converged <- tolower(bridge$converged) == "true"
  output <- capture.output(result <- withVisible(print(bridge)))
  stopifnot(!result$visible, identical(result$value, bridge))
  write_display(output, "bridge")
  check_sigma(bridge, "gllvmTMB_julia")
  quit(save = "no")
}

long <- read.csv(file.path(out, "training.csv"))
fit <- gllvmTMB(y_slope ~ 0 + trait + slope(x + z | trait), long,
                trait = "trait", unit = "unit", control = gllvmTMBcontrol(se = FALSE), silent = TRUE)
output <- capture.output(result <- withVisible(print(fit)))
stopifnot(!result$visible, identical(result$value, fit))
write_display(output, "native")
write_value(data.frame(responses = fit$n_traits, units = fit$n_sites,
                        fixed = length(fit$X_fix_names), loglik = as.numeric(logLik(fit)),
                        code = fit$opt$convergence), "native")
check_sigma(fit, "gllvmTMB_multi")

set.seed(3761L)
n <- 100L
labels <- paste0("r", 1:4)
z <- rnorm(n)
eta <- outer(c(1.4, 1.1, -1.2, 0.9), z) + c(-0.3, 0.4, 0.2, -0.6)
Y <- matrix(rbinom(length(eta), 1L, plogis(eta)), nrow = length(labels))
dat <- data.frame(unit = factor(rep(sprintf("u%03d", seq_len(n)), each = length(labels))),
                  trait = factor(rep(labels, n), levels = labels), y = as.vector(Y))
fit_va <- function(data) gllvmTMB(
  y ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE),
  data, unit = "unit", trait = "trait", family = binomial(),
  control = gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE), silent = TRUE
)
small <- tryCatch(fit_va(droplevels(dat[seq_len(60L * length(labels)), ])), error = identity)
stopifnot(inherits(small, "error"), grepl("below the evidenced minimum of 100", conditionMessage(small)))
va <- fit_va(dat)
output <- capture.output(result <- withVisible(print(va)))
stopifnot(!result$visible, identical(result$value, va),
          any(grepl("NOT a log-likelihood", output, fixed = TRUE)))
write_display(output, "va")
write_value(data.frame(responses = va$p, units = va$n, rank = va$q, gh_nodes = va$engine_result$quadrature$order,
                       elbo = gllvmTMB:::.va_elbo(va), status = va$status), "va")
write_value(t(Y), "va-response")
check_sigma(va, "gllvmTMB_va")
for (method in list(logLik, AIC, BIC)) {
  stopifnot(inherits(tryCatch(method(va), error = identity), "error"))
}
