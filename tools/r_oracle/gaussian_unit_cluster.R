# Fit a unit latent axis and a response-specific cluster intercept on the same data.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
args <- commandArgs(TRUE)
out <- args[[1L]]
use_cluster2 <- "--cluster2" %in% args[-1L]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
set.seed(122612, kind = "Mersenne-Twister", normal.kind = "Inversion")
p <- 3L
groups <- 16L
units <- 4L * groups
labels <- c("a", "b", "c")
cluster <- rep(c(2L, 1L, seq.int(3L, groups)), each = 4L)
cl <- c(0.65, 0.5, 0.8) * matrix(rnorm(p * groups), p, groups)
Y <- c(1.0, 2.0, -0.5) + outer(c(0.8, -0.55, 0.9), rnorm(units)) +
  cl[, cluster] + 0.5 * matrix(rnorm(p * units), p, units)
data <- data.frame(unit = rep(seq_len(units), each = p), trait = rep(labels, units),
                   cluster = rep(cluster, each = p), value = as.vector(Y))
if (use_cluster2) {
  cluster2 <- rep(c(4L, 1:3, 5:8), length.out = units)
  effects2 <- c(0.8, 0.95, 0.7) * matrix(rnorm(p * 8L), p, 8L)
  data$value <- data$value + as.vector(effects2[, cluster2])
  data$cluster2 <- rep(cluster2, each = p)
}
fixture <- data
names(fixture)[2L] <- "response"
write.csv(fixture,
          file.path(out, "measurements.csv"), row.names = FALSE)
formula <- value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE) +
  indep(0 + trait | cluster)
terms <- c("unit", "cluster")
second <- NULL
if (use_cluster2) {
  formula <- update(formula, . ~ . + indep(0 + trait | cluster2))
  terms <- c(terms, "cluster2")
  second <- "cluster2"
}
fit <- gllvmTMB(formula, data, trait = "trait", unit = "unit", cluster = "cluster", cluster2 = second)
stopifnot(identical(fit$fit_health$convergence_status, "converged"),
          isTRUE(fit$use$rr_B), !isTRUE(fit$use$diag_B),
          length(unique(fit$data$cluster[fit$data$unit == 1])) == 1L,
          as.integer(as.character(unique(fit$data$cluster[fit$data$unit == 1]))) == 2L)
if (use_cluster2) {
  stopifnot(as.integer(as.character(unique(fit$data$cluster2[fit$data$unit == 1]))) == 4L)
}
fixed <- predict(fit, type = "response", re_form = ~0)
conditional <- predict(fit, type = "response")
keys <- function(x) paste(x$unit, x$trait, sep = "/")
stopifnot(identical(keys(fixed), keys(conditional)),
          any(abs(fixed$est - conditional$est) > 1e-3))
write.csv(data.frame(unit = fixed$unit, response = fixed$trait, fixed = fixed$est,
                     conditional = conditional$est),
          file.path(out, "r-prediction.csv"), row.names = FALSE)
for (level in terms) {
  covariance <- suppressMessages(extract_Sigma(fit, level = level, part = "total"))$Sigma
  write.table(covariance[labels, labels], file.path(out, paste0("r-", level, ".csv")),
              sep = ",", row.names = FALSE, col.names = FALSE)
}
ll <- logLik(fit)
write.csv(data.frame(loglik = as.numeric(ll), nobs = nobs(fit), dof = attr(ll, "df"),
                     sigma_eps = fit$report$sigma_eps),
          file.path(out, "r-fit.csv"), row.names = FALSE)
if ("--candidate-names" %in% args[-1L]) {
  data$response <- data$trait
  preferred <- value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE) +
    indep(0 + response | cluster)
  if (use_cluster2) {
    preferred <- update(preferred, . ~ . + indep(0 + response | cluster2))
  }
  candidate <- gllvmTMB(preferred, data, response = "response", unit = "unit",
                        cluster = "cluster", cluster2 = second)
  named <- predict(candidate, type = "response", re_form = ~0)
  index <- match(keys(fixed), paste(named$unit, named$response, sep = "/"))
  stopifnot(identical(candidate$fit_health$convergence_status, "converged"),
            !anyNA(index), isTRUE(all.equal(as.numeric(logLik(candidate)), as.numeric(ll), tolerance = 1e-6)),
            max(abs(named$est[index] - fixed$est)) < 1e-4)
}

# Both R spellings use the same grouping design when the responses are columns.
wide_data <- reshape(data[c("unit", "trait", "cluster", "value", second)],
                     idvar = c("unit", "cluster", second), timevar = "trait",
                     direction = "wide")
names(wide_data) <- sub("^value\\.", "", names(wide_data))
wide_formula <- traits(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = FALSE) +
  indep(1 | cluster)
if ("--candidate-names" %in% args[-1L]) wide_formula[[2L]] <- quote(responses(a, b, c))
if (use_cluster2) {
  # Append the term without dropping the explicit wide intercept.
  wide_formula[[3L]] <- call("+", wide_formula[[3L]], quote(indep(1 | cluster2)))
}
wide_fit <- gllvmTMB(wide_formula, wide_data, unit = "unit", cluster = "cluster",
                      cluster2 = second)
wide_conditional <- predict(wide_fit, type = "response")
wide_fixed <- predict(wide_fit, type = "response", re_form = ~0)
wide_keys <- function(x) paste(x[[wide_fit$unit_col]], x[[wide_fit$trait_col]], sep = "/")
index <- match(keys(fixed), wide_keys(wide_fixed))
stopifnot(identical(wide_fit$fit_health$convergence_status, "converged"),
          nobs(wide_fit) == nobs(fit), attr(logLik(wide_fit), "df") == attr(ll, "df"),
          abs(as.numeric(logLik(wide_fit)) - as.numeric(ll)) < 1e-6,
          identical(wide_keys(wide_fixed), wide_keys(wide_conditional)),
          !anyNA(index), !anyDuplicated(index),
          max(abs(wide_fixed$est[index] - fixed$est)) < 1e-4,
          max(abs(wide_conditional$est[index] - conditional$est)) < 1e-4)
for (level in terms) {
  wide_covariance <- suppressMessages(extract_Sigma(wide_fit, level = level, part = "total"))$Sigma
  pinned <- as.matrix(read.csv(file.path(out, paste0("r-", level, ".csv")), header = FALSE))
  stopifnot(max(abs(wide_covariance[labels, labels] - pinned)) < 1e-4)
}
cat("Matched wide and long R grouping fits with", nobs(wide_fit), "measurements.\n")
