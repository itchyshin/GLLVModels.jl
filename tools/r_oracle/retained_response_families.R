library(gllvmTMB)

output <- commandArgs(TRUE)[[1L]]
preferred <- "responses" %in% getNamespaceExports("gllvmTMB")
wide_marker <- if (preferred) "responses" else "traits"
response_selector <- if (preferred) "response" else "trait"

check_family <- function(tag, family, generate, to_mean, paired = FALSE, asymmetric = FALSE) {
  directory <- file.path(output, tag)
  dir.create(directory, showWarnings = FALSE, recursive = TRUE)
  set.seed(1938L)
  n <- 120L
  means <- exp(outer(rnorm(n), c(.64, -.61, .55)) + rep(c(-.15, .6, 1.15), each = n))
  trials <- matrix(3L + seq_along(means) %% 7L, n, 3L)
  y <- matrix(generate(means, trials), n, 3L)
  y[2, 1] <- y[3, 2] <- NA
  y[23, ] <- NA
  y[22, 1] <- if (tag == "gamma") 1 else 0L
  wide <- data.frame(unit = seq_len(n), a = y[, 1], b = y[, 2], c = y[, 3])
  if (paired) {
    wide$af <- trials[, 1] - y[, 1]
    wide$bf <- trials[, 2] - y[, 2]
    wide$cf <- trials[, 3] - y[, 3]
    if (asymmetric) {
      wide$a[1] <- NA_integer_
      wide$bf[8] <- NA_integer_
    }
    wide_lhs <- "a=cbind(a,af),b=cbind(b,bf),c=cbind(c,cf)"
    long_lhs <- "cbind(value,failure)"
  } else {
    wide_lhs <- "a,b,c"
    long_lhs <- "value"
  }
  long <- do.call(rbind, lapply(c("a", "b", "c"), function(label) {
    out <- data.frame(unit = wide$unit, response = label, value = wide[[label]])
    if (paired) out$failure <- wide[[paste0(label, "f")]]
    out
  }))
  long <- long[c(seq(3*n, 2, -2), seq(1, 3*n, 2)), ]
  write.csv(wide, file.path(directory, "wide.csv"), row.names = FALSE)
  write.csv(long, file.path(directory, "long.csv"), row.names = FALSE)
  for (rank in 0:1) for (layout in c("wide", "long")) for (policy in c("include", "drop")) {
    include <- policy == "include"
    control <- gllvmTMBcontrol(
      n_init = 1L, laplace_auto_refit = FALSE, optimizer = "optim",
      optArgs = list(method = "BFGS", control = list(reltol = 1e-13, maxit = 1000))
    )
    options <- list(unit = "unit", family = family,
                    missing = miss_control(response = policy), control = control)
    if (layout == "wide") {
      rhs <- if (rank == 0L) "1" else "1 + latent(1|unit,d=1,unique=FALSE)"
      formula <- as.formula(paste0(wide_marker, "(", wide_lhs, ") ~ ", rhs))
      data <- wide
    } else {
      rhs <- if (rank == 0L) "0+response" else "0+response+latent(0+response|unit,d=1,unique=FALSE)"
      formula <- as.formula(paste(long_lhs, "~", rhs))
      data <- long
      options[[response_selector]] <- "response"
    }
    fit <- do.call(gllvmTMB, c(list(formula = formula, data = data), options))
    eta <- predict_missing(fit)
    mu <- predict_missing(fit, type = "response")
    stopifnot(fit$convergence_status == "converged",
              nobs(fit) == if (asymmetric) 353L else 355L,
              nrow(eta) == if (include) (if (asymmetric) 7L else 5L) else 0L,
              isTRUE(all.equal(to_mean(eta$est), mu$est, tolerance = 1e-12)),
              !22L %in% eta$unit)
    for (route in c("quad", "boot")) {
      uncertainty <- tryCatch(predict_missing(fit, se = TRUE, se_route = route), error = identity)
      stopifnot(inherits(uncertainty, "gllvmTMB_predict_missing_se_family_unsupported"))
    }
    eta$mu <- mu$est
    key <- paste(layout, rank, policy, sep = "-")
    write.csv(eta, file.path(directory, paste0(key, ".csv")), row.names = FALSE)
    ll <- logLik(fit)
    write.csv(data.frame(loglik = as.numeric(ll), nobs = nobs(fit), df = attr(ll, "df")),
              file.path(directory, paste0(key, "-fit.csv")), row.names = FALSE)
    dispersion <- if (tag == "nb1") fit$report$phi_nbinom1 else if (tag == "gamma") fit$report$phi_gamma
    if (!is.null(dispersion)) {
      stopifnot(length(dispersion) == 3L, all(is.finite(dispersion)), all(dispersion > 0))
      write.csv(data.frame(response = c("a", "b", "c"), dispersion = dispersion),
                file.path(directory, paste0(key, "-dispersion.csv")), row.names = FALSE)
    }
    cat(tag, key, nobs(fit), nrow(eta), "\n")
  }
  if (paired) {
    wide$a[16] <- wide$af[16] <- 0L
    formula <- as.formula(paste0(wide_marker, "(", wide_lhs, ") ~ 1"))
    retained <- gllvmTMB(formula, wide, unit = "unit", family = family,
                         missing = miss_control(response = "include"))
    report <- predict_missing(retained)
    stopifnot(nobs(retained) == 352L, nrow(report) == 8L, 16L %in% report$unit)
    index <- long$unit == 16L & long$response == "a"
    long$value[index] <- long$failure[index] <- 0L
    opts <- list(formula = cbind(value, failure) ~ 0 + response, data = long,
                 unit = "unit", family = family, missing = miss_control(response = "include"))
    opts[[response_selector]] <- "response"
    refused <- tryCatch(do.call(gllvmTMB, opts), error = identity)
    stopifnot(inherits(refused, "error"), grepl("zero trials", conditionMessage(refused)))
  }
}

check_family("nb1", nbinom1(), function(mu, trials) {
  rnbinom(length(mu), size = as.vector(mu)/rep(c(.7, 1.3, 2.2), each = nrow(mu)), mu = as.vector(mu))
}, exp)
check_family("bernoulli", binomial(), function(mu, trials) {
  rbinom(length(mu), 1L, as.vector(mu/(1+mu)))
}, plogis)
check_family("grouped-binomial", binomial(), function(mu, trials) {
  rbinom(length(mu), as.vector(trials), as.vector(mu/(1+mu)))
}, plogis, paired = TRUE, asymmetric = TRUE)
check_family("gamma", Gamma(link = "log"), function(mu, trials) {
  shape <- rep(c(2, 4, 6), each = nrow(mu))
  rgamma(length(mu), shape = shape, scale = as.vector(mu)/shape)
}, exp)
