library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
out <- commandArgs(TRUE)[[1]]
n <- 22L
group <- sprintf("s%02d", seq_len(n))
K <- 0.56 ^ abs(outer(seq_len(n), seq_len(n), "-"))
dimnames(K) <- list(group, group)
response <- c("a", "b", "c")
set.seed(924)
scores <- matrix(rnorm(n * 4), n, 4)
U <- t(chol(K)) %*% scores
Y <- matrix(c(0.3, -0.5, 0.8), n, 3, byrow = TRUE) +
     outer(U[, 1], c(0.6, -0.5, 0.3)) +
     sweep(U[, -1], 2, c(0.33, 0.37, 0.6), '*') +
     matrix(rnorm(n * 3, sd = 0.18), n, 3)
wide <- data.frame(unit = group, group = group, a = Y[, 1], b = Y[, 2], c = Y[, 3])
long <- data.frame(unit = rep(group, 3), group = rep(group, 3),
                   trait = rep(response, each = n), value = c(Y))
prior <- data.frame(prior = c("gamma(0.2,2.6)", "gamma(0.32,3.8)"),
                    class = "unique_variance", kernel = "oak",
                    trait = c("a", "c"), scale = "natural_sd")
write.csv(wide, file.path(out, "wide.csv"), row.names = FALSE)
write.csv(K, file.path(out, "kernel.csv"), row.names = FALSE)
table <- list(
  wide = list(traits(a, b, c) ~ 1 + kernel_latent(group, K = K, name = "oak", d = 1, unique = TRUE), wide),
  long = list(value ~ 0 + trait + kernel_latent(group, K = K, name = "oak", d = 1, unique = TRUE), long)
)
for (key in names(table)) {
  args <- table[[key]]
  fit <- suppressWarnings(gllvmTMB(args[[1]], args[[2]], unit = "unit",
    cluster = "group", known_sigma_eps = 0.18,
    control = gllvmTMBcontrol(priors = prior, se = FALSE, n_init = 1L), silent = TRUE))
  cov <- suppressMessages(extract_Sigma(fit, level = "oak", part = "total"))
  psi <- suppressMessages(extract_Sigma(fit, level = "oak", part = "psi"))
  manual <- sum(dgamma(sqrt(psi$s[c("a", "c")]), shape = c(2.6, 3.8),
                       rate = c(2.6 / 0.2, 3.8 / 0.32), log = TRUE))
  stopifnot(fit$opt$convergence == 0L, fit$estimator == "MAP", fit$penalised,
            abs(fit$objective - fit$logLik - fit$log_prior) < 1e-9,
            abs(manual - fit$log_prior) < 1e-9)
  cat(key, "logLik", fit$logLik, "log_prior", fit$log_prior, "objective", fit$objective, "\n")
  write.csv(data.frame(logLik = fit$logLik, log_prior = fit$log_prior, objective = fit$objective),
            file.path(out, paste0(key, "-objective.csv")), row.names = FALSE)
  write.csv(data.frame(response = names(psi$s), psi = unname(psi$s)),
            file.path(out, paste0(key, "-psi.csv")), row.names = FALSE)
  write.csv(cov$Sigma, file.path(out, paste0(key, "-cov.csv")), row.names = FALSE)
  write.csv(predict(fit), file.path(out, paste0(key, "-pred.csv")), row.names = FALSE)
}
wrong <- transform(prior, trait = c("unknown", "c"))
refused <- tryCatch(suppressWarnings(gllvmTMB(
  traits(a, b, c) ~ 1 + kernel_latent(group, K = K, name = "oak", d = 1, unique = TRUE),
  wide, unit = "unit", cluster = "group", known_sigma_eps = 0.18,
  control = gllvmTMBcontrol(priors = wrong, se = FALSE), silent = TRUE
)), error = identity)
stopifnot(inherits(refused, "gllvmTMB_kernel_psi_prior_target_unknown"))

wide$x <- cos(seq_len(nrow(wide)) / 4)
responses <- c("a", "b", "c")
long <- data.frame(unit = rep(wide$unit, 3), group = rep(wide$group, 3),
                   trait = rep(responses, each = nrow(wide)),
                   x = rep(wide$x, 3), value = c(wide$a, wide$b, wide$c))
prior <- data.frame(
  prior = c("gamma(0.2,2.6)", "normal(-0.25,0.3)", "gamma(0.32,3.8)", "student_t(0.1,0.5,5)"),
  class = c("unique_variance", "fixef", "unique_variance", "fixef"),
  coef = c("", "traita", "", "x"), dpar = c("", "mu", "", "mu"),
  trait = c("a", "", "c", ""), kernel = c("oak", "", "oak", ""),
  scale = c("natural_sd", "link", "natural_sd", "link")
)
forms <- list(
  wide = list(traits(c, a, b) ~ 1 + shared(x) + kernel_latent(group, K = K, name = "oak", d = 1, unique = TRUE), wide),
  long = list(value ~ 0 + trait + x + kernel_latent(group, K = K, name = "oak", d = 1, unique = TRUE), long)
)
for (key in names(forms)) {
  model <- forms[[key]]
  fit <- suppressWarnings(gllvmTMB(model[[1L]], model[[2L]], unit = "unit",
    cluster = "group", known_sigma_eps = 0.18,
    control = gllvmTMBcontrol(priors = prior, se = FALSE, n_init = 1L), silent = TRUE))
  coef <- stats::coef(fit)
  psi <- suppressMessages(extract_Sigma(fit, level = "oak", part = "psi"))$s
  fixed_prior <- dnorm(coef[["traita"]], -0.25, 0.3, log = TRUE) +
    dt((coef[["x"]] - 0.1) / 0.5, df = 5, log = TRUE) - log(0.5)
  psi_prior <- sum(dgamma(sqrt(psi[c("a", "c")]), shape = c(2.6, 3.8),
                          rate = c(2.6 / 0.2, 3.8 / 0.32), log = TRUE))
  stopifnot(fit$opt$convergence == 0L, fit$estimator == "MAP",
            abs(fixed_prior + psi_prior - fit$log_prior) < 1e-9,
            abs(fit$objective - fit$logLik - fit$log_prior) < 1e-9)
  cat(key, "mixed objective", fit$objective, "\n")
  write.csv(data.frame(logLik = fit$logLik, fixed_prior, psi_prior, objective = fit$objective),
            file.path(out, paste0(key, "-mixed-objective.csv")), row.names = FALSE)
  write.csv(data.frame(term = names(coef), estimate = unname(coef)),
            file.path(out, paste0(key, "-mixed-coef.csv")), row.names = FALSE)
  write.csv(predict(fit), file.path(out, paste0(key, "-mixed-pred.csv")), row.names = FALSE)
}

wide$a[c(2, 19)] <- NA
wide$b[c(7, 19)] <- NA
wide$c[c(15, 19)] <- NA
long <- data.frame(unit = rep(wide$unit, 3), group = rep(wide$group, 3),
                   trait = rep(c("a","b","c"), each=nrow(wide)), value=c(wide$a,wide$b,wide$c))
prior <- data.frame(prior = c("gamma(0.2,2.6)", "gamma(0.32,3.8)"),
                    class = "unique_variance", kernel = "oak",
                    trait = c("a", "c"), scale = "natural_sd")
write.csv(wide, file.path(out,"masked-wide.csv"), row.names=FALSE)
cases <- list(
  wide = list(traits(a,b,c) ~ 1 + kernel_latent(group, K=K, name="oak",d=1,unique=TRUE),wide),
  long = list(value ~ 0 + trait + kernel_latent(group, K=K, name="oak",d=1,unique=TRUE),long)
)
for (shape in names(cases)) for (policy in c("include","drop")) {
  model <- cases[[shape]]
  fit <- tryCatch(suppressWarnings(gllvmTMB(model[[1]], model[[2]], unit="unit",
           cluster="group", known_sigma_eps=0.18, missing=miss_control(response=policy),
           control=gllvmTMBcontrol(priors=prior,se=FALSE,n_init=1L),silent=TRUE)), error=identity)
  key <- paste("masked", shape, policy, sep = "-")
  if (inherits(fit, "error")) stop(fit)
  pred <- predict(fit)
  cov <- suppressMessages(extract_Sigma(fit, level="oak", part="total"))$Sigma
  stopifnot(fit$opt$convergence == 0L, nobs(fit) == 60L,
            nrow(pred) == if (policy == "include") 66L else 60L)
  cat(key, "optimizer",fit$opt$convergence,"nobs",nobs(fit),"predictions",nrow(pred),
      "logLik",fit$logLik,"log_prior",fit$log_prior,"objective",fit$objective,"\n")
  write.csv(pred,file.path(out,paste0(key,"-pred.csv")),row.names=FALSE)
  write.csv(cov,file.path(out,paste0(key,"-cov.csv")),row.names=FALSE)
  write.csv(data.frame(logLik=fit$logLik, log_prior=fit$log_prior,objective=fit$objective,nobs=nobs(fit)),
            file.path(out,paste0(key,"-objective.csv")),row.names=FALSE)
}
