library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
out <- commandArgs(TRUE)[[1L]]
set.seed(7861L)
n <- 120L
p <- 4L
eta <- outer(c(1.1, 0.9, -0.85, 0.7), rnorm(n)) + c(-0.2, 0.4, 0.2, -0.55)
N <- matrix(rep(4:7, length.out = n * p), nrow = p)
Y <- matrix(rbinom(n * p, as.vector(N), plogis(eta)), nrow = p)
wide <- data.frame(unit = sprintf("u%03d", seq_len(n)))
for (i in seq_len(p)) {
  wide[[paste0("s", i)]] <- Y[i, ]
  wide[[paste0("f", i)]] <- N[i, ] - Y[i, ]
}
wide$t4 <- N[4L, ]
control <- gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE)
formula <- traits(r1 = cbind(s1, f1), r2 = cbind(s2, f2),
                  r3 = cbind(s3, f3), r4 = cbind(s4, t4 - s4)) ~
  1 + latent(1 | unit, d = 1, unique = FALSE)
mixed <- traits(r1 = cbind(s1, f1), r2 = cbind(s2, f2),
                 r3 = cbind(s3, f3), binary) ~ 1 + latent(1 | unit, d = 1, unique = FALSE)
binary <- traits(b1, b2, b3, b4) ~ 1 + latent(1 | unit, d = 1, unique = FALSE)
fit <- function(data, specification = formula, ...) {
  gllvmTMB(specification, data, unit = "unit", family = binomial(),
           control = control, silent = TRUE, ...)
}
write_fixture <- function(value, name) {
  write.csv(value, file.path(out, paste0("va-grouped-", name, ".csv")),
            row.names = FALSE, na = "missing")
}
masked <- wide
masked$s1[8] <- masked$f1[8] <- masked$f2[11] <- NA_integer_
zero <- wide
zero$s1[8] <- zero$f1[8] <- 0L
all_missing <- wide
all_missing[8, -1] <- NA_integer_
mix <- wide
mix$binary <- as.integer(mix$s4 > 3L)
single <- data.frame(unit = wide$unit, setNames(as.data.frame(t((Y > 2L) * 1L)), paste0("b", 1:4)))
single$b1[8] <- NA_integer_
include <- miss_control(response = "include")

fixtures <- list(wide = wide, masked = masked, zero = zero, all_missing = all_missing,
                 mix = mix, single = single, all_missing_drop = all_missing)
fits <- list(wide = fit(wide), masked = fit(masked, missing = include),
             zero = fit(zero, missing = include), all_missing = fit(all_missing, missing = include),
             mix = fit(mix, mixed), single = fit(single, binary, missing = include),
             all_missing_drop = fit(all_missing))
for (name in names(fits)) {
  model <- fits[[name]]
  stopifnot(inherits(model, "gllvmTMB_va"), model$status == "healthy",
            model$engine_result$quadrature$order == 7L,
            nobs(model) == if (name == "all_missing_drop") 476L else 480L)
  ord <- extract_ordination(model)
  se <- getLV(model, se = TRUE)$se
  write_fixture(fixtures[[name]], paste0(name, "-data"))
  write_fixture(data.frame(positions = nobs(model), elbo = summary(model)$header$elbo),
                paste0(name, "-objective"))
  write_fixture(data.frame(unit = ord$row_id, score = ord$scores[, 1L], sd = se[, 1L]),
                paste0(name, "-scores"))
  write_fixture(data.frame(response = rownames(ord$loadings), loading = ord$loadings[, 1L]),
                paste0(name, "-loadings"))
}
stopifnot(abs(getLV(fits$all_missing)[8L, 1L]) < 2e-6,
          abs(getLV(fits$all_missing, se = TRUE)$se[8L, 1L] - 1) < 2e-6)
for (name in c("masked", "zero", "single")) {
  spec <- if (name == "single") binary else formula
  err <- tryCatch(fit(fixtures[[name]], spec), error = identity)
  stopifnot(inherits(err, "error"), grepl("design is not complete", conditionMessage(err), fixed = TRUE))
}
invalid <- wide
invalid$s4 <- invalid$t4 + 1000L
stopifnot(inherits(tryCatch(fit(invalid), error = identity), "error"))
cat("Seven pinned R fits, three ragged-grid refusals and one invalid trial refusal passed.\n")
