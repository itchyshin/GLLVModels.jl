library(gllvmTMB)

args <- commandArgs(TRUE)
out <- args[[1L]]
candidate <- "--candidate-names" %in% args[-1L]
set.seed(17920)
n <- 160L
z <- rnorm(n)
means <- c(-0.25, 0.15, 0.30)
loading <- c(0.92, 0.78, -0.62)
cuts <- list(c(0, 0.8, 1.5), c(0, 1.1), c(0, 0.9, 1.9))
y <- sapply(seq_len(3L), function(r) {
  x <- means[r] + loading[r] * z + rnorm(n)
  as.integer(findInterval(x, cuts[[r]]) + 1L)
})
colnames(y) <- c("a", "b", "c")
panel <- data.frame(unit = rep(seq_len(n), each = 3L),
                    trait = factor(rep(colnames(y), times = n)),
                    value = c(t(y)))
masked <- panel
masked$value[masked$unit %% 13L == 0L & masked$trait == "b"] <- NA
for (case in c("complete", "masked")) {
  data <- if (case == "complete") panel else masked
  if (candidate) {
    names(data)[names(data) == "trait"] <- "response"
    terms <- value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE)
    label <- list(response = "response")
  } else {
    terms <- value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE)
    label <- list(trait = "trait")
  }
  f <- do.call(gllvmTMB, c(list(formula = terms, data = data, unit = "unit",
    family = ordinal_probit(), missing = miss_control(response = "include"),
    control = gllvmTMBcontrol(se = TRUE, n_init = 1L)), label))
  stopifnot(f$opt$convergence == 0L, identical(f$sd_report$pdHess, TRUE))
  ll <- logLik(f)
  result <- extract_cutpoints(f)
  stopifnot(nrow(result) == 5L, all(is.finite(result$tau_se)))
  loadings <- getLoadings(f)
  stopifnot(identical(dim(loadings), c(3L, 1L)))
  write.csv(data, file.path(out, paste0(case, "-data.csv")), row.names = FALSE)
  write.csv(result, file.path(out, paste0(case, "-cutpoints.csv")), row.names = FALSE)
  write.csv(tcrossprod(loadings), file.path(out, paste0(case, "-covariance.csv")), row.names = FALSE)
  write.csv(data.frame(loglik = as.numeric(ll), nobs = nobs(f)),
            file.path(out, paste0(case, "-metrics.csv")), row.names = FALSE)
}
cat("R ordinal latent cases passed\n")
