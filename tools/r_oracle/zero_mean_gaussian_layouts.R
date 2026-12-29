library(gllvmTMB)
args <- commandArgs(TRUE)
wide <- read.delim(args[1], header = FALSE)
labels <- letters[seq_len(ncol(wide))]
names(wide) <- labels
wide$unit <- seq_len(nrow(wide))
Y <- t(as.matrix(wide[labels]))
long <- data.frame(unit = rep(wide$unit, each = length(labels)),
                   response = factor(rep(labels, times = nrow(wide)), levels = labels),
                   value = as.vector(Y))
training_keys <- paste(long$unit, long$response)
long <- long[rev(seq_len(nrow(long))), ]

if (identical(args[3], "pin")) {
  names(wide)[names(wide) == "unit"] <- "site"
  names(long)[1:2] <- c("site", "trait")
  fits <- list(
    gllvmTMB(traits(a, b, c, d, e, f) ~ 0 + latent(1 | site, d = 2, unique = FALSE),
             wide, site = "site"),
    gllvmTMB(value ~ 0 + latent(0 + trait | site, d = 2, unique = FALSE),
             long, site = "site", trait = "trait")
  )
  unit <- "site"
} else {
  fits <- list(
    gllvmTMB(responses(a, b, c, d, e, f) ~ 0 + latent(1 | unit, d = 2, unique = FALSE),
             wide, unit = "unit"),
    gllvmTMB(value ~ 0 + latent(0 + response | unit, d = 2, unique = FALSE),
             long, unit = "unit", response = "response")
  )
  unit <- "unit"
}

reports <- lapply(fits, function(fit) {
  stopifnot(nobs(fit) == length(Y), length(fit$report$b_fix) == 0L)
  keys <- paste(fit$data[[unit]], fit$data[[fit$trait_col]])
  order <- match(training_keys, keys)
  stopifnot(length(order) == length(keys), all(!is.na(order)), !anyDuplicated(order))
  mean <- predict(fit)$est[order]
  B <- suppressMessages(extract_Sigma(fit, level = "unit", part = "shared"))$Sigma[labels, labels]
  V <- B + diag(fit$report$sigma_eps[[1L]]^2, length(labels))
  expected <- -0.5 * (length(Y) * log(2 * pi) +
                        ncol(Y) * as.numeric(determinant(V, logarithm = TRUE)$modulus) +
                        sum(Y * solve(V, Y)))
  stopifnot(abs(expected - as.numeric(logLik(fit))) < 1e-8,
            max(abs(mean - B %*% solve(V, Y))) < 1e-5)
  c(as.numeric(logLik(fit)), as.vector(V), mean)
})
stopifnot(max(abs(reports[[1]] - reports[[2]])) < 1e-5)
options(digits = 17)
write.table(reports[[1]], args[2], sep = "\t", row.names = FALSE, col.names = FALSE)
cat("R wide/long matched 720 keys, likelihood, covariance and conditional estimates\n")
