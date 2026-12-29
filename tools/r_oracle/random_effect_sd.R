# Generate oracle values with gllvmTMB 217a2e6b3408e050da44018af4387ef4a8a3dc96.
library(gllvmTMB)
args <- commandArgs(TRUE)
if (length(args) != 2L) stop("Usage: random_effect_sd.R INPUT.csv OUTPUT_DIR")
destination <- args[[2L]]
dir.create(destination, recursive = TRUE, showWarnings = FALSE)
wide <- read.csv(args[[1L]])
options(digits = 17)

emit <- function(tag, fit, data, response_names) {
  stopifnot(isTRUE(fit$integrated_gaussian_diag_B), isTRUE(fit$sd_report$pdHess))
  sd <- getREsd(fit, block = "diag_unit")
  stopifnot(identical(sd, getREsd(fit)), identical(sd, getREsd(fit, block = "diag_unit")),
            identical(dim(sd), c(length(response_names), nrow(data))), all(is.finite(sd)))
  par <- fit$sd_report$par.fixed
  keys <- names(par)
  eps <- exp(fit$tmb_obj$env$parList()$log_sigma_eps[[1L]])
  write.table(data.frame(response = rep(response_names, nrow(data)),
                         unit = rep(data$id, each = length(response_names)),
                         sd = as.numeric(sd)),
              file.path(destination, paste0(tag, "-sd.tsv")), sep = "\t", row.names = FALSE, quote = FALSE)
  write.table(data.frame(key = keys, value = unname(par)),
              file.path(destination, paste0(tag, "-par.tsv")), sep = "\t", row.names = FALSE, quote = FALSE)
  write.table(data.frame(loglik = as.numeric(logLik(fit)), residual_sd = eps),
              file.path(destination, paste0(tag, "-fit.tsv")), sep = "\t", row.names = FALSE, quote = FALSE)
}

wide_helper <- if ("responses" %in% getNamespaceExports("gllvmTMB")) "responses" else "traits"
formula_for <- function(columns, rank) {
  as.formula(sprintf("%s(%s) ~ 1 + latent(1 | id, d = %d, unique = TRUE)",
                     wide_helper, paste(columns, collapse = ", "), rank))
}
form <- formula_for(c("a", "b", "c", "d"), 1L)
control <- gllvmTMBcontrol(optimizer = "optim", optArgs = list(method = "BFGS", control = list(reltol = 1e-13)))
fit <- gllvmTMB(form, wide, unit = "id", control = control)
emit("rank1", fit, wide, c("a", "b", "c", "d"))
absent <- tryCatch(getREsd(fit, block = "diag_unit_obs"), error = identity)
ambiguous <- tryCatch(getREsd(fit, block = "diag_u"), error = identity)
no_sd_fit <- gllvmTMB(form, wide, unit = "id", control = gllvmTMBcontrol(se = FALSE))
no_sd <- tryCatch(getREsd(no_sd_fit), error = identity)
stopifnot(inherits(absent, "gllvmTMB_getREsd_block_absent"), inherits(ambiguous, "error"),
          inherits(no_sd, "gllvmTMB_getREsd_no_sdreport"))

set.seed(4285)
n <- 170L
loadings <- matrix(c(1.2, .9, -.6, .7, -.3, .25, 0, .5, .8, -.25, .85, -.7), 6, 2)
Y <- as.matrix(matrix(rnorm(n*2), n, 2) %*% t(loadings) + matrix(rnorm(n*6), n, 6) * .55)
colnames(Y) <- letters[1:6]
wide2 <- data.frame(id = seq_len(n), Y)
form2 <- formula_for(letters[1:6], 2L)
fit2 <- gllvmTMB(form2, wide2, unit = "id", control = control)
emit("rank2", fit2, wide2, letters[1:6])
write.table(wide2, file.path(destination, "rank2-data.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)

label <- if (wide_helper == "responses") "response" else "trait"
long_case <- function(tag, data, rank, covariate = FALSE) {
  responses <- setdiff(names(data), c("id", "x"))
  long <- do.call(rbind, lapply(responses, function(name) {
    out <- data.frame(id = data$id, value = data[[name]])
    out[[label]] <- name
    if (covariate) out$x <- data$x
    out
  }))
  long <- long[rev(seq_len(nrow(long))), ]
  fixed <- paste0("0 + ", label, if (covariate) " + x" else "")
  formula <- as.formula(sprintf("value ~ %s + latent(0 + %s | id, d = %d, unique = TRUE)",
                                fixed, label, rank))
  args <- list(formula, long, unit = "id", control = control)
  args[[label]] <- label
  fit <- do.call(gllvmTMB, args)
  emit(tag, fit, data, responses)
}
long_case("long-rank1", wide, 1L)
long_case("long-rank2", wide2, 2L)
wide$x <- sin(2 * pi * seq_len(nrow(wide)) / nrow(wide))
wide[c("a", "b", "c", "d")] <- wide[c("a", "b", "c", "d")] + 0.7 * wide$x
long_case("long-covariate", wide, 1L, covariate = TRUE)
