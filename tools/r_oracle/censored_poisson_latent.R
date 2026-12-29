library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
candidate <- "--candidate-names" %in% args[-1L]
label <- if (candidate) "response" else "trait"
set.seed(8246L)
n <- 210L
unit <- seq_len(n)
off <- 0.15 * cos(unit * 0.27)
lp <- outer(rnorm(n), c(0.66, -0.5, 0.74)) +
  matrix(rep(c(0.8, 1.4, 1.2), each = n), n)
values <- rpois(length(lp), exp(lp))
limits <- rep(c(4L, 6L, 8L), each = n)
data <- data.frame(unit = rep(unit, 3L), off = rep(off, 3L),
                   response = rep(c("a", "b", "c"), each = n),
                   value = pmin(values, limits), flag = as.integer(values >= limits))
names(data)[3L] <- label
formula <- as.formula(paste0("cbind(value, flag) ~ 0 + ", label,
                             " + latent(0 + ", label, " | unit, d = 1, unique = FALSE)"))
with_offset <- update(formula, . ~ . + offset(off))
refused <- tryCatch(do.call(gllvmTMB, c(list(formula = with_offset, data = data, unit = "unit",
                                           family = censored_poisson()),
                                      setNames(list(label), label))), error = identity)
stopifnot(inherits(refused, "error"),
          grepl("offsets are supported for count families", conditionMessage(refused), fixed = TRUE))
for (case in c("complete", "masked")) {
  rows <- data
  if (case == "masked") rows$flag[seq(13L, nrow(rows), by = 13L)] <- NA_integer_
  fit <- do.call(gllvmTMB, c(list(formula = formula, data = rows, unit = "unit",
                               family = censored_poisson(), control = gllvmTMBcontrol(n_init = 1L, se = FALSE),
                               missing = miss_control(response = "include")),
                            setNames(list(label), label)))
  stopifnot(fit$opt$convergence == 0L, nobs(fit) == sum(!is.na(rows$flag)))
  L <- getLoadings(fit)
  stopifnot(identical(dim(L), c(3L, 1L)))
  names(rows)[3L] <- "response"
  write.csv(rows, file.path(out, paste0(case, "-data.csv")), row.names = FALSE)
  write.csv(tcrossprod(L), file.path(out, paste0(case, "-cov.csv")), row.names = FALSE)
  write.csv(data.frame(loglik = as.numeric(logLik(fit)), nobs = nobs(fit)),
            file.path(out, paste0(case, "-fit.csv")), row.names = FALSE)
}
