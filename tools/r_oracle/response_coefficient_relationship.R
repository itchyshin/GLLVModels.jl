library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
out <- commandArgs(TRUE)[[1L]]
dat <- read.csv(file.path(out, "training.csv"))
K <- as.matrix(read.csv(file.path(out, "kernel.csv"), check.names = FALSE))
rownames(K) <- colnames(K)
dat$trait <- factor(dat$trait, levels = colnames(K))
A <- cov2cor(K) * outer(seq(1, 1.18, length.out = nrow(K)), seq(1, 1.18, length.out = nrow(K)))
dimnames(A) <- dimnames(K)
Afull <- rbind(cbind(A, unused = 0), unused = c(rep(0, nrow(A)), 2))
Kbad <- diag(diag(K))
dimnames(Kbad) <- dimnames(K)
control <- gllvmTMBcontrol(se = FALSE)
cases <- list(
  phylo_fixed = list(value ~ 1 + x + phylo_coef(1 + x | trait, vcv = K, rho = 0.58), K, FALSE),
  phylo_estimated = list(value ~ 1 + x + phylo_coef(1 + x | trait, vcv = K), K, FALSE),
  phylo_slope_endpoint = list(y_slope ~ 1 + x + phylo_coef(0 + x | trait, vcv = K, rho = 1), K, TRUE),
  animal_fixed = list(value ~ 1 + x + animal_coef(1 + x | trait, A = A, rho = 0.58), A, FALSE),
  animal_default = list(value ~ 1 + x + animal_coef(1 + x | trait, A = A), A, FALSE),
  animal_slope_endpoint = list(y_slope ~ 1 + x + animal_coef(0 + x | trait, A = A, rho = 1), A, TRUE),
  animal_independent = list(value ~ 1 + x + animal_coef(1 + x || trait, A = Afull, rho = 0), A, FALSE)
)
run <- function(formula, data = dat) {
  gllvmTMB(formula, data, trait = "trait", unit = "unit", control = control, silent = TRUE)
}
write_result <- function(key, fit, source, endpoint) {
  result <- extract_Sigma(fit, level = "column_coef")
  target <- result$rho * source + (1 - result$rho) * diag(diag(source))
  if (endpoint) target <- target + diag(1e-8, nrow(target))
  stopifnot(fit$opt$convergence == 0L, max(abs(result$K_rho - target)) < 1e-10)
  write <- function(value, suffix) {
    write.csv(value, file.path(out, paste0("relationship-", key, "-", suffix, ".csv")), row.names = FALSE)
  }
  write(result$K_rho, "source")
  write(result$Sigma, "coefficient")
  write(data.frame(loglik = as.numeric(logLik(fit)), rho = result$rho,
                   sigma = fit$report$sigma_eps[[1L]], type = result$source$type,
                   rho_status = result$rho_status, part = result$part, nobs = nobs(fit)), "summary")
  write(predict(fit), "prediction")
}

for (key in names(cases)) {
  case <- cases[[key]]
  write_result(key, run(case[[1L]]), case[[2L]], case[[3L]])
}
wide <- reshape(dat[c("unit", "trait", "x", "value")], v.names = "value",
                timevar = "trait", idvar = c("unit", "x"), direction = "wide")
names(wide) <- sub("^value\\.", "", names(wide))
lhs <- paste0("traits(", paste(colnames(K), collapse = ", "), ")")
region <- rep(c("north", "central", "south"), length.out = nrow(K))
metadata <- data.frame(trait = colnames(K), region = factor(region))
form <- as.formula(paste(lhs, "~ 0 + region + x:region + phylo_coef(1 + x | trait, vcv = K, rho = 0.58)"))
fit <- gllvmTMB(form, wide, unit = "unit", column_data = metadata,
                control = control, silent = TRUE)
write_result("phylo_wide", fit, K, FALSE)

must_refuse <- function(formula, message) {
  err <- tryCatch(run(formula), error = identity)
  stopifnot(inherits(err, "error"), grepl(message, conditionMessage(err), fixed = TRUE))
}
must_refuse(value ~ 1 + x + phylo_coef(1 + x | trait, vcv = Kbad), "not identifiable")
must_refuse(value ~ 1 + x + animal_coef(1 + x | trait, A = A, rho = NULL), "not yet available")
write.csv(A, file.path(out, "relationship-animal-matrix.csv"), row.names = FALSE)
write.csv(wide, file.path(out, "relationship-wide-table.csv"), row.names = FALSE)
write.csv(metadata, file.path(out, "relationship-wide-metadata.csv"), row.names = FALSE)
