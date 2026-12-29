# Complete Gaussian dep fits with an explicit observation SD.
library(gllvmTMB)
args <- commandArgs(TRUE)
if (length(args) != 2L) stop("Usage: known_scale_gaussian_dep.R INPUT.csv OUTPUT_DIR")
wide <- read.csv(args[[1]])
out <- args[[2]]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
helper <- if ("responses" %in% getNamespaceExports("gllvmTMB")) "responses" else "traits"
label <- if (helper == "responses") "response" else "trait"
labels <- letters[1:4]
long <- do.call(rbind, lapply(labels, function(name) {
  data <- data.frame(id=wide$id, value=wide[[name]])
  data[[label]] <- name
  data
}))
long <- long[rev(seq_len(nrow(long))), ]
control <- gllvmTMBcontrol(optimizer="optim",
                          optArgs=list(method="BFGS", control=list(reltol=1e-13)))
save_table <- function(x, key) {
  write.table(x, file.path(out, paste0(key, ".tsv")), sep="\t",
              row.names=FALSE, col.names=FALSE, quote=FALSE, na="NA")
}
emit <- function(fit, key, sd) {
  stopifnot(fit$opt$convergence == 0L)
  ll <- suppressWarnings(logLik(fit))
  par <- fit$tmb_obj$env$parList()
  stopifnot(all(abs(exp(par$log_sigma_eps) - sd) < 1e-14))
  save_table(t(c(as.numeric(ll), attr(ll, "df"), nobs(fit), df.residual(fit),
                 suppressWarnings(AIC(fit)), suppressWarnings(BIC(fit)))), paste0(key, "-fit"))
  save_table(t(par$b_fix), paste0(key, "-coef"))
  covariance <- extract_Sigma(fit, level="unit", part="total")
  stopifnot(identical(rownames(covariance$Sigma), labels))
  save_table(covariance$Sigma, paste0(key, "-sigma"))
  save_table(covariance$R, paste0(key, "-cor"))
  omega <- extract_Omega(fit)
  stopifnot(identical(omega$Omega, covariance$Sigma), identical(omega$tiers_used, "B"),
            length(omega$note) == 0L,
            all(omega$residual_split$sigma2_total == 0))
  save_table(omega$Omega, paste0(key, "-omega"))
  save_table(omega$R_Omega, paste0(key, "-omega-cor"))
  shares <- VP(fit)
  stopifnot(identical(rownames(shares), labels),
            identical(colnames(shares), c("rr_B", "residual")))
  save_table(shares, paste0(key, "-vp"))
}
fw <- as.formula(sprintf("%s(a,b,c,d) ~ 1 + dep(1 | id)", helper))
fl <- as.formula(sprintf("value ~ 0 + %s + dep(0 + %s | id)", label, label))
for (sd in c(.05, .30, .65)) {
  key <- sprintf("%02d", as.integer(round(100*sd)))
  emit(gllvmTMB(fw, wide, unit="id", known_sigma_eps=sd, control=control),
       paste0(key, "-wide"), sd)
  request <- list(fl, long, unit="id", known_sigma_eps=sd, control=control)
  request[[label]] <- label
  emit(do.call(gllvmTMB, request), paste0(key, "-long"), sd)
}

for (sd in list(TRUE, -1, Inf, c(.05, .30))) {
  reason <- tryCatch(gllvmTMB(fw, wide, unit="id", known_sigma_eps=sd,
                              control=control), error=conditionMessage)
  stopifnot(is.character(reason), grepl("finite nonnegative", reason, fixed=TRUE))
}
reason <- tryCatch(gllvmTMB(fw, wide, unit="id", known_sigma_eps=0,
                            control=control), error=conditionMessage)
stopifnot(is.character(reason), grepl("only for the exact two-kernel", reason, fixed=TRUE))
