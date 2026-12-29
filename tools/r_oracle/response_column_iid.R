library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
out <- commandArgs(TRUE)[[1L]]
source <- file.path(out, "wide-reference-interleaved")
long <- read.csv(file.path(out, "training.csv"))
wide <- read.csv(file.path(source, "wide.csv"))
metadata <- read.csv(file.path(source, "metadata.csv"))
wide_lhs <- paste0("traits(", paste(metadata$trait, collapse = ", "), ")")
control <- gllvmTMBcontrol(se = FALSE)
for (kind in c("full", "diag")) {
  bar <- if (kind == "full") "|" else "||"
  rhs <- paste("0 + pathway + x:pathway + column_coef(1 + x", bar, "trait)")
  fl <- gllvmTMB(as.formula(paste("value ~", rhs)), long, trait = "trait",
                 unit = "unit", column_data = metadata, control = control, silent = TRUE)
  fw <- gllvmTMB(as.formula(paste(wide_lhs, "~", rhs)), wide,
                 unit = "unit", column_data = metadata, control = control, silent = TRUE)
  Sl <- extract_Sigma(fl, level = "column_coef")
  Sw <- extract_Sigma(fw, level = "column_coef")
  stopifnot(fl$opt$convergence == 0L, fw$opt$convergence == 0L,
            abs(as.numeric(logLik(fl)) - as.numeric(logLik(fw))) < 1e-8,
            isTRUE(all.equal(Sl, Sw, tolerance = 1e-5)),
            identical(Sw$rho_status, "not_applicable"),
            is.null(Sw$rho), is.null(Sw$K_rho), identical(Sw$source$type, "iid"))
  fixed <- fw$tmb_obj$env$parList(fw$opt$par)$b_fix
  long_fixed <- fl$tmb_obj$env$parList(fl$opt$par)$b_fix
  stopifnot(isTRUE(all.equal(fixed, long_fixed, tolerance = 1e-5)))
  print(list(kind = kind, logLik = as.numeric(logLik(fw)), covariance = Sw$Sigma))
  write.csv(data.frame(term = colnames(fw$tmb_data$X_fix), estimate = fixed),
            file.path(out, paste0("iid-", kind, "-fixed.csv")), row.names = FALSE)
  write.csv(Sw$Sigma, file.path(out, paste0("iid-", kind, "-covariance.csv")), row.names = FALSE)
  write.csv(data.frame(loglik = as.numeric(logLik(fw)), sigma = fw$report$sigma_eps[[1L]],
                       nobs = nobs(fw), df = attr(logLik(fw), "df")),
            file.path(out, paste0("iid-", kind, "-stats.csv")), row.names = FALSE)
}
