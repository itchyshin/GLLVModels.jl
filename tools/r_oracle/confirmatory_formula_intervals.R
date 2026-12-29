# Public confirmatory formula loading-interval reference.
library(gllvmTMB)
args <- commandArgs(TRUE)
stopifnot(length(args) == 2L)
wide <- read.csv(args[1L])
out <- args[2L]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
labels <- c("a", "b", "c")
wide[labels] <- lapply(wide[labels], function(v) v - mean(v))
helper <- if ("responses" %in% getNamespaceExports("gllvmTMB")) "responses" else "traits"
response <- if (helper == "responses") "response" else "trait"
long <- stack(wide[labels])
names(long)[names(long) == "ind"] <- response
long$id <- rep(wide$id, 3L)
long <- long[rev(seq_len(nrow(long))), ]
pins <- matrix(c(.65, NA_real_, NA_real_), 3L, 1L, dimnames = list(labels, "LV1"))

save_table <- function(value, name) {
  write.table(value, file.path(out, paste0(name, ".tsv")), sep = "\t",
              row.names = FALSE, quote = FALSE, na = "NA")
}
fit_model <- function(layout, constraint, se) {
  d <- ncol(constraint)
  f <- if (layout == "wide") {
    as.formula(sprintf("%s(a,b,c) ~ 0 + latent(1 | id,d=%d,unique=FALSE)", helper, d))
  } else {
    as.formula(sprintf("values ~ 0 + latent(0 + %s | id,d=%d,unique=FALSE)", response, d))
  }
  control <- gllvmTMBcontrol(se = se, optimizer = "optim",
                             optArgs = list(method = "BFGS", control = list(reltol = 1e-13)))
  request <- list(f, if (layout == "wide") wide else long,
                  unit = "id", lambda_constraint = list(unit = constraint), control = control)
  if (layout == "long") request[[response]] <- response
  fit <- do.call(gllvmTMB, request)
  stopifnot(fit$opt$convergence == 0L)
  fit
}
for (layout in c("wide", "long")) {
  fit <- fit_model(layout, pins, TRUE)
  skipped <- fit_model(layout, pins, FALSE)
  save_table(loading_ci(fit, conf_level = .9), paste0(layout, "-wald"))
  save_table(loading_ci(fit, method = "wald_asym", conf_level = .9),
             paste0(layout, "-wald-asym"))
  save_table(loading_ci(skipped, conf_level = .9), paste0(layout, "-wald-skipped"))
  save_table(loading_ci(fit, method = "profile", conf_level = .9), paste0(layout, "-profile"))
  save_table(flag_unreliable_loadings(fit, method = "profile", conf_level = .9,
                                      null_region = c(-.65, -.55)), paste0(layout, "-flags"))
  save_table(loading_ci(skipped, method = "profile", conf_level = .9),
             paste0(layout, "-profile-skipped"))
  save_table(loading_profile(skipped, conf_level = .9), paste0(layout, "-fallback-grid"))
  invalid <- tryCatch(loading_ci(fit, method = "profile", loading_scale = "standardized"),
                      error = conditionMessage)
  stopifnot(is.character(invalid), grepl("Standardised profile", invalid, fixed = TRUE))
}
for (zero in c(NA_real_, 0)) {
  M <- cbind(pins, LV2 = c(zero, .4, NA_real_))
  fit <- fit_model("wide", M, TRUE)
  key <- if (is.na(zero)) "structural-zero" else "explicit-zero"
  save_table(loading_ci(fit, method = "profile", conf_level = .9), key)
  save_table(flag_unreliable_loadings(fit, method = "profile", conf_level = .9),
             paste0(key, "-flags"))
}
