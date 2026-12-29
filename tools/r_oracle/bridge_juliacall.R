# Run after bridge_postfit.jl emit and bridge_postfit.R. Pass the directory
# of those fixtures, a resolved Julia environment, the GLLVModels checkout,
# and Julia's bin directory. Use --responses for the R naming candidate.
library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
args <- commandArgs(TRUE)
stopifnot(length(args) %in% c(4L, 5L))
out <- args[[1L]]
wide_verb <- if ("--responses" %in% args) "responses" else "traits"
options(gllvmTMB.julia_project = args[[2L]],
        gllvmTMB.GLLVModels.jl.path = args[[3L]],
        gllvmTMB.julia_home = args[[4L]])
audit_dir <- Sys.getenv("GLLVM_BRIDGE_TRAINING_AUDIT")
if (nzchar(audit_dir)) dir.create(audit_dir, recursive = TRUE, showWarnings = FALSE)
audit_training_design <- function(fit, tag) {
  frame_methods <- list(model.frame = model.frame, model.matrix = model.matrix, terms = terms)
  failures <- lapply(frame_methods, function(method) tryCatch(method(fit), error = identity))
  stopifnot(all(vapply(failures, inherits, logical(1), "gllvmTMB_training_frame_unavailable")))
  write.table(data.frame(
    accessor = names(failures),
    condition = vapply(failures, function(e) class(e)[1L], character(1)),
    message = vapply(failures, function(e) strsplit(conditionMessage(e), "\n")[[1L]][1L],
                     character(1))
  ), file.path(audit_dir, paste0(tag, "-training-accessors.tsv")),
  row.names = FALSE, quote = FALSE, sep = "\t")
  residual_df <- df.residual(fit)
  stopifnot(is.null(fit$formula), is.null(fit$data),
            residual_df == nobs(fit) - attr(logLik(fit), "df"))
  write.table(data.frame(nobs = nobs(fit), df = attr(logLik(fit), "df"),
                         residual_df = residual_df, loglik = as.numeric(logLik(fit))),
              file.path(audit_dir, paste0(tag, "-training.tsv")),
              row.names = FALSE, quote = FALSE, sep = "\t")
  cat(tag, "refuses all three training accessors and returns residual df", residual_df, "\n")
}
cat("JuliaCall version:", as.character(packageVersion("JuliaCall")), "\n")
for (tag in c("gaussian", "poisson", "poisson-masked")) {
  family <- sub("-masked$", "", tag)
  read_fixture <- function(suffix) {
    read.table(file.path(out, paste0(tag, "-", suffix, ".tsv")), header = FALSE)
  }
  payload <- function(field) as.matrix(read_fixture(paste0("payload-", field)))
  traits <- as.vector(payload("labels"))
  units <- as.vector(payload("units"))
  y <- payload("y")
  dimnames(y) <- list(traits, units)
  if (tag == "poisson-masked") y[payload("mask") == 0] <- NA_real_
  data <- data.frame(unit = units, t(y), check.names = FALSE)
  formula <- as.formula(sprintf("%s(r3,r1,r4,r2) ~ 1 + latent(1 | unit, d=1, unique=FALSE)", wide_verb))
  distribution <- if (family == "gaussian") gaussian() else poisson()
  fit <- gllvmTMB(formula, data, unit = "unit", family = distribution, engine = "julia",
                 missing = miss_control(response = "include"))
  stopifnot(inherits(fit, "gllvmTMB_julia"))
  coefficient <- coef(fit)
  loads <- coefficient$loadings[traits, , drop = FALSE]
  target_loads <- payload("loadings")
  likelihood <- logLik(fit)
  stopifnot(max(abs(coefficient$alpha[traits] - as.vector(payload("alpha")))) < 1e-8,
            max(abs(tcrossprod(loads) - tcrossprod(target_loads))) < 1e-8,
            abs(as.numeric(likelihood) - as.numeric(payload("loglik"))) < 1e-8,
            attr(likelihood, "df") == as.numeric(payload("df")),
            attr(likelihood, "nobs") == as.numeric(payload("nobs")))
  if (nzchar(audit_dir)) {
    audit_training_design(fit, tag)
    if (tag == "gaussian") {
      axis <- if (wide_verb == "responses") "response" else "trait"
      long <- data.frame(unit = rep(units, each = length(traits)),
                         value = as.vector(y))
      long[[axis]] <- factor(rep(traits, length(units)), levels = traits)
      long_formula <- as.formula(sprintf(
        "value ~ 0 + %s + latent(0 + %s | unit, d=1, unique=FALSE)", axis, axis
      ))
      spec <- list(long_formula, long, unit = "unit", family = gaussian(), engine = "julia")
      spec[[axis]] <- axis
      long_fit <- do.call(gllvmTMB, spec)
      stopifnot(inherits(long_fit, "gllvmTMB_julia"),
                abs(as.numeric(logLik(long_fit) - likelihood)) < 1e-8)
      audit_training_design(long_fit, "gaussian-long")
    }
  }
  for (type in c("link", "response")) {
    expected <- read_fixture(paste0("r-predict-", type))
    actual <- predict(fit, type = type)
    ordered <- match(paste(expected$V1, expected$V2), paste(actual$trait, actual$unit))
    stopifnot(!anyNA(ordered), length(unique(ordered)) == length(y))
    delta <- max(abs(expected$V3 - actual$est[ordered]))
    stopifnot(delta < 1e-8,
              max(abs(fitted(fit, type = type)[traits, units] - matrix(expected$V3, nrow(y)))) < 1e-8)
    cat(tag, type, "labeled predictions, maximum difference", delta, "\n")
  }
  for (type in c("response", "pearson")) {
    expected <- as.matrix(read_fixture(paste0("r-residual-", type)))
    actual <- residuals(fit, type = type)[traits, units]
    if (family != "gaussian") {
      stopifnot(identical(unname(is.na(actual)), unname(is.na(expected))))
    }
    measured <- !is.na(expected)
    stopifnot(max(abs(actual[measured] - expected[measured])) < 1e-8)
  }
}
cat("Genuine JuliaCall formula dispatch and public post-fit methods passed.\n")
