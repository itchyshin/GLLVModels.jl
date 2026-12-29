# Arguments: output directory, runtime directory, JuliaCall project,
# GLLVModels checkout, Julia bin directory.
library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
runtime <- args[[2L]]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
options(digits = 17L, lifecycle_verbosity = "warning",
        gllvmTMB.julia_project = args[[3L]],
        gllvmTMB.GLLVModels.jl.path = args[[4L]],
        gllvmTMB.julia_home = args[[5L]])
modern <- "responses" %in% getNamespaceExports("gllvmTMB")
wide_helper <- if (modern) "responses" else "traits"
label_col <- if (modern) "response" else "trait"

write_data <- function(value, name, header = TRUE) {
  write.table(value, file.path(out, paste0(name, ".tsv")), sep = "\t",
              row.names = FALSE, col.names = header, quote = FALSE, na = "NA")
}
capture <- function(expr, name, level, fit) {
  warnings <- character()
  result <- withCallingHandlers(suppressMessages(expr), warning = function(w) {
    warnings <<- c(warnings, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  target <- suppressMessages(extract_Sigma(fit, level = level,
                                           part = "total", link_residual = "none"))
  stopifnot(any(grepl("was deprecated", warnings, fixed = TRUE)),
            is.null(result) == is.null(target))
  if (!is.null(result)) {
    suffix <- if (level == "unit") "B" else "W"
    stopifnot(identical(names(result), paste0(c("Sigma_", "R_"), suffix)),
              identical(result[[1]], target$Sigma), identical(result[[2]], target$R))
    write_data(result[[1]], paste0(name, "-Sigma"), FALSE)
    write_data(result[[2]], paste0(name, "-R"), FALSE)
    write_data(rownames(result[[1]]), paste0(name, "-labels"), FALSE)
  }
  !is.null(result)
}
record <- function(fit, key) {
  B <- capture(extract_Sigma_B(fit), paste0(key, "-B"), "unit", fit)
  W <- capture(extract_Sigma_W(fit), paste0(key, "-W"), "unit_obs", fit)
  write_data(data.frame(ll = as.numeric(suppressWarnings(logLik(fit))),
                        nobs = nobs(fit), B = B, W = W), paste0(key, "-fit"))
}

for (kind in c("fixed", "shared", "unique")) {
  has_unique <- kind == "unique"
  data <- read.csv(file.path(runtime, if (has_unique) "matched-vp.csv" else "matched-gaussian.csv"))
  names(data)[1L] <- "unit"
  labels <- names(data)[-1L]
  rhs <- if (kind == "fixed") "1" else
    sprintf("1 + latent(1 | unit, d=1, unique=%s)", toupper(has_unique))
  form <- as.formula(sprintf("%s(%s) ~ %s", wide_helper, paste(labels, collapse=","), rhs))
  record(gllvmTMB(form, data, unit="unit"), kind)
}

set.seed(41842)
n <- 36L
reps <- 4L
unit <- sprintf("u%02d", rep(seq_len(n), each=reps))
unit_obs <- sprintf("o%03d", seq_along(unit))
B <- tcrossprod(c(.9,.7,-.6)) + diag(c(.38,.28,.25))
W <- tcrossprod(c(.6,-.45,.55)) + diag(c(.35,.30,.27))
Y <- matrix(rnorm(3*n),n,3) %*% chol(B)
Y <- Y[rep(seq_len(n),each=reps),] + matrix(rnorm(3*n*reps),n*reps,3) %*% chol(W)
wide <- data.frame(unit, unit_obs, a=Y[,1], b=Y[,2], c=Y[,3])
long <- data.frame(unit=rep(unit,3), unit_obs=rep(unit_obs,3),
                   response=rep(c("a","b","c"),each=n*reps), value=as.vector(Y))
write_data(wide, "repeated-data")
names(long)[3L] <- label_col
repeated_rhs <- sprintf("0 + %s + latent(0 + %s | unit,d=1,unique=TRUE) + latent(0 + %s | unit_obs,d=1,unique=TRUE)",
                        label_col, label_col, label_col)
repeated_args <- list(as.formula(paste("value ~", repeated_rhs)), long,
                      unit="unit", unit_obs="unit_obs",
                      control=gllvmTMBcontrol(n_init=1L, init_jitter=0, se=FALSE), silent=TRUE)
repeated_args[[label_col]] <- label_col
repeated <- do.call(gllvmTMB, repeated_args)
record(repeated, "repeated")
write_data(repeated$report$sigma_eps, "repeated-residual-sd", FALSE)

beta_dir <- file.path(runtime, "response-kernel-coefficients", "bridge-beta", "pin")
beta <- readRDS(file.path(beta_dir, "beta-masked-input.rds"))
beta_formula <- as.formula(sprintf("%s(r1,r2,r3,r4) ~ 1 + latent(1|unit,d=1,unique=FALSE)",
                                   wide_helper))
beta_fit <- gllvmTMB(beta_formula,beta,unit="unit",family=Beta(),engine="julia",
                     missing=miss_control(response="include"))
record(beta_fit, "beta")
write_data(suppressMessages(extract_Sigma(beta_fit)$Sigma), "beta-auto", FALSE)

native_beta <- gllvmTMB(beta_formula,beta,unit="unit",family=Beta(),
                       control=gllvmTMBcontrol(integration="laplace", se=FALSE),
                       missing=miss_control(response="include"))
record(native_beta, "beta-tmb")
