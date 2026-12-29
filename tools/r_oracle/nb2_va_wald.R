suppressPackageStartupMessages(library(gllvmTMB))
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
args <- commandArgs(TRUE)
stopifnot(length(args) %in% 2:3)
out <- args[[1L]]
fixtures <- args[[2L]]
wide_verb <- if ("--responses" %in% args) "responses" else "traits"
dir.create(out, recursive = TRUE, showWarnings = FALSE)
control <- gllvmTMBcontrol(integration = "va", se = FALSE, warn_runaway = FALSE)
include <- miss_control(response = "include")

fit <- function(data, rank, ...) {
  code <- sprintf("%s(%s) ~ 1 + latent(1 | unit, d = %d, unique = FALSE)",
                  wide_verb, paste(names(data)[-1L], collapse = ", "), rank)
  gllvmTMB(as.formula(code), data, unit = "unit", family = nbinom2(),
           control = control, silent = TRUE, ...)
}

read_wide <- function(tag) {
  read.csv(file.path(fixtures, paste0("va-nb2-fit-", tag, "-data.csv")), na.strings = "missing")
}

record_wald <- function(data, tag, rank, ...) {
  m <- fit(data, rank, ...)
  stopifnot(inherits(m, "gllvmTMB_va"), m$status == "healthy", m$eval_method == "gh")
  C <- vcov(m)
  ci <- confint(m, parm = c(3L, 1L, 3L), level = .90)
  objective <- m$engine_result$objective
  par <- m$engine_result$best$par
  n <- nrow(data)
  k <- ncol(data) - 1L
  schur <- gllvmTMB:::.va_r3_schur_fixed_covariance(objective, par, N=n, q=rank)
  stopifnot(schur$status == "ok", sum(schur$names == "log_phi_nbinom2") == k,
            identical(attr(C, "calibrated"), FALSE),
            identical(attr(ci, "calibrated"), FALSE),
            identical(rownames(ci), make.unique(rownames(C)[c(3L, 1L, 3L)])),
            max(abs(C - schur$covariance[1:k,1:k])) < 1e-12)
  dump <- function(a, suffix) {
    write.table(matrix(sprintf("%.17g",a), nrow=nrow(a)), file.path(out,paste0(tag,"-",suffix,".tsv")),
                sep="\t", row.names=FALSE,col.names=FALSE,quote=FALSE)
  }
  dump(C, "covariance")
  dump(ci, "interval")
  dump(schur$covariance, "full")
  write.table(data.frame(name=names(par),value=sprintf("%.17g",par)),
              file.path(out,paste0(tag,"-point.tsv")),sep="\t",row.names=FALSE,col.names=FALSE,quote=FALSE)
  cat(tag, "VA-Wald", n, "units,", nrow(schur$covariance), "global coordinates\n")
}
record_wald(read_wide("one"), "one", 1L)
record_wald(read_wide("masked"), "masked", 1L, missing = include)
record_wald(read_wide("two"), "two", 2L, missing = include)
