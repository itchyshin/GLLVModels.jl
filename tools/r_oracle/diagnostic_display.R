suppressPackageStartupMessages(library(gllvmTMB))
args <- commandArgs(TRUE)
out <- args[[1]]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
helper <- if ("--responses" %in% args) "responses" else "traits"

capture <- function(x, name, ...) {
  text <- capture.output(returned <- print(x, ...))
  stopifnot(identical(returned, x))
  writeLines(text, file.path(out, paste0(name, ".txt")))
}

x <- rep(c(0L,1L), 16L)
d <- data.frame(unit=seq_along(x), a=x, b=1L-x, x=x)
screen <- screen_gllvmTMB(as.formula(paste0(helper,"(a,b) ~ 1 + x")), d, unit="unit",
                           family=binomial())
capture(screen, "screen-actionable")
clean <- expand.grid(rep=1:5, a=0:1, b=0:1)
clean$unit <- seq_len(nrow(clean))
capture(screen_gllvmTMB(as.formula(paste0(helper,"(a,b) ~ 1")), clean, unit="unit",
    family=binomial(), control=screen_control(rare_warn_n=1, discordant_warn_n=1)),
    "screen-ordinary")
# Control the retained tables so this check tests printing independently
# of whether the engine can compute fixed-design separation.
screen$separation <- data.frame(severity=c("warning", "dependency_missing", "warning"))
screen$recommendations <- screen$recommendations[rep(1L,8),,drop=FALSE]
screen$recommendations$trait <- paste0("response-", 1:8)
screen$recommendations$evidence <- paste0("controlled evidence ", 1:8)
screen$recommendations$status <- c("WARN","FAIL","FAIL","WARN","FAIL","WARN","PASS","WARN")
capture(screen, "screen-controlled")

d <- read.table(args[[2]], sep="\t", header=TRUE)
form <- as.formula(paste0(helper,"(c,a,d,b) ~ 1 + latent(1 | unit, d=1, unique=FALSE)"))
rank <- select_lv(form, d, unit="unit", d_max=2L, criterion="bic_sites")
stopifnot(rank$selected_d == 2L, all(rank$table$pd_hessian))
capture(rank,"rank-sites")

controlled <- rank
controlled$selected_d <- 1L
controlled$criterion <- "bic"
controlled$engines <- c("Gaussian","Gaussian","Gaussian",NA_character_)
controlled$table <- data.frame(
  d=1:4, npar=c(9,12,14,NA), logLik=c(-100,-100+1e-7,-101,NA),
  aic=c(218,224,230,NA), bic=c(243,257,266,NA), aicc=c(219,225,231,NA),
  converged=c(TRUE,TRUE,FALSE,NA), pd_hessian=c(TRUE,NA,FALSE,NA),
  error=c(NA,NA,NA,"controlled fit failure"))
controlled$table <- gllvmTMB:::.select_lv_mark_loglik_saturation(controlled$table)
capture(controlled, "rank-controlled")

ridge <- read.table(args[[3]], sep="\t", header=TRUE, na.strings="NA")
class(ridge) <- c("gllvmTMB_ridge_path", "data.frame")
capture(ridge, "ridge-default")
capture(ridge, "ridge-tight", boundary_rel_thresh=.001)
ridge$max_loading[ridge$tau == 2 & !duplicated(paste(ridge$tau, ridge$trait))] <- NA
ridge$convergence[is.infinite(ridge$tau)] <- 1L
capture(ridge, "ridge-failed-infinite")
ridge$max_loading[ridge$tau == .5] <- NA
capture(ridge, "ridge-insufficient")
