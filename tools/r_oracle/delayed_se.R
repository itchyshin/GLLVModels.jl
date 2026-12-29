library(gllvmTMB)

args <- commandArgs(TRUE)
data <- read.csv(args[[1L]])
fit_model <- function(se) {
  gllvmTMB(traits(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = FALSE),
           data = data, unit = "id", family = gaussian(),
           control = gllvmTMBcontrol(se = se, svd_start = FALSE, n_init = 1L))
}
fast <- fit_model(FALSE)
eager <- fit_model(TRUE)
late <- standard_errors(fast)
stopifnot(is.null(fast$sd_report), !is.null(late$sd_report),
          identical(fast$opt$par, late$opt$par),
          identical(eager$opt$par, late$opt$par),
          identical(vcov(eager), vcov(late)),
          identical(standard_errors(late), late),
          identical(late$sd_report$pdHess, TRUE))
without_object <- fast
without_object$tmb_obj <- NULL
refusal <- tryCatch(standard_errors(without_object), error = identity)
stopifnot(inherits(refusal, "gllvmTMB_standard_errors_no_tmb_obj"))
se <- sqrt(diag(vcov(late)))
stopifnot(all(is.finite(se)), all(se > 0))
write.csv(data.frame(coefficient = names(se), se = unname(se)),
          args[[2L]], row.names = FALSE)
cat("Deferred and eager fixed-effect covariance are identical. A fit without the retained TMB object refuses delayed SEs.\n")
