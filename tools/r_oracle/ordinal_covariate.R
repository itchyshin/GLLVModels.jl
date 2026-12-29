library(gllvmTMB)
args <- commandArgs(TRUE)
wide <- read.csv(args[[1L]])
candidate <- "--candidate-names" %in% args[-(1:2)]
key <- if (candidate) "response" else "trait"
d <- data.frame(unit = rep(wide$unit, 3L),
                x = rep(sin(wide$unit * 0.33), 3L),
                response = factor(rep(c("a", "b", "c"), each = nrow(wide))),
                value = unlist(wide[c("a", "b", "c")], use.names = FALSE))
names(d)[names(d) == "response"] <- key
args_fit <- c(list(formula = reformulate(c(key, "x"), response = "value", intercept = FALSE),
                   data = d, unit = "unit", family = ordinal_probit(),
                   control = gllvmTMBcontrol(se = TRUE, n_init = 1L)), setNames(list(key), key))
fit <- do.call(gllvmTMB, args_fit)
stopifnot(fit$opt$convergence == 0L, isTRUE(fit$sd_report$pdHess))
report <- extract_cutpoints(fit)
stopifnot(nrow(report) == 3L, all(is.finite(report$tau_se)))
write.csv(report, file.path(args[[2L]], "r-cutpoints.csv"), row.names = FALSE)
write.csv(data.frame(loglik = as.numeric(logLik(fit)), slope = unname(coef(fit)[["x"]])),
          file.path(args[[2L]], "r-metrics.csv"), row.names = FALSE)
