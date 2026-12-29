library(gllvmTMB)
args <- commandArgs(TRUE)
wide <- read.csv(args[[1L]])
out <- args[[2L]]
fit <- gllvmTMB(traits(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = FALSE),
                wide, unit = "id")
stopifnot(fit$opt$convergence == 0L)
t <- tidy(fit, effects = "fixed", conf.int = TRUE, conf.level = 0.9)
stopifnot(nrow(t) == 3L, all(t$link == "identity"),
          all(c("term", "estimate", "std.error", "conf.low", "conf.high") %in% names(t)))
r <- tidy(fit, effects = "fixed")
stopifnot(identical(r$term, t$term), !any(c("conf.low", "conf.high") %in% names(r)))
s <- summary(fit)
stopifnot(isTRUE(all.equal(t$estimate, s$fixef$Estimate)),
          isTRUE(all.equal(t$std.error, s$fixef$Std.Err)),
          identical(s$header$estimator, "ML"))
write.csv(t, file.path(out, "fixed.csv"), row.names = FALSE)
write.csv(data.frame(p = s$header$n_traits, likelihood = s$header$logLik,
                     converged = s$header$convergence == 0L),
          file.path(out, "header.csv"), row.names = FALSE)
