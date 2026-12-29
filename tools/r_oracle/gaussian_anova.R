library(gllvmTMB)
args <- commandArgs(TRUE)
wide <- read.csv(args[[1L]])
out <- args[[2L]]
fit1 <- gllvmTMB(traits(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = FALSE), wide, unit = "id")
fit2 <- gllvmTMB(traits(a, b, c) ~ 1 + latent(1 | id, d = 2, unique = FALSE), wide, unit = "id")
stopifnot(fit1$opt$convergence == 0L, fit2$opt$convergence == 0L)
default <- anova(fit2, fit1)
chisq <- anova(fit2, fit1, test = "chisq")
none <- anova(fit2, fit1, test = "none")
stopifnot(default$test[2L] == "chibar (q=2)", chisq$test[2L] == "chisq (requested)",
          none$test[2L] == "none", is.na(none$p.value[2L]),
          grepl("APPROXIMATION", attr(default, "note")[2L], fixed = TRUE))
stopifnot(inherits(tryCatch(anova(fit1, fit1), error = identity), "gllvmTMB_anova_not_comparable"))
write.csv(data.frame(rank = default$d, npar = default$npar, likelihood = default$logLik,
                     df = default$df, LRT = default$LRT, p = default$p.value, chisq = chisq$p.value),
          file.path(out, "anova.csv"), row.names = FALSE)
g <- expand.grid(LRT = c(-0.1, 0, 0.3, 3.0, 11.0), q = seq_len(5L))
g$p <- mapply(chibar2_pvalue, g$LRT, g$q)
write.csv(g, file.path(out, "mixture.csv"), row.names = FALSE)

n <- nrow(wide)
x <- sin(wide$id / 4)
z <- cos(wide$id / 7)
w <- sin(wide$id / 11)
long <- data.frame(id = rep(wide$id, 3L), value = c(wide$a, wide$b, wide$c),
                   trait = rep(c("a", "b", "c"), each = n),
                   x = rep(x, 3L), z = rep(z, 3L), w = rep(w, 3L))
base <- gllvmTMB(value ~ 0 + trait + latent(0 + trait | id, d = 1, unique = FALSE),
                 long, trait = "trait", unit = "id")
added_x <- gllvmTMB(value ~ 0 + trait + x + latent(0 + trait | id, d = 1, unique = FALSE),
                    long, trait = "trait", unit = "id")
compound <- gllvmTMB(value ~ 0 + trait + x + latent(0 + trait | id, d = 2, unique = FALSE),
                     long, trait = "trait", unit = "id")
other <- gllvmTMB(value ~ 0 + trait + z + w + latent(0 + trait | id, d = 1, unique = FALSE),
                   long, trait = "trait", unit = "id")
fixed <- anova(added_x, base)
mixed <- anova(compound, base)
stopifnot(fixed$test[2L] == "chisq", mixed$test[2L] == "refused",
          inherits(tryCatch(anova(added_x, other), error = identity), "gllvmTMB_anova_not_comparable"))
changed <- long
changed$value[1L] <- changed$value[1L] + 0.3
different <- gllvmTMB(value ~ 0 + trait + x + latent(0 + trait | id, d = 1, unique = FALSE),
                       changed, trait = "trait", unit = "id")
stopifnot(inherits(tryCatch(anova(base, different), error = identity), "gllvmTMB_anova_not_comparable"))
write.csv(data.frame(df = fixed$df[2L], LRT = fixed$LRT[2L], p = fixed$p.value[2L]),
          file.path(out, "anova-fixed.csv"), row.names = FALSE)

masked <- wide
masked$a[3L] <- NA_real_
m1 <- gllvmTMB(traits(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = FALSE), masked, unit = "id",
               missing = miss_control(response = "include"))
m2 <- gllvmTMB(traits(a, b, c) ~ 1 + latent(1 | id, d = 2, unique = FALSE), masked, unit = "id",
               missing = miss_control(response = "include"))
masked_test <- anova(m1, m2)
masked$a[3L] <- wide$a[3L]
masked$a[4L] <- NA_real_
different_mask <- gllvmTMB(traits(a, b, c) ~ 1 + latent(1 | id, d = 2, unique = FALSE), masked,
                           unit = "id", missing = miss_control(response = "include"))
stopifnot(masked_test$test[2L] == "chibar (q=2)",
          nobs(m1) == nobs(different_mask),
          inherits(tryCatch(anova(m1, different_mask), error = identity), "gllvmTMB_anova_not_comparable"))
write.csv(data.frame(LRT = masked_test$LRT[2L], p = masked_test$p.value[2L]),
          file.path(out, "anova-masked.csv"), row.names = FALSE)

no_latent <- gllvmTMB(traits(a, b, c) ~ 1, wide, unit = "id")
first_latent <- anova(no_latent, fit1)
stopifnot(first_latent$test[2L] == "refused", is.na(first_latent$p.value[2L]))
write.csv(data.frame(LRT = first_latent$LRT[2L]),
          file.path(out, "anova-first-latent.csv"), row.names = FALSE)
