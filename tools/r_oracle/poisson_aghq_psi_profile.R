suppressPackageStartupMessages(library(gllvmTMB))
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
args <- commandArgs(TRUE)
wide <- read.csv(args[[1]])
wide$unit <- factor(wide$unit)
ctl <- gllvmTMBcontrol(aghq = 15L, aghq_ridge = Inf, se = FALSE)
name <- args[[2]]
marker <- if (name == "pin") "traits" else "responses"
formula <- as.formula(sprintf("%s(t1, t2, t3) ~ 1 + latent(1 | unit, d = 1, unique = TRUE)", marker))
fit <- gllvmTMB(formula, wide, family = poisson(), unit = "unit", control = ctl)
stopifnot(isTRUE(fit$aghq$nested_poisson), isTRUE(fit$aghq$converged))
long <- data.frame(unit = rep(wide$unit, 3L),
                   response = factor(rep(c("t1", "t2", "t3"), each = nrow(wide)), levels=c("t1", "t2", "t3")),
                   value = unlist(wide[c("t1", "t2", "t3")], use.names=FALSE))
call <- list(formula=value ~ 0 + response + latent(0 + response | unit, d = 1, unique = TRUE),
             data=long, family=poisson(), unit="unit", control=ctl)
call[[if (name == "pin") "trait" else "response"]] <- "response"
fit_long <- do.call(gllvmTMB, call)
stopifnot(isTRUE(fit_long$aghq$nested_poisson), isTRUE(fit_long$aghq$converged),
          nobs(fit_long)==165, nobs(fit)==165,
          abs(as.numeric(logLik(fit_long) - logLik(fit))) < 1e-8)
p <- aghq_psi_profile(fit,"t2",c(.02,0,.02))
plong <- aghq_psi_profile(fit_long,"t2",c(.02,0,.02))
stopifnot(identical(p[c("trait","variance","status")],plong[c("trait","variance","status")]),
          max(abs(p$nll - plong$nll)) < 1e-7)
cat("Ordinary R wide and long admit nested AGHQ, 165 measurements, NLL gap", max(abs(p$nll - plong$nll)), "\n")

# Move only the stored focal SD on copies. Recalculate the reference
# objective at each copied point before dispatching the public profile.
original <- fit$opt$par
cached <- fit$tmb_obj$env$last.par.best
target <- which(names(original) == "theta_diag_B")[2L]
objective <- gllvmTMB:::.aghq_poisson_unique_objective(
  fit$tmb_data, original, gllvmTMB:::.gllvmTMB_aghq_grid(1L, fit$aghq$k)
)
sds <- c(0.99e-6, 1e-6, 1.01e-6, sqrt(6.624356848410565e-7))
rows <- lapply(seq_along(sds), function(i) {
  x <- fit
  x$opt$par[target] <- log(sds[i])
  x$opt$objective <- objective(x$opt$par)
  candidate <- aghq_psi_profile(x,"t2",c(.02,0,.02))
  expected <- if (i <= 2L) c(0,.02) else c(0,unname(exp(x$opt$par[target])^2),.02)
  cat("Stored SD", sds[i], "grid", paste(format(candidate$variance,digits=16),collapse=" "), "\n")
  stopifnot(identical(candidate$variance,expected), all(is.finite(candidate$nll)),
            identical(candidate$status, ifelse(candidate$delta_nll < -1e-6,"better_than_fit","ok")))
  data.frame(stored_sd=sds[i], candidate)
})
stopifnot(identical(fit$opt$par,original), identical(fit$tmb_obj$env$last.par.best,cached))
tab <- do.call(rbind,rows)
write.csv(tab,args[[3]],row.names=FALSE)
print(tab,digits=15)
