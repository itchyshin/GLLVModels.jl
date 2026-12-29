suppressPackageStartupMessages(library(gllvmTMB))
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3",
          !"responses" %in% getNamespaceExports("gllvmTMB"))
args <- commandArgs(TRUE)
stopifnot(length(args) == 2L)
fixtures <- args[[1L]]
out <- args[[2L]]
dir.create(out, showWarnings = FALSE, recursive = TRUE)
old <- function(key) read.csv(file.path(fixtures, paste0("va-gamma-fit-one-", key, ".csv")))

# Regenerate the exact complete fixture before archival CSV rounding.
set.seed(17594L)
n <- 140L
p <- 5L
shape <- c(2.1, 6.0, 3.4, 7.5, 4.4)
eta <- outer(c(0.43, -0.45, 0.53, 0.37, -0.32), rnorm(n)) + c(0.25, 0.45, 0.05, -0.25, 0.35)
Y <- matrix(rgamma(n * p, rep(shape, n), rate = as.vector(shape / exp(eta))), p)
wide <- data.frame(unit = sprintf("u%03d", seq_len(n)), setNames(as.data.frame(t(Y)), paste0("r", seq_len(p))))
stored <- old("data")
stopifnot(identical(names(stored), names(wide)), identical(stored$unit, wide$unit),
          max(abs(as.matrix(stored[-1L]) - t(Y))) < 1e-12)
fit <- gllvmTMB(traits(r1, r2, r3, r4, r5) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
                wide, unit = "unit", family = Gamma(link = "log"),
                control = gllvmTMBcontrol(integration="va", se=FALSE, warn_runaway=FALSE), silent=TRUE)
stopifnot(inherits(fit,"gllvmTMB_va"), fit$status == "healthy", fit$eval_method == "gh",
          nobs(fit) == p*n)
obj <- fit$engine_result$objective
par <- fit$engine_result$best$par
nm <- names(par)
layout <- c(beta=p, theta_rr=p, log_phi_gamma=p, m=n, log_L_diag=n)
stopifnot(length(par) == sum(layout), all(vapply(names(layout), function(x) sum(nm == x), 0L) == layout))
original <- old("parameters")
stopifnot(identical(original$parameter, nm), max(abs(original$estimate - par)) < 1e-4)
point <- obj$fn(par)
stopifnot(abs(point + old("objective")$elbo) < 1e-8)

# Exercise the public pinned methods, including repeated selectors at a different alpha.
C <- vcov(fit)
ci95 <- confint(fit)
ci90 <- confint(fit, level=.90)
idx <- c(3L,1L,3L)
selected <- confint(fit, parm=rownames(C)[idx], level=.90)
selected_index <- confint(fit, parm=idx, level=.90)
for (result in list(C,ci95,ci90,selected)) {
  stopifnot(attr(result,"route") == "va_wald_profile_schur", identical(attr(result,"calibrated"),FALSE),
            attr(result,"uncertainty_basis") == "VA-Wald profiled Schur information")
}
# The selector retains both requested copies. Pinned confint subsets a data
# frame before conversion to a matrix, so R makes repeated row names unique.
expected_selected_names <- make.unique(rownames(C)[idx])
stopifnot(identical(rownames(C), colnames(C)), identical(rownames(ci95), rownames(C)),
          identical(rownames(ci90), rownames(C)), identical(selected, selected_index),
          identical(rownames(selected), expected_selected_names),
          identical(as.vector(selected), as.vector(ci90[idx, , drop=FALSE])),
          identical(as.vector(selected[1L, ]), as.vector(selected[3L, ])))
cat("Pinned selector labels:", paste(rownames(selected), collapse=", "), "\n")
for (entry in list(list(ci=ci95,level=.95),list(ci=ci90,level=.90))) {
  radius <- qnorm((1 + entry$level)/2) * sqrt(diag(C))
  stopifnot(max(abs(entry$ci - cbind(par[nm=="beta"]-radius, par[nm=="beta"]+radius))) < 1e-9)
}
# Export the full global covariance. Its beta block must match public vcov.
full <- gllvmTMB:::.va_r3_schur_fixed_covariance(obj,par,N=n,q=1L)
expected_globals <- nm[nm %in% c("beta","theta_rr","log_phi_gamma")]
stopifnot(full$status == "ok", identical(full$names,expected_globals),
          max(abs(C - full$covariance[full$names=="beta",full$names=="beta"])) < 1e-12)

precise <- function(x) {
  x <- as.matrix(x)
  matrix(sprintf("%.17g",x),nrow=nrow(x),ncol=ncol(x))
}
write_numeric <- function(x, file) write.table(precise(x), file.path(out,file),
                                             row.names=FALSE,col.names=FALSE,quote=FALSE,sep="\t")
write_numeric(Y,"response.tsv")
write_numeric(point,"objective.tsv")
write_numeric(C,"vcov.tsv")
write_numeric(ci95,"interval95.tsv")
write_numeric(ci90,"interval90.tsv")
write_numeric(selected,"selected90.tsv")
write_numeric(full$covariance,"global-covariance.tsv")
writeLines(rownames(C),file.path(out,"beta-labels.txt"))
writeLines(rownames(selected),file.path(out,"selected90-labels.txt"))
writeLines(full$names,file.path(out,"global-parameter-order.txt"))
write.table(data.frame(name=nm,value=sprintf("%.17g",par)),file.path(out,"parameters.tsv"),
            row.names=FALSE,col.names=FALSE,quote=FALSE,sep="\t")
cat("Pinned public Gamma VA-Wald admitted,",p*n,"measurements and",length(full$names),
    "profiled global coordinates including",sum(full$names=="log_phi_gamma"),"log shapes\n")
