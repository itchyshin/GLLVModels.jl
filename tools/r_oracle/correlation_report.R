library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
preferred <- "responses" %in% getNamespaceExports("gllvmTMB")
emit <- function(x, path) {
  write.table(x, path, sep = "\t", row.names = FALSE, quote = FALSE, na = "NA")
}
record <- function(fit, tag, tiers) {
  stopifnot(fit$opt$convergence == 0L)
  d <- file.path(out, tag)
  dir.create(d, recursive = TRUE, showWarnings = FALSE)
  for (tier in tiers) {
    for (entries in c("unique", "all", "offdiag")) {
      rows <- extract_correlations(fit, tier = tier, entries = entries, link_residual = "none")
      emit(rows, file.path(d, paste0(tier, "-", entries, ".tsv")))
    }
    for (method in c("fisher-z", "wald")) for (n_eff in list(NULL, 17L)) {
      key <- if (is.null(n_eff)) "default" else "override"
      rows <- extract_correlations(fit, tier = tier, method = method, level = .9,
                                   entries = "all", n_eff = n_eff, link_residual = "none")
      emit(rows, file.path(d, paste0(tier, "-", method, "-", key, ".tsv")))
    }
  }
  pair <- extract_correlations(fit, tier = rev(tiers), pair = c(3L, 1L), link_residual = "none")
  emit(pair, file.path(d, "pair.tsv"))
  total <- extract_correlations(fit, tier = "all", entries = "all", link_residual = "none")
  emit(total, file.path(d, "all-tiers.tsv"))
  emit(data.frame(loglik = as.numeric(logLik(fit)), n_unit = fit$n_sites, n_obs = fit$n_site_species),
       file.path(d, "fit.tsv"))
  bad <- tryCatch(extract_correlations(fit, pair = c(1L, 1L)), error = identity)
  profile <- tryCatch(extract_correlations(fit, method = "profile"), error = identity)
  stopifnot(inherits(bad, "gllvmTMB_correlation_invalid_pair"),
            inherits(profile, "gllvmTMB_nonlinear_profile_withdrawn"))
  cat(tag, "tiers", paste(tiers, collapse = ","), "\n")
}

wide <- read.csv(args[[2L]])
fit_wide <- if (preferred) {
  gllvmTMB(responses(a,b,c,d) ~ 1 + latent(1 | id,d=1,unique=TRUE), wide, unit="id")
} else {
  gllvmTMB(traits(a,b,c,d) ~ 1 + latent(1 | id,d=1,unique=TRUE), wide, unit="id")
}
record(fit_wide, "wide", "unit")
stopifnot(inherits(tryCatch(extract_correlations(fit_wide,tier="unit_obs"),error=identity),"error"))

set.seed(11)
n <- 36L
d <- expand.grid(rep=1:2,response=c("a","b","c"),rec=1:4,site=seq_len(n))
d$site_rec <- paste(d$site,d$rec,sep="_")
response <- match(d$response,c("a","b","c"))
B <- matrix(rnorm(n*3,sd=sqrt(.6)),n,3) + outer(rnorm(n),c(.65,.35,-.42))
records <- unique(d$site_rec)
W <- matrix(rnorm(length(records)*3,sd=sqrt(.4)),length(records),3) +
  outer(rnorm(length(records)),c(.64,-.48,.51))
d$value <- B[cbind(d$site,response)] + W[cbind(match(d$site_rec,records),response)] + rnorm(nrow(d))
fit_grouped <- if (preferred) {
  gllvmTMB(value ~ 0 + response + dep(0 + response | site) + dep(0 + response | site_rec),
           data=d,response="response",unit="site",unit_obs="site_rec")
} else {
  gllvmTMB(value ~ 0 + response + dep(0 + response | site) + dep(0 + response | site_rec),
           data=d,trait="response",unit="site",unit_obs="site_rec")
}
record(fit_grouped, "grouped", c("unit", "unit_obs"))
d <- d[order(d$site,d$rec,d$rep,d$response),]
writeLines(sprintf("%d\t%d\t%d\t%s\t%.17g",d$site,d$rec,d$rep,d$response,d$value),
           file.path(out,"grouped","data.tsv"))

wide <- read.csv(args[[3L]])
long <- do.call(rbind,lapply(c("a","b","c"),function(label) {
  data.frame(id=wide$id,response=label,value=wide[[label]])
}))
fit_long <- if (preferred) {
  gllvmTMB(value ~ 0 + response + latent(0+response|id,d=1,unique=FALSE),long,
           unit="id",response="response")
} else {
  gllvmTMB(value ~ 0 + response + latent(0+response|id,d=1,unique=FALSE),long,
           unit="id",trait="response")
}
record(fit_long, "long", "unit")
