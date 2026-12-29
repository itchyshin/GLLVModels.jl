suppressPackageStartupMessages(library(gllvmTMB))
args <- commandArgs(TRUE)
stopifnot(length(args) == 3L,
          identical(packageVersion("gllvmTMB"), package_version("0.9.3")))

wide <- read.csv(args[1L])
tree <- ape::read.tree(args[2L])
long <- data.frame(unit=rep(wide$unit, each=4L), cluster=rep(wide$cluster, each=4L),
                   x=rep(wide$x, each=4L), trait=rep(letters[1:4], nrow(wide)),
                   value=as.vector(t(as.matrix(wide[, letters[1:4]]))))
ctl <- gllvmTMBcontrol(se=FALSE, optArgs=list(control=list(
  rel.tol=1e-12, sing.tol=1e-12, x.tol=1e-12, eval.max=4000L, iter.max=3000L)))
fit_one <- function(layout, old, silent) {
  warnings <- messages <- character()
  lhs_rhs <- if (layout == 'long') 'value ~ 0+trait+x' else 'traits(a,b,c,d) ~ 1+shared(x)'
  term <- if (old) 'phylo_rr(cluster)' else 'phylo_latent(cluster,tree=tree)'
  formula <- as.formula(paste(lhs_rhs, term, sep='+'), env=parent.frame())
  spec <- list(formula, if (layout == 'long') long else wide,
               unit='unit', cluster='cluster', control=ctl, silent=silent)
  if (layout == 'long') spec$trait <- 'trait'
  if (old) spec$phylo_tree <- tree
  invisible(capture.output(fit <- withCallingHandlers(do.call(gllvmTMB, spec),
    warning=function(w) { warnings <<- c(warnings, conditionMessage(w)); invokeRestart('muffleWarning') },
    message=function(m) { messages <<- c(messages, conditionMessage(m)); invokeRestart('muffleMessage') })))
  sigma <- suppressMessages(extract_Sigma(fit,level='phy',link_residual='none'))$Sigma
  list(ll=as.numeric(logLik(fit)), n=nobs(fit), eps=fit$report$sigma_eps[[1L]],
       cov=sigma, beta=gllvmTMB:::.gllvmTMB_b_fix_values(fit),
       status=fit$opt$convergence, warnings=warnings, messages=messages)
}
cat('R package directory:', find.package('gllvmTMB'), '\n')
for (layout in c('long','wide')) {
  old <- fit_one(layout, TRUE, FALSE)
  modern <- fit_one(layout, FALSE, TRUE)
  stopifnot(length(old$warnings) == 0L, length(modern$warnings) == 0L,
            length(modern$messages) == 0L)
  if (layout == 'long') {
    stopifnot(length(old$messages) == 2L,
              any(grepl('Formula keyword `phylo_rr()', old$messages, fixed=TRUE)),
              any(grepl('`phylo_tree = ...` as a global argument', old$messages, fixed=TRUE)))
  } else {
    stopifnot(length(old$messages) == 0L)
  }
  prefix <- file.path(args[3L], paste0('phylo_latent-default-', layout))
  ref <- read.csv(paste0(prefix,'-fit.csv'))
  ref_cov <- read.csv(paste0(prefix,'-covariance.csv'), check.names=FALSE)
  ref_beta <- read.csv(paste0(prefix,'-coef.csv'))[[1L]]
  fields <- c('ll','n','eps','cov','beta','status')
  deltas <- vapply(fields, function(k) max(abs(old[[k]]-modern[[k]])), 0.0)
  ref_deltas <- c(ll=abs(modern$ll-ref$loglik), eps=abs(modern$eps-ref$sigma),
                  cov=max(abs(modern$cov-as.matrix(ref_cov))), beta=max(abs(modern$beta-ref_beta)))
  stopifnot(all(deltas < 1e-12), modern$status == 0, modern$n == ref$nobs,
            identical(colnames(modern$cov),names(ref_cov)), all(ref_deltas < 1e-10))
  cat(sprintf('%s: nobs=%d, logLik=%.17g, residual SD=%.17g\n', layout, modern$n, modern$ll, modern$eps))
  print(deltas, digits=17)
  print(ref_deltas, digits=17)
  for (kind in c('warnings','messages')) {
    cat(sprintf('legacy %s (%d): %s\n',kind,length(old[[kind]]),paste(old[[kind]],collapse=' | ')))
    cat(sprintf('modern %s (%d): %s\n',kind,length(modern[[kind]]),paste(modern[[kind]],collapse=' | ')))
  }
}
