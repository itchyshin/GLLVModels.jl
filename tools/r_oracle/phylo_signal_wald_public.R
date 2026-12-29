library(gllvmTMB)
opts <- commandArgs(TRUE)
out <- opts[1L]
renamed <- "responses" %in% getNamespaceExports("gllvmTMB") && "--responses" %in% opts
axis <- if (renamed) "response" else "trait"
ctl <- gllvmTMBcontrol(optArgs=list(control=list(rel.tol=1e-12, x.tol=1e-12,
                     eval.max=4000L, iter.max=2500L)))
dir.create(out, showWarnings=FALSE, recursive=TRUE)
{
  seed <- 314L
  set.seed(seed)
  labels <- c("second", "first")
  groups <- sprintf("g%02d",1:25)
  n <- length(groups)
  K <- .86^abs(outer(seq_len(n),seq_len(n),"-"))
  dimnames(K) <- list(groups,groups)
  d <- expand.grid(label=factor(labels, levels=labels),
                   cluster=factor(groups, levels=groups), visit=1:2)
  names(d)[1L] <- axis
  d$unit <- paste0(d$cluster,"-",d$visit)
  fixed <- c(-.3,.55)
  phy <- c(.9,1.0) * (matrix(rnorm(2L*n),2) %*% chol(K))
  ordinary <- c(.65,.45) * matrix(rnorm(2L*n),2)
  d$value <- (fixed + phy + ordinary)[cbind(as.integer(d[[axis]]),as.integer(d$cluster))] +
    rnorm(nrow(d),sd=.3)
  form <- as.formula(sprintf("value ~ 0 + %s + phylo_indep(0 + %s | cluster, vcv=K) + indep(0 + %s | cluster)",axis,axis,axis))
  args <- list(form, d, unit="unit", cluster="cluster", control=ctl, silent=TRUE)
  args[[axis]] <- axis
  fit <- suppressWarnings(suppressMessages(do.call(gllvmTMB,args)))
  signal <- suppressMessages(extract_phylo_signal(fit))
  ci <- suppressMessages(profile_ci_phylo_signal(fit, trait_idx=c(2L,1L,2L), level=.90))
  cat(seed,fit$opt$convergence, fit$sd_report$pdHess, as.numeric(logLik(fit)), "\n")
  print(ci)
  stopifnot(fit$opt$convergence == 0L, isTRUE(fit$sd_report$pdHess),
            all(signal$H2 > .08 & signal$H2 < .92),
            all(ci$method == "wald(numeric)"), !isTRUE(fit$use$phylo_diag))
  empty <- suppressMessages(profile_ci_phylo_signal(fit, trait_idx=integer()))
  stopifnot(is.null(empty))
  helper <- if (renamed) "responses" else "traits"
  wide <- reshape(d, idvar=c("cluster","visit","unit"), timevar=axis, direction="wide")
  names(wide) <- sub("^value\\.", "", names(wide))
  wide_formula <- as.formula(paste0(helper, "(second, first) ~ 1 + ",
                      "indep(1 | cluster) + phylo_indep(1 | cluster, vcv=K)"))
  wide_fit <- suppressWarnings(suppressMessages(gllvmTMB(wide_formula, wide,
              unit="unit", cluster="cluster", control=ctl, silent=TRUE)))
  wide_bounds <- suppressMessages(profile_ci_phylo_signal(wide_fit, level=.9))
  wide_points <- suppressMessages(extract_phylo_signal(wide_fit))
  stopifnot(wide_fit$opt$convergence == 0L, isTRUE(wide_fit$sd_report$pdHess),
            abs(as.numeric(logLik(wide_fit)-logLik(fit))) < 1e-8)
  verify <- match(signal$trait, wide_points$trait)
  stopifnot(max(abs(signal$H2 - wide_points$H2[verify]))<2e-5)
  options(digits=17)
  d$cluster <- as.character(d$cluster)
  write.table(d[,c(axis,"cluster","visit","unit","value")], file.path(out,"data.tsv"),
              sep="\t",row.names=FALSE,col.names=FALSE)
  write.table(K,file.path(out,"kernel.tsv"),sep="\t",row.names=FALSE,col.names=FALSE)
  write.table(ci,file.path(out,"interval.tsv"),sep="\t",row.names=FALSE)
  write.table(suppressMessages(profile_ci_phylo_signal(fit)),file.path(out,"default.tsv"),sep="\t",row.names=FALSE)
  write.table(signal,file.path(out,"signal.tsv"),sep="\t",row.names=FALSE)
  writeLines(format(as.numeric(logLik(fit)),digits=17),file.path(out,"loglik.txt"))
  write.table(wide[,c("cluster","unit","second","first")],file.path(out,"wide.tsv"),
              sep="\t",row.names=FALSE,col.names=FALSE)
  write.table(wide_bounds,file.path(out,"wide-bounds.tsv"),sep="\t",row.names=FALSE)
  alias <- suppressMessages(extract_phylo_signal(fit, ci=TRUE, method="wald", conf_level=.9))
  stopifnot(all(alias$H2_method == "wald(numeric)"))
  write.table(alias,file.path(out,"extractor.tsv"),sep="\t",row.names=FALSE)
}
stopifnot(file.exists(file.path(out,"interval.tsv")))
