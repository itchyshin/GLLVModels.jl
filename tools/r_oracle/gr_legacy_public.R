suppressPackageStartupMessages(library(gllvmTMB))
args <- commandArgs(TRUE)
wide <- read.csv(args[1L])
responses <- letters[1:4]
V <- as.matrix(read.csv(args[2L], check.names=FALSE))
rownames(V) <- colnames(V)
order <- rev(seq_len(nrow(V)))
V <- V[order, order]
Vtop <- .35 * V + .65 * diag(nrow(V))
dimnames(Vtop) <- dimnames(V)
long <- data.frame(unit=rep(wide$unit, each=4L), cluster=rep(wide$cluster, each=4L),
                   x=rep(wide$x, each=4L), trait=rep(responses, nrow(wide)),
                   value=as.vector(t(as.matrix(wide[, responses]))))
control <- gllvmTMBcontrol(se=FALSE, optArgs=list(control=list(
  rel.tol=1e-12, sing.tol=1e-12, x.tol=1e-12, eval.max=4000L, iter.max=3000L)))

fit_model <- function(layout, term, global=NULL) {
  data <- if (layout=="long") long else wide
  main <- if (layout=="long") "value ~ 0 + trait + x" else "traits(a,b,c,d) ~ 1 + shared(x)"
  formula <- as.formula(paste(main, term, sep=" + "), env=parent.frame())
  spec <- list(formula, data, unit="unit", cluster="cluster", control=control, silent=FALSE)
  if (layout=="long") spec$trait <- "trait"
  if (!is.null(global)) spec$phylo_vcv <- global
  warnings <- messages <- character()
  invisible(capture.output(fit <- tryCatch(withCallingHandlers(do.call(gllvmTMB, spec),
    warning=function(w) { warnings <<- c(warnings, conditionMessage(w)); invokeRestart("muffleWarning") },
    message=function(m) { messages <<- c(messages, conditionMessage(m)); invokeRestart("muffleMessage") }),
    error=identity)))
  list(fit=fit, warnings=warnings, messages=messages)
}

assert_contains <- function(actual, expected) {
  stopifnot(any(grepl(expected, actual, fixed=TRUE)))
}

read_fit <- function(out, provider) {
  stopifnot(!inherits(out$fit, "error"), length(out$warnings)==0L)
  fit <- out$fit
  kernel <- solve(as.matrix(fit$tmb_data$Cphy_inv))
  levels <- rownames(kernel)
  stopifnot(isTRUE(fit$use$propto), nobs(fit)==256L, fit$opt$convergence==0L,
            setequal(levels, rownames(provider)), identical(levels, colnames(kernel)),
            max(abs(kernel - provider[levels, levels] - 1e-8*diag(nrow(provider)))) < 1e-12)
  sigma_report <- tryCatch(suppressMessages(extract_Sigma(fit, level="phy", link_residual="none")),
                           error=identity)
  stopifnot(inherits(sigma_report, "error"))
  assert_contains(conditionMessage(sigma_report), 'nothing to extract at level "phy"')
  # The pinned simulator's propto branch uses lam_phy * inv(Cphy_inv) for each response.
  list(ll=as.numeric(logLik(fit)), nobs=nobs(fit), sigma=fit$report$sigma_eps[[1L]],
       lam_phy=as.numeric(fit$report$lam_phy), beta=gllvmTMB:::.gllvmTMB_b_fix_values(fit),
       levels=levels, kernel=kernel)
}

write_reference <- function(result, name) {
  formats <- function(x) sprintf("%.17g", x)
  stat <- c(ll=result$ll, nobs=result$nobs, sigma=result$sigma, lam_phy=result$lam_phy)
  file <- function(suffix) file.path(args[3L], paste0(name, "-", suffix, ".tsv"))
  writeLines(c(paste(names(stat), collapse="\t"), paste(formats(stat), collapse="\t")), file("stats"))
  writeLines(c("beta", formats(result$beta)), file("beta"))
  matrix_rows <- vapply(seq_along(result$levels), function(i)
    paste(c(result$levels[i], formats(result$kernel[i, ])), collapse="\t"), "")
  writeLines(c(paste(c("group", result$levels), collapse="\t"), matrix_rows), file("kernel"))
}

stopifnot(nrow(wide)==64L, nrow(long)==256L, !anyNA(long$value), nrow(V)==16L)
cat("Pinned R package:", find.package("gllvmTMB"), "\n")
term <- fit_model("long", "gr(cluster, cov=V)")
stopifnot(length(term$messages)==1L)
assert_contains(term$messages, 'Formula keyword `gr()` is a deprecated alias')
assert_contains(term$messages, 'use `phylo_indep()`')
cat("Legacy term message:", term$messages, "\n")

conflict <- fit_model("long", "gr(cluster, cov=V)", Vtop)
stopifnot(inherits(conflict$fit, "error"), length(conflict$warnings)==0L)
assert_contains(conflict$messages, '`phylo_vcv = ...` as a global argument to `gllvmTMB()` is deprecated')
assert_contains(conditionMessage(conflict$fit), '`vcv =` inside a phylo keyword disagrees with the global `phylo_vcv`')
cat("Mismatched providers:", conditionMessage(conflict$fit), "\n")

for (provider in list(NULL,Vtop)) {
  wide_legacy <- fit_model("wide", "gr(cluster, cov=V)", provider)
  stopifnot(inherits(wide_legacy$fit, "error"), length(wide_legacy$warnings)==1L)
  assert_contains(wide_legacy$warnings, "Unused optional grouping argument(s): cluster.")
  assert_contains(conditionMessage(wide_legacy$fit), 'could not find function "propto"')
  cat("Wide legacy refusal, global supplied =", !is.null(provider), ":",
      conditionMessage(wide_legacy$fit), "\n")
}

global <- fit_model("long", "gr(cluster)", Vtop)
both_equal <- fit_model("long", "gr(cluster, cov=V)", V)
references <- list(term=read_fit(term,V), global=read_fit(global,Vtop))
stopifnot(identical(read_fit(both_equal,V), references$term),
          abs(references$term$ll-references$global$ll)>1)
for (name in names(references)) {
  provider <- if (name=="term") V else Vtop
  variable <- if (name=="term") "V" else "Vtop"
  for (layout in c("long","wide")) {
    bar <- if (layout=="long") "0+trait|cluster" else "1|cluster"
    modern <- fit_model(layout, sprintf("phylo_indep(%s, common=TRUE, vcv=%s)", bar, variable))
    stopifnot(length(modern$messages)==0L)
    check <- all.equal(references[[name]], read_fit(modern,provider), tolerance=1e-13)
    stopifnot(isTRUE(check))
  }
  result <- references[[name]]
  write_reference(result, name)
  cat(sprintf("%s: nobs=%d logLik=%.17g sigma=%.17g lam_phy=%.17g\n",
              name, result$nobs, result$ll, result$sigma, result$lam_phy))
}
cat("Passed legacy messages, covariance placement, matching providers, and refusal controls.\n")
