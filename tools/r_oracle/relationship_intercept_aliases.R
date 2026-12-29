# Rscript --vanilla relationship_intercept_aliases.R responses.csv tree.newick out [--legacy]
library(gllvmTMB)
args <- commandArgs(TRUE)
wide <- read.csv(args[1])
tree <- ape::read.tree(args[2])
out <- args[3]
dir.create(out, showWarnings = FALSE, recursive = TRUE)
modern <- "responses" %in% getNamespaceExports("gllvmTMB") && !("--legacy" %in% args)
helper <- if (modern) "responses" else "traits"
label <- if (modern) "response" else "trait"
long <- data.frame(unit = rep(wide$unit, each = 4L),
                   cluster = rep(wide$cluster, each = 4L),
                   role = rep(letters[1:4], times = nrow(wide)),
                   x = rep(wide$x, each = 4L),
                   value = as.vector(t(as.matrix(wide[, letters[1:4]]))))
names(long)[3L] <- label
levels <- sort(unique(wide$cluster))
A <- ape::vcv(tree, corr = TRUE)[levels, levels]
control <- gllvmTMBcontrol(se = FALSE, optArgs = list(control = list(
  rel.tol = 1e-12, sing.tol = 1e-12, x.tol = 1e-12, eval.max = 4000L, iter.max = 3000L)))

fit_one <- function(term, layout) {
  lhs <- if (layout == "wide") sprintf("%s(a,b,c,d) ~ 1+shared(x)", helper) else
    sprintf("value ~ 0+%s+x", label)
  formula <- as.formula(paste(lhs, "+", term), env = parent.frame())
  call <- list(formula, if (layout == "wide") wide else long,
               unit = "unit", cluster = "cluster", control = control, silent = TRUE)
  if (layout == "long") call[[label]] <- label
  messages <- character()
  fit <- withCallingHandlers(do.call(gllvmTMB, call), warning = function(w) {
    messages <<- c(messages, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  list(fit = fit, messages = messages)
}

covariance <- function(fit, shared) {
  if (shared) {
    # The pinned scalar fit stores this variance even when extract_Omega refuses the tier.
    error <- tryCatch(extract_Omega(fit, tiers = "phy", link_residual = "none"),
                      error = conditionMessage)
    stopifnot(is.character(error), grepl("nothing to extract", error, fixed = TRUE),
              length(fit$report$lam_phy) == 1L, is.finite(fit$report$lam_phy))
    return(diag(as.numeric(fit$report$lam_phy), 4L))
  }
  extract_Omega(fit, tiers = "phy", link_residual = "none")$Omega
}

for (family in c("phylo", "animal")) for (mode in c("scalar", "unique")) {
  marker <- paste(family, mode, sep = "_")
  provider <- if (family == "phylo") "tree=tree" else "A=A"
  shared <- mode == "scalar"
  for (layout in c("wide", "long")) {
    bar <- if (layout == "wide") "1|cluster" else sprintf("0+%s|cluster", label)
    legacy <- fit_one(sprintf("%s(cluster,%s)", marker, provider), layout)
    current <- fit_one(sprintf("%s_indep(%s,%s,common=%s)", family, bar, provider, if (shared) "TRUE" else "FALSE"), layout)
    first <- legacy$fit
    second <- current$fit
    V <- covariance(first, shared)
    stopifnot(nobs(first) == nobs(second), nobs(first) == 256L,
              max(abs(V - covariance(second, shared))) < 1e-12,
              abs(as.numeric(logLik(first)) - as.numeric(logLik(second))) < 1e-12,
              max(abs(fitted(first) - fitted(second))) < 1e-12,
              !any(grepl("compatibility syntax", current$messages, fixed = TRUE)))
    if (layout == "wide")
      stopifnot(any(grepl(paste0(marker, "()"), legacy$messages, fixed = TRUE)))
    name <- file.path(out, paste(marker, layout, sep = "-"))
    write.table(V, paste0(name, "-covariance.tsv"), sep = "\t", row.names = FALSE, col.names = FALSE)
    write.table(c(nobs(first), as.numeric(logLik(first)), gllvmTMB:::.gllvmTMB_b_fix_values(first)),
                paste0(name, "-fit.tsv"), sep = "\t", row.names = FALSE, col.names = FALSE)
    write.table(fitted(first), paste0(name, "-means.tsv"), sep = "\t", row.names = FALSE, col.names = FALSE)
  }
}
cat("Eight legacy/current fitted comparisons and four scalar extractor refusals passed.\n")
