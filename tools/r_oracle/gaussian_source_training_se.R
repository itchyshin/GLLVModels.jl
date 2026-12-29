# Rscript --vanilla gaussian_source_prediction.R responses.csv tree.newick out [--legacy]
library(gllvmTMB)
args <- commandArgs(TRUE)
wide <- read.csv(args[1])
tree <- ape::read.tree(args[2])
out <- args[3]
dir.create(out, showWarnings = FALSE, recursive = TRUE)

modern <- "responses" %in% getNamespaceExports("gllvmTMB") && !("--legacy" %in% args)
label <- if (modern) "response" else "trait"
helper <- if (modern) "responses" else "traits"
long <- data.frame(unit = rep(wide$unit, each = 4L), cluster = rep(wide$cluster, each = 4L),
                   x = rep(wide$x, each = 4L), label = rep(letters[1:4], times = nrow(wide)),
                   value = as.vector(t(as.matrix(wide[, letters[1:4]]))))
names(long)[4L] <- label
ctl <- gllvmTMBcontrol(se = TRUE, optArgs = list(control = list(
  rel.tol = 1e-12, sing.tol = 1e-12, x.tol = 1e-12, eval.max = 4000L, iter.max = 3000L)))

fit_one <- function(layout, marker, source, data = NULL, with_factor = FALSE) {
  term <- if (endsWith(marker,"_latent")) "cluster" else if (layout == "wide") "1|cluster" else
    sprintf("0+%s|cluster",label)
  if (layout == "wide") {
    factors <- if (with_factor) "+shared(habitat)" else ""
    text <- sprintf("%s(a,b,c,d) ~ 1+shared(x)%s+%s(%s,%s)", helper, factors, marker, term, source)
    data <- if (is.null(data)) wide else data
  } else {
    factors <- if (with_factor) "+habitat" else ""
    text <- sprintf("value ~ 0+%s+x%s+%s(%s,%s)", label, factors, marker, term, source)
    data <- if (is.null(data)) long else data
  }
  formula <- as.formula(text, env = parent.frame())
  spec <- list(formula, data, unit = "unit", cluster = "cluster", control = ctl, silent = TRUE)
  if (layout == "long") spec[[label]] <- label
  suppressWarnings(suppressMessages(do.call(gllvmTMB, spec)))
}



labels <- sort(unique(wide$cluster))
A <- ape::vcv.phylo(tree,corr=TRUE)[labels,labels]
sources <- c(phylo_indep="tree=tree,rho=.55",phylo_dep="tree=tree,rho=.55",
             phylo_latent="tree=tree,d=1,unique=TRUE,rho=.55",animal_dep="A=A,rho=.55")
for (marker in names(sources)) for (layout in c("wide", "long")) {
  fit <- fit_one(layout, marker, sources[[marker]])
  stopifnot(fit$opt$convergence == 0L, isTRUE(fit$sd_report$pdHess))
  X <- fit$X_fix
  idx <- which(names(fit$sd_report$par.fixed) == "b_fix")
  stopifnot(length(idx) == ncol(X))
  C <- fit$sd_report$cov.fixed[idx, idx, drop = FALSE]
  expected <- sqrt(rowSums((X %*% C) * X))
  prediction <- predict(fit, se.fit = TRUE)
  point <- predict(fit)
  fixed <- predict(fit, se.fit = TRUE, type = "response", re_form = ~0)
  stopifnot(identical(point$est, prediction$est),
            max(abs(prediction$se.fit - expected)) < 2e-12,
            identical(prediction$se.fit, fixed$se.fit),
            identical(prediction$unit, fit$data$unit))
  newdata <- fit$data[1L, , drop = FALSE]
  refusal <- tryCatch(predict(fit, se.fit = TRUE, newdata = newdata), error = identity)
  stopifnot(inherits(refusal, "gllvmTMB_predict_se_newdata_unsupported"))
  stem <- file.path(out, paste(marker, layout, sep = "-"))
  write.csv(data.frame(unit = prediction$unit, response = prediction[[fit$trait_col]],
                       conditional = prediction$est, fixed = fixed$est, se = prediction$se.fit),
            paste0(stem, "-prediction.csv"), row.names = FALSE)
  write.csv(C, paste0(stem, "-cov.csv"), row.names = FALSE)
  cat(marker, layout, nrow(X), ncol(X), "SE range", range(prediction$se.fit), "\n")
}
