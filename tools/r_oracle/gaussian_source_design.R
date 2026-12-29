# Rscript --vanilla gaussian_source_design.R responses.csv tree.newick out [--legacy]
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
long <- long[rev(seq_len(nrow(long))), , drop = FALSE]
long$habitat <- factor(rep(c("edge", "core", "open"), each = 4L, length.out = nrow(long)),
                       levels = c("open", "edge", "core"))
contrasts(long$habitat) <- contr.sum(3L)
control <- gllvmTMBcontrol(se = FALSE, optArgs = list(control = list(
  rel.tol = 1e-12, sing.tol = 1e-12, x.tol = 1e-12, eval.max = 4000L, iter.max = 3000L)))

for (layout in c("wide", "long")) {
  formula <- if (layout == "wide") {
    sprintf("%s(a,b,c,d) ~ 1+shared(x)+phylo_dep(1|cluster,tree=tree,rho=.55)", helper)
  } else {
    sprintf("value ~ 0+%s+x+habitat+phylo_dep(0+%s|cluster,tree=tree,rho=.55)", label, label)
  }
  call <- list(as.formula(formula), if (layout == "wide") wide else long,
               unit = "unit", cluster = "cluster", control = control, silent = TRUE)
  if (layout == "long") call[[label]] <- label
  fit <- suppressMessages(do.call(gllvmTMB, call))
  frame <- model.frame(fit)
  design <- model.matrix(fit)
  stopifnot(nrow(frame) == nrow(design), nrow(design) == 256L, nrow(frame) == nobs(fit),
            df.residual(fit) == if (layout == "wide") 240L else 238L,
            max(abs(drop(design %*% gllvmTMB:::.gllvmTMB_b_fix_values(fit)) -
                    predict(fit, re_form = ~0)$est)) < 1e-12)
  old <- options(contrasts = c("contr.helmert", "contr.poly"))
  stopifnot(identical(design, model.matrix(fit)))
  options(old)
  if (layout == "wide") {
    stopifnot(identical(names(frame), c(".y_wide_", "trait", "x")))
  } else {
    stopifnot(identical(names(frame), c("value", label, "x", "habitat")),
              identical(as.character(frame[[label]]), as.character(long[[label]])),
              identical(frame$x, long$x),
              identical(as.character(frame$habitat), as.character(long$habitat)))
  }
  names(frame)[1:2] <- c("value", "response")
  write.csv(frame, file.path(out, paste0(layout, "-frame.csv")), row.names = FALSE)
  write.table(design, file.path(out, paste0(layout, "-matrix.tsv")), sep = "\t",
              row.names = FALSE, col.names = FALSE)
  writeLines(as.character(df.residual(fit)), file.path(out, paste0(layout, "-df.txt")))
}
cat("Two fitted designs, saved contrasts and matching residual counts passed.\n")
