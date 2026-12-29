# Rscript --vanilla phylo_tree_formula.R responses.csv tree.newick out [--legacy]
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
ctl <- gllvmTMBcontrol(se = FALSE, optArgs = list(control = list(
  rel.tol = 1e-12, sing.tol = 1e-12, x.tol = 1e-12, eval.max = 4000L, iter.max = 3000L)))

fit_one <- function(layout, marker, source, data = NULL) {
  if (layout == "wide") {
    text <- sprintf("%s(a,b,c,d) ~ 1+shared(x)+%s(1|cluster,%s)", helper, marker, source)
    data <- if (is.null(data)) wide else data
  } else {
    text <- sprintf("value ~ 0+%s+x+%s(0+%s|cluster,%s)", label, marker, label, source)
    data <- if (is.null(data)) long else data
  }
  formula <- as.formula(text, env = parent.frame())
  spec <- list(formula, data, unit = "unit", cluster = "cluster", control = ctl, silent = TRUE)
  if (layout == "long") spec[[label]] <- label
  suppressWarnings(suppressMessages(do.call(gllvmTMB, spec)))
}

labels <- sort(unique(wide$cluster))
tiled <- ape::vcv.phylo(tree)[labels, labels]
normalized <- cov2cor(tiled)
competing <- diag(length(labels))
dimnames(competing) <- list(labels, labels)
writeLines(ape::write.tree(tree), file.path(out, "tree.newick"))

scenarios <- c(full = "tree=tree", attenuated = "tree=tree,rho=.55",
               precedence = "tree=tree,vcv=competing",
               common = "tree=tree,rho=.55,common=TRUE",
               common_precedence = "tree=tree,vcv=competing,rho=.55,common=TRUE")
for (marker in c("phylo_indep", "phylo_dep")) {
  for (setting in names(scenarios)) {
    common <- startsWith(setting, "common")
    if (common && marker == "phylo_dep") next
    for (layout in c("wide", "long")) {
      f <- fit_one(layout, marker, scenarios[[setting]])
      stopifnot(f$opt$convergence == 0L)
      td <- f$tmb_data
      rho <- if (setting == "attenuated" || common) .55 else 1
      baseline <- if (setting == "common_precedence") competing else normalized
      if (common) baseline <- baseline + diag(1e-8, length(labels))
      expected <- rho * baseline + (1 - rho) * diag(diag(baseline))
      if (common) {
        actual <- solve(as.matrix(td$Cphy_inv))
      } else {
        precision <- as.matrix(td$Ainv_phy_rr)
        raw <- solve(precision)[labels, labels]
        stopifnot(max(abs(raw - tiled / 2.9)) < 1e-12,
                  "unmeasured" %in% rownames(precision), nrow(precision) == 27L)
        actual <- rho * raw + (1 - rho) * diag(diag(raw))
      }
      stopifnot(max(abs(actual[labels, labels] - expected)) < 1e-12)
      covariance <- suppressMessages(extract_Sigma(f, level = "phy", link_residual = "none"))$Sigma
      path <- function(report) file.path(out, paste(marker, setting, layout, paste0(report, ".csv"), sep = "-"))
      write.csv(actual[labels, labels], path("kernel"), row.names = FALSE)
      write.csv(covariance, path("response-covariance"), row.names = FALSE)
      write.csv(data.frame(coef = gllvmTMB:::.gllvmTMB_b_fix_values(f)), path("coef"), row.names = FALSE)
      write.csv(data.frame(loglik = as.numeric(logLik(f)), nobs = nobs(f), sigma = f$report$sigma_eps[[1L]]),
                path("fit"), row.names = FALSE)
    }
  }
}
nonultrametric <- tree
nonultrametric$edge.length[1L] <- nonultrametric$edge.length[1L] + .25
missing_tip <- ape::drop.tip(tree, labels[1L])
for (marker in c("phylo_indep", "phylo_dep")) {
  bad_height <- tryCatch(fit_one("long", marker, "tree=nonultrametric"), error = identity)
  bad_tip <- tryCatch(fit_one("wide", marker, "tree=missing_tip"), error = identity)
  conflicting <- tryCatch(fit_one("long", marker, "tree=tree,vcv=competing,A=competing"), error = identity)
  stopifnot(inherits(bad_height, "error"), grepl("ultrametric", conditionMessage(bad_height)),
            inherits(bad_tip, "error"), grepl(labels[1L], conditionMessage(bad_tip), fixed = TRUE),
            inherits(conflicting, "error"), grepl("both", conditionMessage(conflicting)))
}
cat("16 tree fits and six refusal cases passed.\n")
