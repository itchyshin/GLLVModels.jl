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
ctl <- gllvmTMBcontrol(se = FALSE, optArgs = list(control = list(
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
  stopifnot(fit$opt$convergence == 0L)
  point <- predict(fit)
  scaled <- (fit$tmb_data$y - point$est) / fit$report$sigma_eps[[1L]]
  set.seed(9182L)
  stream <- .Random.seed
  normal <- diagnostic_table(residuals(fit, seed = 200L))
  picked <- diagnostic_table(residuals(fit, type = "ran", scale = "uni",
                                       trait = c("d", "b", "d"), seed = 200L))
  keep <- normal$trait %in% c("b", "d")
  stopifnot(identical(stream, .Random.seed),
            identical(normal$.row, seq_along(scaled)),
            identical(as.character(normal$trait), as.character(point[[fit$trait_col]])),
            max(abs(normal$residual - scaled)) < 2e-12,
            max(abs(normal$cdf_lower - pnorm(scaled))) < 2e-12,
            identical(normal$cdf_lower, normal$cdf_upper),
            identical(picked$.row, normal$.row[keep]),
            identical(picked$residual, normal$u[keep]))
  stem <- file.path(out, paste(marker, layout, sep = "-"))
  fields <- c(".row", "trait", "trait_id", "family_id", "family", "link_id",
              "observed", "cdf_lower", "cdf_upper", "u", "residual",
              "status", "scale", "method", "seed")
  write.csv(normal[fields], paste0(stem, "-normal.csv"), row.names = FALSE)
  write.csv(picked[fields], paste0(stem, "-selected.csv"), row.names = FALSE)
  plot <- predictive_check(fit, type = "rq_qq", trait = c("d", "b"), seed = 200L)
  built <- ggplot2::ggplot_build(plot)
  layout_keys <- built$layout$layout
  points <- built$data[[1L]]
  response <- as.character(layout_keys$trait[match(points$PANEL, layout_keys$PANEL)])
  stopifnot(nrow(points) == nrow(picked), all(is.finite(points$sample)),
            all(is.finite(points$theoretical)))
  write.csv(data.frame(response, theoretical = points$theoretical, sample = points$sample),
            paste0(stem, "-qq.csv"), row.names = FALSE)
  without_simulation <- diagnostic_table(residuals(fit, condition_on_RE = FALSE,
                                                   nsim = 7L, seed = 200L))
  stopifnot(identical(normal[fields], without_simulation[fields]))
  cat(marker, layout, nrow(normal), nrow(picked), "max analytic gap", max(abs(normal$residual - scaled)), "\n")
}
