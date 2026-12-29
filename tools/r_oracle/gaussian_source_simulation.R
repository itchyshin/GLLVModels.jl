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
seed <- 719L
draws <- 5L
for (marker in names(sources)) for (layout in c("wide", "long")) {
  fitted_data <- if (layout == "wide") wide else long[rev(seq_len(nrow(long))), ]
  fit <- fit_one(layout, marker, sources[[marker]], data = fitted_data)
  set.seed(981L)
  seed_before <- .Random.seed
  sim <- simulate(fit, nsim = draws, seed = seed, condition_on_RE = TRUE)
  mean <- predict(fit)$est
  sigma <- fit$report$sigma_eps[[1L]]
  stopifnot(identical(.Random.seed, seed_before), nrow(sim) == length(mean))
  set.seed(seed)
  noise <- matrix(rnorm(length(mean) * draws), nrow = length(mean))
  stopifnot(max(abs(as.matrix(sim) - (mean + sigma * noise))) < 2e-12)
  grid <- long[c(31, 3, 31, 102), , drop = FALSE]
  grid$value <- NULL
  grid$x <- grid$x + c(1.2, -0.4, 1.2, -0.8)
  grid$cluster[c(2,4)] <- c("unmeasured", "outside")
  fresh <- suppressMessages(simulate(fit, nsim = draws, seed = seed, newdata = grid))
  fresh_cond <- suppressMessages(simulate(fit, nsim = draws, seed = seed, newdata = grid,
                                         condition_on_RE = TRUE))
  fresh_mean <- suppressMessages(predict(fit, newdata = grid))$est
  set.seed(seed)
  stopifnot(identical(fresh, fresh_cond),
            max(abs(as.matrix(fresh) - (fresh_mean + sigma * matrix(rnorm(4 * draws), 4)))) < 2e-12)
  ranked <- diagnostic_table(residuals(fit, type = "simulation_rank", scale = "uniform",
                                      trait = c("d", "b"), nsim = draws, seed = seed))
  selected <- as.matrix(sim)[ranked$.row, , drop = FALSE]
  set.seed(seed + 1L)
  v <- runif(nrow(selected))
  expected_u <- (rowSums(selected < ranked$observed) +
                  v * (rowSums(selected == ranked$observed) + 1)) / (draws + 1)
  stopifnot(max(abs(expected_u - ranked$u)) < 1e-15)
  marginal <- simulate(fit, nsim = draws, seed = seed)
  stopifnot(all(is.finite(as.matrix(marginal))), max(abs(as.matrix(marginal) - as.matrix(sim))) > .1)
  stem <- file.path(out, paste(marker, layout, sep = "-"))
  write.csv(data.frame(unit = fit$data$unit, trait = fit$data[[fit$trait_col]],
                       mean, sim), paste0(stem, "-conditional.csv"), row.names = FALSE)
  names(grid)[names(grid) == label] <- "response"
  write.csv(data.frame(grid, fresh_mean, fresh), paste0(stem, "-fresh.csv"), row.names = FALSE)
  write.csv(ranked[c(".row", "trait", "trait_id", "observed", "u", "residual", "status",
                     "nsim", "seed", "condition_on_RE")],
            paste0(stem, "-rank.csv"), row.names = FALSE)
  write.csv(marginal, paste0(stem, "-marginal-stream.csv"), row.names = FALSE)
  rows <- c(1L, 2L, 5L, 16L, 97L, 200L, 256L)
  B <- suppressMessages(extract_Sigma(fit, level = "phy", link_residual = "none"))$Sigma
  K <- solve(as.matrix(fit$tmb_data$Ainv_phy_rr))[labels, labels]
  if (isTRUE(as.logical(fit$tmb_data$structured_rho_sparse))) {
    K <- .55 * K + .45 * diag(diag(K))
  }
  clusters <- as.character(fit$data$cluster[rows])
  response_ids <- fit$tmb_data$trait_id[rows] + 1L
  V <- K[clusters, clusters] * B[response_ids, response_ids] + diag(sigma^2, length(rows))
  write.csv(V, paste0(stem, "-marginal-cov.csv"), row.names = FALSE)
  cat(marker, layout, "conditional and fresh simulations and rank stream match;", nrow(ranked), "selected rows\n")
}
