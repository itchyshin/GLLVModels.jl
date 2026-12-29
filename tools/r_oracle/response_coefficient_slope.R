library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
args <- commandArgs(TRUE)
out <- args[[1L]]
source(file.path(args[[2L]], "tests/testthat/helper-column-coef-spatial.R"))
dat <- read.csv(file.path(out, "training.csv"))
matrix_from <- function(name) {
  result <- as.matrix(read.csv(file.path(out, name), check.names = FALSE))
  rownames(result) <- colnames(result)
  result
}
K <- matrix_from("kernel.csv")
A <- matrix_from("relationship-animal-matrix.csv")
Ainv <- solve(A)
dat$trait <- factor(dat$trait, levels = colnames(K))
tree <- ape::read.tree(file.path(out, "precision-tree.nwk"))
tree_data <- dat
tree_cov <- cov2cor(ape::vcv.phylo(tree))[levels(dat$trait), levels(dat$trait)]
set.seed(13409)
slope_draws <- t(chol(tree_cov)) %*% matrix(rnorm(2L * nrow(tree_cov)), ncol = 2L) %*%
  chol(matrix(c(0.8, 0.3, 0.3, 0.65), 2L))
response_index <- as.integer(dat$trait)
tree_data$y_slope <- dat$x * slope_draws[response_index, 1L] +
  dat$z * slope_draws[response_index, 2L] + rnorm(nrow(dat), sd = 0.2)
write.csv(tree_data, file.path(out, "slope-tree-training.csv"), row.names = FALSE)
fx <- .make_spatial_coef_fixture(seed = 13320L, n_unit = 18L)
column_mesh <- fx$mesh
cases <- list(
  iid_full = list(dat, y_slope ~ 0 + trait + slope(x + z | trait)),
  iid_diagonal = list(dat, y_slope ~ 0 + trait + slope(x + z || trait)),
  iid_single = list(dat, y_slope ~ 0 + trait + slope(x || trait)),
  phylo_full = list(dat, y_slope ~ 0 + trait + phylo_slope(x + z | trait, vcv = K)),
  phylo_diagonal = list(dat, y_slope ~ 0 + trait + phylo_slope(x + z || trait, vcv = K)),
  phylo_tree = list(tree_data, y_slope ~ 0 + trait + phylo_slope(x + z | trait, tree = tree)),
  phylo_A = list(dat, y_slope ~ 0 + trait + phylo_slope(x + z | trait, A = A)),
  phylo_Ainv = list(dat, y_slope ~ 0 + trait + phylo_slope(x + z | trait, Ainv = Ainv)),
  animal_full = list(dat, y_slope ~ 0 + trait + animal_slope(x + z | trait, A = A)),
  animal_diagonal = list(dat, y_slope ~ 0 + trait + animal_slope(x + z || trait, Ainv = Ainv)),
  spatial_full = list(fx$data, value ~ 0 + trait + spatial_slope(moisture + z | trait, mesh = column_mesh)),
  spatial_diagonal = list(fx$data, value ~ 0 + trait + spatial_slope(moisture + z || trait, mesh = column_mesh))
)
run <- function(case) {
  gllvmTMB(case[[2L]], case[[1L]], unit = "unit", trait = "trait",
           control = gllvmTMBcontrol(se = FALSE), silent = TRUE)
}
write <- function(value, key, field) {
  write.csv(value, file.path(out, paste0("slope-", key, "-", field, ".csv")), row.names = FALSE)
}
for (key in names(cases)) {
  fit <- run(cases[[key]])
  report <- extract_Sigma(fit, level = "column_slope")
  stopifnot(fit$opt$convergence == 0L)
  stopifnot(identical(report$level, "column_slope"))
  write(data.frame(loglik = as.numeric(logLik(fit)), nobs = nobs(fit),
                   dof = attr(logLik(fit), "df"), type = report$source$type,
                   level = report$level, part = report$part), key, "summary")
  write(report$Sigma, key, "Sigma")
  write(report$R, key, "R")
  write(data.frame(label = report$column_labels), key, "labels")
  write(predict(fit), key, "prediction")
  if (report$source$type == "spatial") {
    write(data.frame(kappa = report$source$kappa, practical_range = report$source$practical_range),
          key, "range")
    write(report$source$K_column, key, "source")
    write(report$source$coordinates, key, "coordinates")
  }
  cat(key, "status", fit$opt$convergence, "type", report$source$type,
      "part", report$part, "likelihood", as.numeric(logLik(fit)), "\n")
}
must_refuse <- function(case, pattern) {
  result <- tryCatch(run(case), error = identity)
  stopifnot(inherits(result, "error"), grepl(pattern, conditionMessage(result), fixed = TRUE))
}
must_refuse(list(dat, y_slope ~ 1 + slope(1 + x | trait)), "no intercept")
must_refuse(list(dat, y_slope ~ 1 + slope(x + x | trait)), "Duplicate slope covariates")
