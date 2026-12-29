library(gllvmTMB)

runtime <- normalizePath("../gllvm-runtime")
output <- file.path(runtime, "response-alias-workflow-1229")
stopifnot(identical(normalizePath(find.package("gllvmTMB")),
                    normalizePath(file.path(runtime, "r-response-simulation-followup/lib/gllvmTMB"))))
near <- function(got, expected, tolerance = 1e-8) {
  stopifnot(identical(dim(got), dim(expected)), length(got) == length(expected),
            isTRUE(all.equal(unname(got), unname(expected),
                             tolerance = tolerance, scale = 1)))
}

wide <- read.csv(file.path(runtime, "gaussian-rank-separating/fixture.csv"))
stacked <- stack(wide[c("a", "b", "c", "d")])
data <- data.frame(unit = rep(wide$id, times = 4L), value = stacked$values,
                   response = stacked$ind, trait = stacked$ind)
rank_table <- function(label, selector = label) {
  rhs <- sprintf("0 + %s + latent(0 + %s | unit, d = 1, unique = FALSE)", label, label)
  args <- c(list(formula = as.formula(paste("value ~", rhs)), data = data,
                 unit = "unit", d_max = 2L, criterion = "bic_sites"),
            setNames(list(label), selector))
  set.seed(5321L)
  do.call(select_lv, args)
}
canonical <- rank_table("response")
same_column <- rank_table("response", "trait")
legacy <- rank_table("trait")
stopifnot(identical(canonical$table$d, 1:2), all(canonical$table$converged))
for (other in list(same_column, legacy)) {
  stopifnot(identical(canonical$selected_d, other$selected_d),
            identical(canonical$table$npar, other$table$npar),
            identical(canonical$table$converged, other$table$converged),
            identical(canonical$table$pd_hessian, other$table$pd_hessian),
            identical(nobs(canonical$selected_fit), nobs(other$selected_fit)))
  for (col in c("logLik", "aic", "bic", "bic_sites", "aicc")) {
    near(canonical$table[[col]], other$table[[col]])
  }
}
cat("R rank selection aliases agree on both fits and the selected rank\n")

rows <- data.frame(unit = c(2L, 1L, 999L, NA_integer_, 2L),
                   row_id = letters[1:5], est = -99,
                   response = c("b", "a", "c", "d", "b"))
old_rows <- rows
names(old_rows)[names(old_rows) == "response"] <- "trait"
for (re_form in list(NULL, ~0)) for (type in c("link", "response")) {
  fit <- function(model, grid) {
    suppressMessages(predict(model$selected_fit, newdata = grid, type = type, re_form = re_form))
  }
  got <- fit(canonical, rows)
  same <- fit(same_column, rows)
  old <- fit(legacy, old_rows)
  for (answer in list(got, same, old)) {
    stopifnot(identical(answer$row_id, rows$row_id), identical(answer$unit, as.character(rows$unit)),
              tail(names(answer), 1L) == "est", all(is.finite(answer$est)),
              answer$est[1L] == answer$est[5L])
  }
  stopifnot(identical(as.character(got$response), rows$response),
            identical(as.character(old$trait), rows$response))
  near(got$est, same$est)
  near(got$est, old$est)
}
cat("R fresh aliases agree on repeated and unseen units and preserve input keys\n")

# A wide fitted object keeps its legacy internal label. Both fresh input
# spellings must echo the caller's label and give the same prediction.
pois <- read.csv(file.path(runtime, "poisson-training-frame-1229/pin/wide.csv"))
grid <- read.csv(file.path(runtime,
  "retained-fresh-1229/candidate/poisson-wide-include-input.csv"))
key <- intersect(c("trait", "response"), names(grid))
stopifnot(length(key) == 1L)
names(grid)[names(grid) == key] <- "response"
old_grid <- grid
names(old_grid)[names(old_grid) == "response"] <- "trait"
wide_formulas <- list(
  responses(c, b, a) ~ 1 + latent(1 | unit, d = 1, unique = FALSE),
  traits(c, b, a) ~ 1 + latent(1 | unit, d = 1, unique = FALSE)
)
wide_points <- lapply(wide_formulas, function(formula) {
  set.seed(5321L)
  fit <- gllvmTMB(formula, data = pois, unit = "unit", family = poisson(),
                 missing = miss_control(response = "include"))
  stopifnot(identical(fit$convergence_status, "converged"))
  for (re_form in list(NULL, ~0)) {
    for (type in c("link", "response")) {
      current <- suppressMessages(predict(fit, newdata = grid, type = type, re_form = re_form))
      old <- suppressMessages(predict(fit, newdata = old_grid, type = type, re_form = re_form))
      stopifnot(identical(current$row_key, grid$row_key), identical(old$row_key, grid$row_key),
                identical(as.character(current$response), as.character(old$trait)))
      near(current$est, old$est)
    }
  }
  unname(suppressMessages(predict(fit, newdata = grid))$est)
})
near(wide_points[[1L]], wide_points[[2L]])
cat("R wide fits accept both fresh label columns and preserve caller spelling\n")

# Execute both versions with the same installed R naming candidate. Reference
# receipts from the original pin do not establish admission of the new spelling.
run_replay <- function(suffix, extra) {
  path <- file.path(output, suffix)
  dir.create(path, showWarnings = FALSE)
  env <- new.env(parent = globalenv())
  env$commandArgs <- function(trailingOnly = TRUE) c(path, extra)
  sys.source("tools/r_oracle/prior_replay.R", envir = env)
  path
}
current <- run_replay("r-prior-response", "--candidate-names")
previous <- run_replay("r-prior-trait", character())
for (file in c("r-replay.csv", "r-prior-se.csv")) {
  a <- read.csv(file.path(current, file))
  b <- read.csv(file.path(previous, file))
  stopifnot(identical(names(a), names(b)))
  near(as.matrix(a), as.matrix(b), 5e-7)
}
cat("R prior replay aliases agree on original, changed, re-formulated fits and standard errors\n")
