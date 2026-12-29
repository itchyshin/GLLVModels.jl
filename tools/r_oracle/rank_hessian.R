# Check pinned R's rank eligibility using controlled fit summaries.
library(gllvmTMB)
library(testthat)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
data <- data.frame(unit = rep(seq_len(20), each = 6),
                   trait = rep(letters[1:6], 20), value = seq_len(120))
form <- value ~ 0 + trait + latent(0 + trait | unit, d = 1)
registerS3method("logLik", "gllvm_rank_receipt", function(fit, ...) {
  structure(fit$ll, df = fit$npar, nobs = 120L, at_maximum = TRUE, class = "logLik")
}, envir = asNamespace("stats"))

sweep <- function(flags, d_max = length(flags)) {
  local_mocked_bindings(
    gllvmTMB = function(formula, ...) {
      d <- as.integer(sub(".*\\bd = (\\d+).*", "\\1", paste(deparse(formula), collapse = " ")))
      structure(list(ll = c(-300, -200, -199.5)[d], npar = c(8L, 14L, 19L)[d],
                     opt = list(convergence = 0L),
                     sd_report = if (is.na(flags[d])) NULL else list(pdHess = flags[d])),
                class = "gllvm_rank_receipt")
    },
    .package = "gllvmTMB"
  )
  select_lv(form, data, d_max = d_max, criterion = "aic")
}
test_that("R keeps unavailable Hessians and excludes confirmed non-PD ranks", {
  expect_warning(bad <- sweep(c(TRUE, FALSE, TRUE)), class = "gllvmTMB_select_lv_some_failed")
  expect_equal(bad$table$d, 1:3)
  expect_equal(bad$table$d[which.min(bad$table$aic)], 2L)
  expect_equal(bad$table$pd_hessian, c(TRUE, FALSE, TRUE))
  expect_equal(bad$selected_d, 3L)
  unavailable <- sweep(c(TRUE, NA))
  expect_equal(unavailable$table$pd_hessian, c(TRUE, NA))
  expect_equal(unavailable$selected_d, 2L)
  expect_error(sweep(c(FALSE, FALSE)), class = "gllvmTMB_select_lv_no_eligible_fit")
})
