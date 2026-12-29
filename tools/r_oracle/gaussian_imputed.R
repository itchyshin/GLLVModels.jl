# Run in isolated R libraries against the pinned oracle and the naming candidate.
suppressPackageStartupMessages(library(gllvmTMB))
args <- commandArgs(TRUE)
out <- args[[1L]]
candidate <- length(args) > 1L && args[[2L]] == "candidate"
dir.create(out, recursive = TRUE, showWarnings = FALSE)
set.seed(8612)
n <- 64L
true_x <- 0.5 + rnorm(n)
x <- true_x
x[c(5L, 18L, 38L, 60L)] <- NA_real_
wide <- data.frame(unit = seq_len(n), x,
                   a = 0.6 + 1.2 * true_x + rnorm(n, sd = 0.47),
                   b = -0.4 + 1.2 * true_x + rnorm(n, sd = 0.47))
write <- function(data, name) {
  write.table(data, file.path(out, paste0(name, ".tsv")),
              row.names = FALSE, quote = FALSE, sep = "\t")
}
write(wide, "input")
fit_wide <- function(se = TRUE, data = wide) {
  form <- if (candidate) responses(a, b) ~ 1 + mi(x) else traits(a, b) ~ 1 + mi(x)
  gllvmTMB(form, data, unit = "unit", family = gaussian(), impute = list(x = x ~ 1),
           missing = miss_control(predictor = "model"), control = gllvmTMBcontrol(se = se))
}
long <- data.frame(unit = rep(wide$unit, each = 2), response = rep(c("a", "b"), n),
                   value = as.vector(t(as.matrix(wide[c("a", "b")]))), x = rep(wide$x, each = 2))
order <- c(5:n, 1:4)
long <- long[as.vector(rbind(2 * order - 1, 2 * order)), ]
long$unit <- factor(long$unit, levels = seq_len(n))
fit_long <- function(data, policy) {
  missing <- miss_control(response = policy, predictor = "model")
  if (candidate) {
    gllvmTMB(value ~ 0 + response + mi(x), data, response = "response", unit = "unit",
             family = gaussian(), impute = list(x = x ~ 1), missing = missing)
  } else {
    names(data)[names(data) == "response"] <- "trait"
    gllvmTMB(value ~ 0 + trait + mi(x), data, unit = "unit", family = gaussian(),
             impute = list(x = x ~ 1), missing = missing)
  }
}
report <- function(name, fit) {
  stopifnot(fit$opt$convergence == 0)
  write(data.frame(logLik = format(as.numeric(logLik(fit)), digits = 17)), paste0(name, "-fit"))
  write(imputed(fit, variable = "x", rows = "all"), paste0(name, "-all"))
  write(imputed(fit), paste0(name, "-missing"))
  write(imputed(fit, se = FALSE), paste0(name, "-without-se"))
}
report("wide", fit_wide())
report("wide-skip", fit_wide(FALSE))
report("wide-shuffled", fit_wide(data = wide[order, ]))
report("long-complete", fit_long(long, "drop"))
long$value[long$unit == 2 | (long$unit == 18 & long$response == "a")] <- NA_real_
report("long-drop", fit_long(long, "drop"))
report("long-include", fit_long(long, "include"))
