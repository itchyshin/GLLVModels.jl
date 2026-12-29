library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
label <- if ("--candidate-names" %in% args[-1L]) "response" else "trait"
n <- 200L
wide <- data.frame(
    unit = seq_len(n),
    a = rep(1:2, c(110, 90)),
    b = rep(1:3, c(40, 65, 95)),
    c = rep(1:4, c(24, 41, 81, 54))
)
d <- data.frame(unit = rep(wide$unit, 3L),
                trait = factor(rep(c("a", "b", "c"), each = n)),
                value = unlist(wide[c("a", "b", "c")], use.names = FALSE))
names(d)[names(d) == "trait"] <- label
formula <- reformulate(label, response = "value", intercept = FALSE)
if ("--logit" %in% args[-1L]) {
  family <- ordinal_logit()
  stopifnot(identical(family$link, "logit"),
            inherits(tryCatch(ordinal_logit(link = "probit"), error = identity), "error"))
} else {
  family <- ordinal_probit()
  stopifnot(identical(family$link, "probit"))
}
common <- c(list(formula = formula, data = d, unit = "unit",
                 family = family), setNames(list(label), label))
fit <- function(se) do.call(gllvmTMB,
  c(common, list(control = gllvmTMBcontrol(se = se, n_init = 1L))))
f <- fit(TRUE)
fast <- fit(FALSE)
cuts <- extract_cutpoints(f)
point <- extract_cutpoints(fast, quiet = TRUE)
restored <- extract_cutpoints(standard_errors(fast))
stopifnot(f$opt$convergence == 0L, fast$opt$convergence == 0L,
          nrow(cuts) == 3L, all(is.finite(cuts$tau_se)),
          all(is.na(point$tau_se)), identical(point$tau_estimate, cuts$tau_estimate),
          identical(restored, cuts))
write.csv(wide, file.path(out, "ordinal.csv"), row.names = FALSE)
write.csv(cuts, file.path(out, "r-cutpoints.csv"), row.names = FALSE)
writeLines(format(as.numeric(logLik(f)), digits = 17), file.path(out, "r-loglik.txt"))
print(cuts)
