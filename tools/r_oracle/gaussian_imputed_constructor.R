suppressPackageStartupMessages(library(gllvmTMB))
describe <- function(case, spec) {
  model_terms <- terms(spec$formula)
  data.frame(case, response = as.character(spec$formula[[2L]]),
             terms = paste(attr(model_terms, "term.labels"), collapse = "|"),
             intercept = attr(model_terms, "intercept") == 1L,
             family = spec$family_type)
}
cases <- rbind(describe("default", impute_model(x ~ 1)),
               describe("explicit", impute_model(x ~ z + w, family = gaussian())),
               describe("zero-intercept", impute_model(x ~ 0 + z)))
refusal <- function(expr) inherits(tryCatch(expr, error = identity), "error")
stopifnot(refusal(impute_model(~ z)), refusal(impute_model(x ~ z, family = poisson())))
write.table(cases, sep = "\t", row.names = FALSE, quote = FALSE)
