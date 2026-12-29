# Run against an isolated installation of the pinned gllvmTMB package.
suppressPackageStartupMessages(library(gllvmTMB))
describe <- function(family) {
  eta <- c(0.25, 1.5)
  mu <- c(0.5, 3)
  data.frame(family = family$family, link = family$link,
             inverse_first = family$linkinv(eta)[[1L]], inverse_second = family$linkinv(eta)[[2L]],
             link_first = family$linkfun(mu)[[1L]], link_second = family$linkfun(mu)[[2L]])
}
cases <- rbind(describe(gengamma()), describe(gengamma(link = "log")),
               describe(gengamma(link = "identity")), describe(gengamma(link = "inverse")))
refusal <- function(expr) inherits(tryCatch(expr, error = identity), "error")
stopifnot(identical(gengamma(link = "logit")$link, "logit"),
          refusal(gengamma(link = " LOG ")), refusal(gengamma(link = 1)))
wide <- data.frame(unit = 1:8, a = (1:8) / 3, b = (8:1) / 5)
for (link in unique(cases$link)) {
  stopifnot(refusal(gllvmTMB(traits(a, b) ~ 1, wide, unit = "unit", family = gengamma(link = link))))
}
write.table(cases, file = commandArgs(TRUE)[[1L]], quote = FALSE, sep = "\t", row.names = FALSE)
