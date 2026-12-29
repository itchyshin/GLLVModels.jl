# Inspect the pinned R names and the links admitted by the fitting route.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
families <- list(nbinom1 = nbinom1, nbinom2 = nbinom2, betabinomial = betabinomial)
links <- c("log", "log", "logit")
for (i in seq_along(families)) {
  make <- families[[i]]
  stopifnot(identical(make()$link, links[[i]]),
            identical(make(link = links[[i]])$link, links[[i]]),
            inherits(tryCatch(make(link = "unsupported"), error = identity), "error"))
}
stopifnot(identical(nbinom1(log)$link, "log"), identical(nbinom2(log)$link, "log"),
          identical(betabinomial(logit)$link, "logit"),
          inherits(tryCatch(betabinomial(link = "cloglog"), error = identity), "error"))
data <- read.csv(commandArgs(TRUE)[[1L]])
for (make in list(nbinom1, nbinom2)) {
  family <- make(link = "identity")
  stopifnot(identical(family$link, "identity"))
  failed <- tryCatch(gllvmTMB(value ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE),
                             data, trait = "trait", unit = "unit", family = family),
                     error = identity)
  stopifnot(inherits(failed, "error"), grepl("only the log link", conditionMessage(failed), fixed = TRUE))
}
cat("R family spellings and link checks passed\n")
