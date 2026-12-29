# Check unit labels and fitted score estimates on a reordered Gaussian fixture.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
args <- commandArgs(TRUE)
with_unique <- identical(args[[3L]], "unique")
data <- read.csv(args[[1L]])
data <- data[rev(seq_len(nrow(data))), ]
data$id <- sprintf("unit-%03d", data$id)
traits <- names(data)[-1L]
long <- data.frame(id = rep(data$id, times = length(traits)), stack(data[traits]))
names(long)[2:3] <- c("value", "trait")
formula <- eval(substitute(value ~ 0 + trait + latent(0 + trait | id, d = 1, unique = UNIQUE),
                           list(UNIQUE = with_unique)))
fit <- gllvmTMB(formula, long, trait = "trait", unit = "id")
scores <- extract_latent_scores(fit)
stopifnot(identical(fit$fit_health$convergence_status, "converged"),
          identical(isTRUE(fit$use$diag_B), with_unique),
          identical(scores, extract_latent_scores(fit, level = "unit")),
          identical(scores, suppressWarnings(extract_latent_scores(fit, level = "B"))),
          is.null(extract_latent_scores(fit, level = "unit_obs")),
          is.null(suppressWarnings(extract_latent_scores(fit, level = "W"))),
          identical(colnames(scores), "LV1"), setequal(rownames(scores), data$id),
          inherits(tryCatch(extract_latent_scores(fit, level = "unsupported"), error = identity), "error"))
write.csv(data.frame(unit = rownames(scores), LV1 = scores[, 1]), args[[2L]], row.names = FALSE)
