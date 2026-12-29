# Check training predictions after changing the exposure at retained units.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
args <- commandArgs(TRUE)
out <- args[[1L]]
data <- read.csv(file.path(out, "counts.csv"))
names(data)[2L] <- "trait"
fit <- gllvmTMB(
  value ~ 0 + trait + offset(log_exposure) + latent(0 + trait | unit, d = 1, unique = FALSE),
  data, trait = "trait", unit = "unit", family = poisson()
)
stopifnot(identical(fit$fit_health$convergence_status, "converged"),
          isTRUE(fit$use$rr_B), !isTRUE(fit$use$diag_B))
link <- predict(fit, type = "link")
means <- predict(fit, type = "response")
replacement <- transform(data, log_exposure = replacement)
new <- predict(fit, newdata = replacement, type = "link")
keys <- function(x) paste(x$unit, x$trait, sep = "/")
old_index <- match(keys(link), keys(data))
stopifnot(!anyNA(old_index), identical(keys(link), keys(new)), identical(keys(link), keys(means)),
          max(abs(new$est - link$est - (replacement$log_exposure - data$log_exposure)[old_index])) < 1e-9,
          max(abs(exp(link$est) - means$est)) < 1e-9)
write.csv(data.frame(unit = link$unit, response = link$trait, link = link$est,
                     mean = means$est, replacement_link = new$est),
          file.path(out, "r-rows.csv"), row.names = FALSE)
writeLines(sprintf("%.17g", as.numeric(logLik(fit))), file.path(out, "r-loglik.txt"))
if ("--candidate-names" %in% args[-1L]) {
  base <- data[, c("unit", "trait", "value")]
  wide <- reshape(base, idvar = "unit", timevar = "trait", direction = "wide")
  names(wide) <- sub("^value\\.", "", names(wide))
  wide$log_exposure <- data$log_exposure[match(wide$unit, data$unit)]
  named <- gllvmTMB(
    responses(a, b, c, d) ~ 1 + offset(log_exposure) + latent(1 | unit, d = 1, unique = FALSE),
    wide, unit = "unit", family = poisson()
  )
  named_link <- predict(named, type = "link")
  index <- match(keys(link), paste(named_link[[named$unit_col]], named_link[[named$trait_col]], sep = "/"))
  stopifnot(identical(named$fit_health$convergence_status, "converged"), !anyNA(index),
            isTRUE(all.equal(as.numeric(logLik(named)), as.numeric(logLik(fit)), tolerance = 1e-6)),
            max(abs(named_link$est[index] - link$est)) < 1e-4)
}
cat("Poisson exposure and retained-unit predictions passed in R\n")
