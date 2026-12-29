suppressPackageStartupMessages(library(gllvmTMB))
args <- commandArgs(TRUE)
out <- args[[1L]]
candidate <- length(args) > 1 && args[[2L]] == "candidate"
dir.create(out, recursive = TRUE, showWarnings = FALSE)
write <- function(x, name) {
  write.table(x, file.path(out, paste0(name, ".tsv")), sep = "\t", quote = FALSE, row.names = FALSE)
}
set.seed(16721)
n <- 120L
bill <- runif(n, -1.5, 1.5)
prob <- exp(cbind(0, 0.3 - 0.9 * bill, -0.2 + 1.1 * bill))
prob <- prob / rowSums(prob)
categories <- c("frugivore", "insectivore", "granivore")
value <- vapply(seq_len(n), function(i) sample(categories, 1L, prob = prob[i, ]), character(1L))
label <- if (candidate) "response" else "trait"
d <- data.frame(unit = seq_len(n), value = factor(value, levels = c(categories, "unused")), bill = bill)
d[[label]] <- factor("diet")
form <- if (candidate) value ~ 0 + response + (0 + response):bill else value ~ 0 + trait + (0 + trait):bill
write(d[c("unit", label, "value", "bill")], "input")
for (kind in c("complete", "shuffled", "include")) {
  z <- if (kind == "complete") d else d[c(5:120, 1:4), ]
  if (kind != "complete") z$value[z$unit == 29] <- NA
  policy <- miss_control(response = if (kind == "include") "include" else "drop")
  for (base in c("default", "granivore")) {
    fam <- if (base == "default") multinomial() else multinomial(baseline = base)
    fit <- if (candidate) {
      gllvmTMB(form, z, unit = "unit", response = label, family = fam, missing = policy, silent = TRUE)
    } else {
      gllvmTMB(form, z, unit = "unit", family = fam, missing = policy, silent = TRUE)
    }
    stopifnot(fit$opt$convergence == 0)
    name <- paste(kind, base, sep = "-")
    write(data.frame(logLik = as.numeric(logLik(fit)), nobs = nobs(fit),
                     dof = attr(logLik(fit), "df")), paste0(name, "-metrics"))
    for (type in c("response", "link")) {
      report <- predict(fit, type = type)
      stopifnot(identical(report$est, fitted(fit, type = type)))
      names(report)[2] <- "response"
      write(report, paste0(name, "-", type))
    }
    stopifnot(identical(predict(fit), predict(fit, type = "link")),
              inherits(tryCatch(predict(fit, newdata = z), error = identity), "error"),
              inherits(tryCatch(predict(fit, se.fit = TRUE), error = identity), "error"))
  }
}
