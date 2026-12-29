suppressPackageStartupMessages(library(gllvmTMB))
args <- commandArgs(TRUE)
d <- read.delim(args[[1L]])
out <- args[[2L]]
candidate <- length(args) > 2L && args[[3L]] == "candidate"
dir.create(out, recursive = TRUE, showWarnings = FALSE)
write <- function(x, name) {
  write.table(x, file.path(out, paste0(name, ".tsv")), sep = "\t", quote = FALSE, row.names = FALSE)
}
d$value <- factor(d$value, levels = c("frugivore", "insectivore", "granivore", "unused"))
d$beak <- sin(seq_len(nrow(d)) * 0.51)
d$habitat <- factor(rep(c("low land", "forest", "edge"), length.out = nrow(d)),
                    levels = c("edge", "forest", "low land"))
d$value[d$unit == 29] <- NA
for (design in c("intercept", "numeric", "categorical")) {
  form <- if (design == "intercept") {
    if (candidate) value ~ 0 + response else value ~ 0 + trait
  } else if (design == "numeric") {
    if (candidate) value ~ 0 + response + (0 + response):bill + (0 + response):beak else
      value ~ 0 + trait + (0 + trait):bill + (0 + trait):beak
  } else {
    if (candidate) value ~ 0 + response + (0 + response):bill + (0 + response):habitat else
      value ~ 0 + trait + (0 + trait):bill + (0 + trait):habitat
  }
  for (policy in c("drop", "include")) {
    baseline <- if (policy == "drop") NULL else "granivore"
    family <- multinomial(baseline = baseline)
    for (se in c(TRUE, FALSE)) {
      ctrl <- gllvmTMBcontrol(se = se)
      missing <- miss_control(response = policy)
      fit <- if (candidate) {
        gllvmTMB(form, d, unit = "unit", response = "response", family = family, control = ctrl, missing = missing)
      } else {
        gllvmTMB(form, d, unit = "unit", family = family, control = ctrl, missing = missing)
      }
      stopifnot(fit$opt$convergence == 0)
      prefix <- paste(design, policy, if (se) "se" else "no-se", sep = "-")
      point <- coef(fit)
      write(data.frame(name = names(point), estimate = unname(point)), paste0(prefix, "-coef"))
      if (se) {
        stopifnot(isTRUE(fit$sd_report$pdHess))
        for (metric in c("cov", "corr")) {
          V <- vcov(fit, corr = metric == "corr")
          stopifnot(identical(rownames(V), names(point)), identical(colnames(V), names(point)))
          write(data.frame(row = rep(rownames(V), times = ncol(V)),
                           col = rep(colnames(V), each = nrow(V)), value = as.vector(V)),
                paste0(prefix, "-", metric))
        }
      } else {
        err <- tryCatch(vcov(fit), error = identity)
        stopifnot(inherits(err, "gllvmTMB_confint_no_sdreport"))
        reported <- standard_errors(fit)
        V <- vcov(reported)
        stopifnot(identical(coef(reported), point), identical(rownames(V), names(point)))
        write(data.frame(row = rep(rownames(V), times = ncol(V)),
                         col = rep(colnames(V), each = nrow(V)), value = as.vector(V)),
              paste0(prefix, "-restored"))
      }
    }
  }
}
