# Rscript --vanilla twolevel_ordiplot.R out reports-oracle-dir
library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[1L]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
emit <- function(data, name) {
  write.table(data, file.path(out, paste0(name, ".tsv")),
              sep = "\t", quote = FALSE, row.names = FALSE)
}

# Trace the graphics calls so the fixture records what the public plot draws.
capture <- new.env()
trace("plot.default", where = asNamespace("graphics"), print = FALSE,
      tracer = quote(.GlobalEnv$capture$points <- cbind(x, y)))
trace("arrows", where = asNamespace("graphics"), print = FALSE,
      tracer = quote(.GlobalEnv$capture$arrows <- cbind(x1, y1)))
trace("lines.default", where = asNamespace("graphics"), print = FALSE,
      tracer = quote({
        observed <- .GlobalEnv$capture
        observed$ellipses[[length(observed$ellipses) + 1L]] <- cbind(x, y)
      }))

draw <- function(fit, tag, ...) {
  capture$points <- capture$arrows <- NULL
  capture$ellipses <- list()
  grDevices::svg(file.path(out, paste0(tag, ".svg")), width = 7, height = 7)
  on.exit(grDevices::dev.off())
  report <- suppressMessages(ordiplot(fit, ...))
  stopifnot(nrow(capture$points) == nrow(report$scores))
  emit(data.frame(key = rownames(report$scores), capture$points), paste0(tag, "-points"))
  if (!is.null(capture$arrows)) {
    emit(data.frame(response = rownames(report$loadings), capture$arrows), paste0(tag, "-arrows"))
  }
  if (length(capture$ellipses)) {
    stopifnot(length(capture$ellipses) == nrow(report$scores),
              all(vapply(capture$ellipses, nrow, 0L) == 72L))
    emit(data.frame(key = rep(rownames(report$scores), each = 72L),
                    do.call(rbind, capture$ellipses)), paste0(tag, "-ellipses"))
  }
  invisible(report)
}

modern <- "responses" %in% getNamespaceExports("gllvmTMB")
helper <- if (modern) "responses" else "traits"
label <- if (modern) "response" else "trait"
for (scenario in c("interior", "rank2")) {
  rank <- if (scenario == "rank2") 2L else 1L
  sd <- if (rank == 2L) .35 else .06
  wide <- read.delim(file.path(args[2L], paste0(scenario, "-data.tsv")))
  keys <- setdiff(names(wide), c("unit", "unit_obs"))
  long <- do.call(rbind, lapply(keys, function(key) {
    data <- data.frame(unit = wide$unit, unit_obs = wide$unit_obs, value = wide[[key]], label = key)
    names(data)[4L] <- label
    data
  }))
  wf <- as.formula(sprintf("%s(%s) ~ 1 + latent(1|unit,d=%d,unique=TRUE) + latent(1|unit_obs,d=%d,unique=TRUE)",
                           helper, paste(keys, collapse = ","), rank, rank))
  lf <- as.formula(sprintf("value ~ 0+%s + latent(0+%s|unit,d=%d,unique=TRUE) + latent(0+%s|unit_obs,d=%d,unique=TRUE)",
                           label, label, rank, label, rank))
  for (layout in c("wide", "long")) {
    spec <- list(if (layout == "wide") wf else lf, if (layout == "wide") wide else long,
                 unit = "unit", unit_obs = "unit_obs", known_sigma_eps = sd, silent = TRUE,
                 control = gllvmTMBcontrol(n_init = 1L, init_jitter = 0, se = TRUE))
    if (layout == "long") spec[[label]] <- label
    fit <- do.call(gllvmTMB, spec)
    tag <- paste(scenario, layout, sep = "-")
    fixed <- predict(fit, re_form = ~0)
    emit(data.frame(response = keys, mean = fixed$est[match(keys, fixed[[fit$trait_col]])],
                    Bsd = fit$report$sd_B, Wsd = fit$report$sd_W), paste0(tag, "-parameters"))
    for (tier in c("unit", "unit_obs")) {
      loadings <- getLoadings(fit, level = tier)
      emit(data.frame(response = rownames(loadings), loadings),
           paste(tag, tier, "loadings", sep = "-"))
    }
    draw(fit, paste0(tag, "-default"))
    if (rank == 2L) {
      variance <- ordination_uncertainty(fit, level = "unit_obs")
      blocks <- do.call(rbind, lapply(seq_len(dim(variance$cov)[3L]),
                                    function(i) as.vector(variance$cov[, , i])))
      emit(data.frame(key = rownames(variance$scores), blocks), paste0(tag, "-record-covariance"))
      draw(fit, paste0(tag, "-reversed"), level = "unit_obs", axes = c(2, 1),
           ellipse = TRUE, ellipse_level = .8, xlab = "Axis two", ylab = "Axis one")
      draw(fit, paste0(tag, "-rotated"), level = "B", biplot = FALSE, rotate = "varimax")
    }
    refuse <- function(...) inherits(tryCatch(ordiplot(fit, ...), error = identity), "error")
    stopifnot(refuse(axes = c(1, 1)), refuse(axes = 1, ellipse = TRUE),
              refuse(ellipse = TRUE, rotate = "varimax"))
  }
}
