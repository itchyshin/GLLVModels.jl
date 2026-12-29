# Loaded by spatial_simulation.R when PLOT_DIR is supplied.
write_spatial_predictive_oracle <- function(fit, directory, seed) {
  dir.create(directory, recursive = TRUE, showWarnings = FALSE)
  write_reference <- function(x, name) {
    write.table(x, file.path(directory, paste0(name, ".tsv")),
                sep = "\t", quote = FALSE, row.names = FALSE)
  }
  check <- function(...) predictive_check(fit, nsim = 9L, seed = seed, ...)
  exact <- check(type = "rq_qq")
  rank <- check(type = "rq_qq", trait = "t3", residual_type = "simulation_rank",
                condition_on_RE = FALSE)
  grouped <- check(type = "stat_grouped", stat = "median")
  density <- check(type = "dens_overlay", trait = "t3")

  plots <- list(exact = exact, rank = rank, grouped = grouped, density = density)
  for (name in names(plots)) {
    plot <- plots[[name]]
    metadata <- attr(plot, "gllvmTMB_diagnostic")
    write_reference(metadata$data, paste0(name, "-data"))
    for (i in seq_along(plot$layers)) {
      marks <- ggplot2::layer_data(plot, i)
      write_reference(marks, paste0(name, "-layer-", i))
    }
    ggplot2::ggsave(file.path(directory, paste0(name, "-r.png")), plot,
                    width = 6.4, height = 4.8, dpi = 110)
  }

  for (stat in c("mean", "zero_fraction")) {
    summary <- check(type = "stat_grouped", group = "family", stat = stat, trait = c("t1", "t3"))
    write_reference(attr(summary, "gllvmTMB_diagnostic")$data, paste0("family-", stat))
  }
  failures <- list(
    rootogram = tryCatch(check(type = "rootogram"), error = conditionMessage),
    unit = tryCatch(check(type = "stat_grouped", group = "unit"), error = conditionMessage),
    response = tryCatch(check(type = "rq_qq", trait = "absent"), error = conditionMessage)
  )
  stopifnot(grepl("requires Poisson", failures$rootogram, fixed = TRUE),
            grepl("diagnostic row metadata", failures$unit, fixed = TRUE),
            is.character(failures$response))
  cat("Spatial predictive check: extracted named plot data, actual layer marks and three refusals.\n")
}
