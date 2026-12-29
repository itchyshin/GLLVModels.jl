# Args: directory containing verified rank CSVs and a fresh output directory.
# Replays the package's native Q-Q builder. No model is fitted or simulated.
options(digits = 17)
suppressPackageStartupMessages(library(gllvmTMB))
stopifnot(packageVersion("gllvmTMB") == "0.9.3", requireNamespace("ggplot2", quietly = TRUE))
args <- commandArgs(TRUE)
files <- list.files(args[[1L]], pattern = "-ranks\\.csv$", full.names = TRUE)
out <- args[[2L]]
plot_rank <- getFromNamespace(".gllvmTMB_plot_rq_qq", "gllvmTMB")
stopifnot(length(files) == 69L)

write_precise <- function(data, file) {
    columns <- lapply(data, function(x) {
        if (is.double(x)) {
            formatted <- sprintf("%.17g", x)
            formatted[is.na(x)] <- NA_character_
            formatted
        } else x
    })
    write.csv(as.data.frame(columns, check.names = FALSE), file.path(out, file), row.names = FALSE)
}

close <- function(got, expected) {
    stopifnot(length(got) == length(expected), identical(is.na(got), is.na(expected)))
    active <- !is.na(expected)
    all(abs(got[active] - expected[active]) <= 16 * .Machine$double.eps * pmax(1, abs(expected[active])))
}

build_geometry <- function(data, name) {
    p <- plot_rank(data)
    built <- ggplot2::ggplot_build(p)
    layout <- built$layout$layout
    points <- built$data[[1L]]
    lines <- built$data[[2L]]
    groups <- sort(unique(paste(data$trait, data$family, sep = "|")))
    stopifnot(identical(p$data, data),
              identical(paste(layout$trait, layout$family, sep = "|"), groups),
              identical(length(built$data), 2L),
              identical(p$labels$x, "Theoretical normal quantile"),
              identical(p$labels$y, "Diagnostic residual"))
    points_out <- lines_out <- panels_out <- list()
    for (panel in seq_len(nrow(layout))) {
        trait <- as.character(layout$trait[[panel]])
        family <- as.character(layout$family[[panel]])
        group <- data[data$trait == trait & data$family == family, , drop = FALSE]
        y <- sort(group$residual[is.finite(group$residual)])
        n <- length(y)
        x <- qnorm(ppoints(n))
        distribution_quartiles <- qnorm(c(0.25, 0.75))
        quartiles <- quantile(y, c(0.25, 0.75), type = 7, names = FALSE)
        slope <- diff(quartiles) / diff(distribution_quartiles)
        intercept <- quartiles[[1L]] - slope * distribution_quartiles[[1L]]
        pp <- points[as.integer(as.character(points$PANEL)) == panel, , drop = FALSE]
        ll <- lines[as.integer(as.character(lines$PANEL)) == panel, , drop = FALSE]
        stopifnot(nrow(pp) == n,
                  close(pp$sample, y), close(pp$theoretical, x),
                  close(pp$x, x), close(pp$y, y),
                  nrow(ll) == 2L,
                  close(ll$x, range(x)),
                  close(ll$y, intercept + slope * ll$x))
        points_out[[panel]] <- data.frame(case = name, panel, trait, family,
            rank = seq_len(n), theoretical = pp$theoretical, sample = pp$sample)
        lines_out[[panel]] <- data.frame(case = name, panel, trait, family,
            point = 1:2, theoretical = ll$x, sample = ll$y, slope, intercept)
        panels_out[[panel]] <- data.frame(case = name, panel, trait, family,
            model_rows = nrow(group), plotted_rows = n, missing_rows = sum(!is.finite(group$residual)),
            non_ok_rows = sum(group$status != "ok"), caption = p$labels$caption)
    }
    invalid <- sum(data$status != "ok")
    caption <- if (invalid > 0L) paste0(invalid,
        ' row(s) retained with non-ok residual status; inspect attr(plot, "gllvmTMB_diagnostic")$data.') else
        "All plotted rows had finite observed values and residuals."
    stopifnot(identical(p$labels$caption, caption), sum(is.finite(data$residual)) == nrow(points))
    list(points = do.call(rbind, points_out), lines = do.call(rbind, lines_out),
         panels = do.call(rbind, panels_out), plot = p)
}

outputs <- lapply(files, function(file) {
    data <- read.csv(file, check.names = FALSE, na.strings = "NA")
    stopifnot(all(data$scale == "normal"), all(data$method == "simulation_rank_residuals"),
              any(!is.na(data$residual)), all(is.na(data$residual[data$status == "missing_response"])))
    name <- sub("-ranks\\.csv$", "", basename(file))
    answer <- build_geometry(data, name)
    if (name %in% c("poisson-wide-include-conditional-full", "grouped-binomial-long-drop-conditional-selected")) {
        ggplot2::ggsave(file.path(out, paste0(name, ".pdf")), answer$plot, device = "pdf",
                        width = 7, height = 3.6, units = "in")
    }
    answer[c("points", "lines", "panels")]
})

# Pin the small-panel plotting-position cutoff without inventing fitted residuals.
synthetic <- do.call(rbind, lapply(c(3L, 10L, 11L), function(n) {
    data.frame(trait = paste0("n", n), family = "poisson",
               residual = c(seq(-2, 2, length.out = n), NA_real_),
               status = c(rep("ok", n), "missing_response"))
}))
boundary <- build_geometry(synthetic, "plotting-position-cutoff")
for (option in c("points", "lines", "panels")) {
    data <- do.call(rbind, lapply(outputs, "[[", option))
    write_precise(data, paste0(option, ".csv"))
    write_precise(boundary[[option]], paste0("small-panel-", option, ".csv"))
}
panels <- do.call(rbind, lapply(outputs, "[[", "panels"))
cat("ggplot2", as.character(packageVersion("ggplot2")), "\n")
cat("RETAINED_RANK_QQ_OK reports", length(outputs), "panels", nrow(panels),
    "points", sum(panels$plotted_rows), "unplotted", sum(panels$missing_rows),
    "line_endpoints", 2L * nrow(panels), "\n")
