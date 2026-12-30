suppressPackageStartupMessages(library(gllvmTMB))
suppressPackageStartupMessages(library(ggplot2))
args <- commandArgs(TRUE)
dir <- args[[1]]
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
rows <- data.frame(level = c("B","B","W","W","B","W"),
                   trait_i = c("a","a","a","a","a","a"), trait_j = c("b","c","b","c","a","a"),
                   estimate = c(.60,-.20,-.45,.10,1,1), lower = c(.20,NA,-.65,NA,NA,NA),
                   upper = c(.80,NA,-.15,NA,NA,NA), matrix="R", component="total",
                   diagonal=c(FALSE,FALSE,FALSE,FALSE,TRUE,TRUE), triangle=c("upper","upper","upper","upper","diag","diag"))
corr <- data.frame(tier=rows$level[1:4], trait_i=rows$trait_i[1:4], trait_j=rows$trait_j[1:4],
                   correlation=rows$estimate[1:4], lower=rows$lower[1:4], upper=rows$upper[1:4],
                   method=c("wald","none","wald","none"))
plots <- list(
  forest = plot_Sigma_table(rows, style="interval"),
  eyes = plot_Sigma_table(rows, style="eye"),
  matrix = plot_Sigma_heatmap(rows, label_digits=3),
  correlation = plot_correlations(corr, style="interval"),
  ellipse = plot_correlations(corr, style="ellipse", include_diagonal=FALSE)
)
numeric_keys <- c("x","y","xmin","xmax","ymin","ymax","xend","yend","xintercept","label","shape","colour","fill","PANEL")
for (label in names(plots)) {
  plot <- plots[[label]]
  build <- ggplot_build(plot)
  stopifnot(inherits(plot,"ggplot"), nrow(build$layout$layout)==2L)
  cat(label, paste(vapply(plot$layers, function(layer) class(layer$geom)[[1]], ""), collapse=", "), "\n")
  for (i in seq_along(build$data)) {
    values <- build$data[[i]]
    cols <- intersect(numeric_keys, names(values))
    write.csv(values[cols],file.path(dir,paste0(label,"-layer-",i,".csv")),row.names=FALSE)
    cat("  layer", i, "rows", nrow(values), "panels", paste(table(values$PANEL),collapse="/"), "\n")
  }
  write.csv(build$layout$layout[intersect(c("PANEL",".facet"),names(build$layout$layout))],
            file.path(dir,paste0(label,"-panels.csv")),row.names=FALSE)
  ggsave(file.path(dir,paste0(label,".png")), plot, width=7,height=4,dpi=100)
}
forest_parts <- function(p) {
  g <- ggplot_build(p)
  n <- vapply(p$layers,function(layer) class(layer$geom)[[1]],"")
  seg <- g$data[[which(n=="GeomSegment")]]
  stopifnot(isTRUE(all.equal(sort(seg$x),c(-.65,.20))), isTRUE(all.equal(sort(seg$xend),c(-.15,.80))),
            length(unique(seg$PANEL))==2L)
  pts <- do.call(rbind, g$data[n=="GeomPoint"])
  stopifnot(isTRUE(all.equal(sort(pts$x),c(-.45,-.20,.10,.60))), length(unique(pts$PANEL))==2L)
  pts[order(pts$x),,drop=FALSE]
}
a <- forest_parts(plots$forest)
b <- forest_parts(plots$correlation)
stopifnot(identical(a$x,b$x),identical(a$PANEL,b$PANEL),identical(a$shape,b$shape))
stopifnot(nrow(ggplot_build(plots$matrix)$data[[1]])==6L)
