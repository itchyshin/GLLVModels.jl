# Rscript --vanilla mesh_plot.R ASSET_DIR OUTPUT_DIR
suppressPackageStartupMessages(library(gllvmTMB))
args <- commandArgs(TRUE)
dir.create(args[[2L]], recursive=TRUE, showWarnings=FALSE)
options(digits=17L, lifecycle_verbosity="warning")
read_asset <- function(name) read.csv(file.path(args[[1L]], paste0("spatial-", name, ".csv")))
write_table <- function(data, name) write.table(data,
  file.path(args[[2L]], paste0(name, ".tsv")), sep="\t", quote=FALSE, row.names=FALSE)
wide <- read_asset("panel")
nodes <- as.matrix(read_asset("nodes"))
triangles <- as.matrix(read_asset("triangles"))
geometry <- fmesher::fm_rcdt_2d_inla(loc=nodes, tv=triangles,
    extend=FALSE, refine=FALSE, delaunay=FALSE)
mesh <- make_mesh(wide, c("x","y"), mesh=geometry)
stopifnot(identical(as.integer(geometry$graph$tv), as.integer(triangles)))
write_table(mesh$loc_xy,"observations")
edges <- do.call(rbind, lapply(list(c(1,2),c(2,3),c(3,1)), function(pair)
  t(apply(triangles[,pair,drop=FALSE],1L,sort))))
edge_rows <- data.frame(i=edges[,1L],j=edges[,2L])
write_table(unique(edge_rows),"edges")
boundary <- aggregate(rep(1L,nrow(edge_rows)), edge_rows, sum)
write_table(boundary[boundary$x==1L,c("i","j")],"boundary")

point_calls <- list()
invisible(capture.output(trace("points.default", where=asNamespace("graphics"),
  tracer=quote({
    hit <- list(x=x, y=y, pch=list(...)$pch)
    assign("point_calls", append(get("point_calls", envir=.GlobalEnv), list(hit)),
           envir=.GlobalEnv)
  }), print=FALSE)))
draw <- function(name, object, ...) {
  assign("point_calls",list(),envir=.GlobalEnv)
  path <- file.path(args[[2L]],paste0(name,".svg"))
  grDevices::svg(path,width=7,height=6)
  on.exit(grDevices::dev.off(),add=TRUE)
  result <- withVisible(plot(object,...))
  stopifnot(!result$visible, identical(result$value$loc_xy,object$loc_xy))
  stopifnot(any(vapply(point_calls,function(hit)
    identical(hit$pch,21) && identical(as.matrix(hit$x),object$loc_xy),logical(1))))
  if (is.matrix(object$loc_centers)) {
    stopifnot(any(vapply(point_calls,function(hit)
      identical(hit$pch,20) && identical(as.matrix(hit$x),object$loc_centers),logical(1))))
  }
  invisible(result$value)
}
ordinary <- draw("mesh",mesh)
stopifnot(identical(ordinary,mesh))
centred <- make_mesh(wide,c("x","y"),type="kmeans",n_knots=5,seed=42)
stopifnot(nrow(centred$loc_centers)==5L)
invisible(draw("centres",centred,axes=TRUE,xlab="East",ylab="North"))
legacy <- mesh
class(legacy) <- c("sdmTMBmesh",setdiff(class(mesh),"gllvmTMBmesh"))
warnings <- character()
normalized <- withCallingHandlers(draw("legacy",legacy),warning=function(w) {
  warnings <<- c(warnings,conditionMessage(w)); invokeRestart("muffleWarning")
})
stopifnot(inherits(normalized,"gllvmTMBmesh"), any(grepl("deprecated",warnings,fixed=TRUE)))
writeLines(warnings,file.path(args[[2L]],"legacy-warning.txt"))
invisible(capture.output(untrace("points.default",where=asNamespace("graphics"))))
