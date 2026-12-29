# WGS84 geographic input and UTM output, using the pinned R package and sf.
library(gllvmTMB)
options(cli.num_colors=1L)
out <- commandArgs(TRUE)[[1L]]
coords <- function(lon, lat) {
  data.frame(unit=seq_along(lon), longitude=lon, latitude=rep_len(lat,length(lon)))
}
record <- function(expr) {
  log <- list()
  capture <- function(condition, level) {
    log[[length(log)+1L]] <<- c(level, trimws(conditionMessage(condition)))
    invokeRestart(if (level == "Warn") "muffleWarning" else "muffleMessage")
  }
  value <- withCallingHandlers(expr, warning=function(x) capture(x,"Warn"),
                               message=function(x) capture(x,"Info"))
  list(value=value,log=log)
}
emit <- function(data, name) {
  write.table(data,file.path(out,paste0(name,".tsv")),sep="\t",quote=FALSE,row.names=FALSE)
}
emit_log <- function(log, name) {
  lines <- vapply(log,paste,collapse="\t",FUN.VALUE=character(1))
  writeLines(lines,file.path(out,paste0(name,"-log.tsv")))
}
cases <- list(
  north=list(data=coords(c(-130,-131.4),c(52.1,53.4))),
  south=list(data=coords(c(151.2,153.1),c(-33.9,-27.5)),units="km"),
  ties=list(data=coords(c(-1,1),c(0,-1))),
  antimeridian=list(data=coords(c(-180,180,174,-174),0),target="EPSG:32660"),
  remote=list(data=coords(c(10,55,75,80,82,90,93,100,120,151),0),target="EPSG:32631"),
  poles=list(data=coords(rep(3,3),c(90,-90,92)),target="EPSG:32631"),
  cross_world=list(data=coords(c(-130,151.2),c(52.1,-33.9)),target="EPSG:32609"),
  swapped=list(data=structure(coords(c(10,12),c(10,11)),names=c("unit","lat_first","lon_second")),
               coord_names=c("lat_first","lon_second"),target="EPSG:32632")
)
for (tag in names(cases)) {
  spec <- cases[[tag]]
  coordinate_names <- if (is.null(spec$coord_names)) c("longitude","latitude") else spec$coord_names
  units <- if (is.null(spec$units)) "m" else spec$units
  args <- list(dat=spec$data,ll_names=coordinate_names,utm_names=c("east","north"),units=units)
  if (is.null(spec$target)) {
    epsg <- record(get_crs(spec$data,coordinate_names))
    emit(data.frame(epsg=epsg$value),paste0(tag,"-epsg"))
    emit_log(epsg$log,paste0(tag,"-epsg"))
  } else {
    args$utm_crs <- spec$target
    args$ll_crs <- "EPSG:4326"
  }
  result <- record(do.call(add_utm_columns,args))
  emit(result$value,paste0(tag,"-projected"))
  emit_log(result$log,tag)
}
refusal <- list(
  empty=quote(get_crs(data.frame(longitude=numeric(),latitude=numeric()))),
  nonfinite=quote(get_crs(data.frame(longitude=Inf,latitude=0))),
  bad_latitude=quote(get_crs(data.frame(longitude=1,latitude=92))),
  repeated=quote(get_crs(data.frame(longitude=1,latitude=0),c("longitude","longitude"))),
  no_column=quote(get_crs(data.frame(longitude=1,latitude=0),c("longitude","lat"))),
  boolean=quote(get_crs(data.frame(longitude=TRUE,latitude=0))),
  duplicate_output=quote(add_utm_columns(data.frame(longitude=1,latitude=0),utm_names=c("X","X"))),
  collision=quote(add_utm_columns(data.frame(longitude=1,latitude=0),utm_names=c("latitude","X"))),
  bad_units=quote(add_utm_columns(data.frame(longitude=1,latitude=0),units="feet"))
)
for (case in names(refusal)) {
  stopifnot(inherits(try(eval(refusal[[case]]),silent=TRUE),"try-error"))
}
emit(data.frame(case=names(refusal)), "refusals")
cat("Pinned CRS, geographic boundaries, ordered output, diagnostics and refuse cases emitted.\n")
