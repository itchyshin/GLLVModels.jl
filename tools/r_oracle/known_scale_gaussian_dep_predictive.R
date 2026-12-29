# Seeded predictive plot oracle for the known-SD Gaussian unit fit.
library(gllvmTMB)
args <- commandArgs(TRUE)
if (length(args) != 2L) stop("Usage: known_scale_gaussian_dep_predictive.R INPUT.csv OUTPUT")
wide <- read.csv(args[[1]])
out <- args[[2]]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
helper <- if ("responses" %in% getNamespaceExports("gllvmTMB")) "responses" else "traits"
label <- if (helper=="responses") "response" else "trait"
names(wide)[names(wide)=="id"] <- "unit"
labels <- letters[1:4]
long <- do.call(rbind, lapply(labels,function(x) {
  data <- data.frame(unit=wide$unit,value=wide[[x]])
  data[[label]] <- x
  data
}))
long <- long[rev(seq_len(nrow(long))),]
sd <- .30
control <- gllvmTMBcontrol(optimizer="optim",
                           optArgs=list(method="BFGS",control=list(reltol=1e-13)))
w <- gllvmTMB(as.formula(sprintf("%s(a,b,c,d) ~ 1 + dep(1 | unit)",helper)),
               wide,unit="unit",known_sigma_eps=sd,control=control)
fl <- as.formula(sprintf("value ~ 0 + %s + dep(0 + %s | unit)",label,label))
request <- list(fl,long,unit="unit",known_sigma_eps=sd,control=control)
request[[label]] <- label
l <- do.call(gllvmTMB,request)
for (layout in c("wide","long")) {
  fit <- if (layout=="wide") w else l
  write.table(t(sign(diag(fit$report$Lambda_B))),file.path(out,paste0(layout,"-signs.tsv")),
              sep="\t",row.names=FALSE,col.names=FALSE,quote=FALSE)
  kinds <- c("rq_qq","rq_qq_exact","dens_overlay","dens_overlay_default","stat_grouped",
             "stat_grouped_median","stat_grouped_zero","stat_grouped_marginal")
  for (kind in kinds) {
    options <- list(fit,type=sub("_(exact|median|zero|default|marginal)$", "", kind),nsim=7L,seed=31L,trait="b")
    if (startsWith(kind,"stat_grouped")) {
      options$stat <- switch(kind,stat_grouped_median="median",stat_grouped_zero="zero_fraction","mean")
      options$group <- "trait"
      options$trait <- NULL
    }
    if (kind=="dens_overlay_default") options$nsim <- NULL
    if (kind=="stat_grouped_marginal") options$condition_on_RE <- FALSE
    if (kind=="rq_qq") options$residual_type <- "simulation_rank"
    chart <- do.call(predictive_check,options)
    layers <- ggplot2::ggplot_build(chart)$data
    stopifnot(inherits(chart,"ggplot"),length(layers)>0L,any(vapply(layers,nrow,integer(1))>0L))
    for (i in seq_along(layers)) {
      layer <- layers[[i]]
      keys <- intersect(c("x","y","ymin","ymax","xmin","xmax","sample","theoretical","PANEL","group"),names(layer))
      write.table(layer[keys], file.path(out,paste0(layout,"-",kind,"-layer-",i,".tsv")),
                  sep="\t",row.names=FALSE,quote=FALSE)
    }
    target <- file.path(out,paste0(layout,"-",kind,".pdf"))
    ggplot2::ggsave(target,chart,width=7,height=4)
    stopifnot(file.info(target)$size>1000)
    meta <- attr(chart,"gllvmTMB_diagnostic")
    if (is.data.frame(meta$data)) {
      write.table(meta$data, file.path(out,paste0(layout,"-",kind,".tsv")),
                  sep="\t",row.names=FALSE,quote=FALSE)
    }
    cat(layout,kind,"layer sizes",paste(vapply(layers,nrow,integer(1)),collapse="|"),
        "attributes",paste(grep("gllvmTMB|method",names(attributes(chart)),value=TRUE),collapse="|"),"\n")
  }
  wrong_group <- tryCatch(predictive_check(fit,type="stat_grouped",group="unit",nsim=3,seed=31),
                         error=conditionMessage)
  stopifnot(is.character(wrong_group),grepl("diagnostic row metadata",wrong_group,fixed=TRUE))
  reason <- tryCatch(predictive_check(fit,type="rootogram",nsim=3,seed=31),
                     error=conditionMessage)
  stopifnot(is.character(reason),grepl("requires Poisson",reason,fixed=TRUE))
}
