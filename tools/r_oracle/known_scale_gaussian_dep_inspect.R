# Seeded fixed-mean inspection and figure oracle for the known-SD Gaussian unit fit.
library(gllvmTMB)
args <- commandArgs(TRUE)
if (length(args) != 2L) stop("Usage: known_scale_gaussian_dep_inspect.R INPUT.csv OUTPUT")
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

emit <- function(key, value, header=FALSE) {
  write.table(value,file.path(out,paste0(key,".tsv")),sep="\t",row.names=FALSE,
              col.names=header,quote=FALSE,na="NA")
}
fw <- as.formula(sprintf("%s(a,b,c,d) ~ 1 + dep(1 | unit)",helper))
fl <- as.formula(sprintf("value ~ 0 + %s + dep(0 + %s | unit)",label,label))


save_inspection <- function(key, result, draw=TRUE) {
  stopifnot(inherits(result,"gllvmTMB_confint_inspect"))
  emit(paste0(key,"-curve"),result$curve,TRUE)
  emit(paste0(key,"-bounds"),result$bounds,TRUE)
  emit(paste0(key,"-diagnostics"),result$diagnostics)
  if (draw && !is.null(result$plot)) {
    layers <- ggplot2::ggplot_build(result$plot)$data
    for (i in seq_along(layers)) {
      layer <- layers[[i]]
      keep <- intersect(c("x","y","xintercept","yintercept"),names(layer))
      emit(paste0(key,"-layer-",i),layer[keep],TRUE)
    }
    path <- file.path(out,paste0(key,".pdf"))
    ggplot2::ggsave(path,result$plot,width=6,height=4)
    stopifnot(file.info(path)$size>1000)
  }
}
for (layout in c("wide","long")) {
  for (scenario in c("interior","floor","skipped")) {
    sd <- if (scenario=="floor") .65 else .30
    control <- gllvmTMBcontrol(optimizer="optim",se=scenario!="skipped",
                             optArgs=list(method="BFGS",control=list(reltol=1e-13)))
    request <- list(if (layout=="wide") fw else fl, if (layout=="wide") wide else long,
                    unit="unit",known_sigma_eps=sd,control=control)
    if (layout=="long") request[[label]] <- label
    fit <- do.call(gllvmTMB,request)
    key <- paste(layout,scenario,sep="-")
    report <- confint_inspect(fit,"b_fix[2]",level=.9)
    save_inspection(key,report)
    print(report)
    if (scenario=="interior") {
      save_inspection(paste0(layout,"-clipped"),
                      confint_inspect(fit,"b_fix[2]",level=.9,parm.range=c(-Inf,2.1)))
      save_inspection(paste0(layout,"-tight"),
                      confint_inspect(fit,"b_fix[2]",level=.9,parm.range=c(1.99998,2.00002)))
      save_inspection(paste0(layout,"-budget"),
                      confint_inspect(fit,"b_fix[2]",level=.9,ystep=.25,ytol=.9))
      err <- tryCatch(confint_inspect(fit,"Lambda_B_packed[1]"),error=conditionMessage)
      stopifnot(is.character(err),grepl("profile-ready",err,fixed=TRUE))
    }
  }
}
