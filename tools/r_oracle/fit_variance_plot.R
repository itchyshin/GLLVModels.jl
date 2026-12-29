suppressPackageStartupMessages(library(gllvmTMB))
args <- commandArgs(TRUE)
out <- args[1]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
options(digits=17)
helper <- if ("--responses" %in% args) "responses" else "traits"

write_case <- function(x, tag) {
  write.table(x, file.path(out, paste0(tag, ".tsv")), sep="\t", quote=FALSE,
              row.names=FALSE)
}
emit <- function(fit, tag, kind, ...) {
  p <- plot(fit, type=kind, ...)
  meta <- attr(p, "gllvmTMB_meta")
  d <- attr(p, "gllvmTMB_data")
  layers <- ggplot2::ggplot_build(p)$data
  write_case(d, tag)
  write_case(data.frame(type=meta$type, source=meta$source, level=meta$level,
                        interval_status=meta$interval_status,
                        rotation_status=meta$rotation_status), paste0(tag, "-meta"))
  write_case(data.frame(trait=levels(d$trait)), paste0(tag, "-order"))
  for (i in seq_along(layers)) {
    layer <- layers[[i]]
    keep <- intersect(c("x","xmin","xmax","y","ymin","ymax","PANEL","fill","colour","shape"), names(layer))
    write_case(layer[,keep,drop=FALSE], paste0(tag,"-layer",i))
  }
  ggplot2::ggsave(file.path(out, paste0(tag, ".png")), p, width=9, height=5, dpi=95)
}

wide <- read.table(args[2], sep="\t", header=TRUE)
f <- as.formula(paste0(helper, "(c,a,d,b) ~ 1 + latent(1 | unit,d=2,unique=FALSE)"))
single <- gllvmTMB(f, wide, unit="unit", silent=TRUE)
stopifnot(single$opt$convergence == 0L)
write_case(extract_proportions(single, format="wide"), "single-proportions-wide")
for (k in c("integration", "communality", "variance")) {
  emit(single, paste0("single-",k), k)
}

replicated <- read.csv(args[3])
f <- as.formula(paste0(helper, "(a,b,c) ~ 1 + latent(1 | unit,d=1,unique=TRUE) + ",
                      "latent(1 | unit_obs,d=1,unique=TRUE)"))
two <- gllvmTMB(f, replicated, unit="unit", unit_obs="unit_obs", known_sigma_eps=0.3,
                control=gllvmTMBcontrol(n_init=1L,init_jitter=0,se=FALSE), silent=TRUE)
stopifnot(two$opt$convergence == 0L)
for (k in c("integration", "communality", "variance")) {
  emit(two, paste0("replicated-",k), k, level="unit")
}
boot <- list(repeatability=data.frame(trait=c("c","a"),lower=c(.4,.6),upper=c(.7,.9)),
             communality_B=data.frame(trait=c("b","a"),lower=c(.85,.3),upper=c(1,.8)),
             communality_W=data.frame(trait=c("b","c"),lower=c(.35,.5),upper=c(.7,NA)))
emit(two, "replicated-integration-boot", "integration", boot=boot)
emit(two, "replicated-communality-boot", "communality", boot=boot)
