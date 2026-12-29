suppressPackageStartupMessages(library(gllvmTMB))
args <- commandArgs(TRUE)
out <- args[1]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
options(digits=17)
modern <- "--responses" %in% args
helper <- if (modern) "responses" else "traits"
write_case <- function(x, file, header=TRUE) {
  write.table(x,file.path(out,paste0(file,".tsv")),sep="\t",quote=FALSE,
              row.names=FALSE,col.names=header)
}
emit <- function(fit, tag) {
  stopifnot(fit$opt$convergence == 0L)
  for (kind in c("correlation","correlation_ellipse")) {
    p <- plot(fit,type=kind)
    data <- attr(p,"gllvmTMB_data")
    info <- attr(p,"gllvmTMB_meta")
    layers <- ggplot2::ggplot_build(p)$data
    stopifnot(info$type == kind, info$source == "extract_Sigma_table",
              info$rotation_status == "rotation_invariant", info$interval_status == "none",
              nrow(layers[[1]]) == nrow(data))
    if (kind == "correlation") {
      default <- plot(fit)
      stopifnot(identical(data, attr(default,"gllvmTMB_data")),
                identical(data, attr(plot(fit,level="unit_obs"),"gllvmTMB_data")),
                nrow(layers[[2]]) == nrow(data))
    }
    prefix <- paste(tag,kind,sep="-")
    write_case(data,prefix)
    write_case(layers[[1]][,c("x","y","fill","colour")],paste0(prefix,"-points"))
    ggplot2::ggsave(file.path(out,paste0(prefix,".png")),p,width=9,height=6,dpi=100)
  }
}

set.seed(741L)
n <- 116
loadings <- rbind(c(.85,.15),c(.75,-.54),c(-.63,.7),c(.2,.77))
Y <- loadings %*% matrix(rnorm(2L*n),2) + matrix(rnorm(4L*n,sd=.33),4)
wide <- data.frame(unit=seq_len(n),t(Y))
names(wide) <- c("unit","a","b","c","d")
write_case(wide,"single-data")
for (rank in 1:2) {
  formula <- as.formula(sprintf("%s(c,a,d,b) ~ 1 + latent(1 | unit,d=%d,unique=FALSE)",helper,rank))
  emit(gllvmTMB(formula,wide,unit="unit",silent=TRUE),paste0("rank-",rank))
}

wide <- read.csv(args[2])
responses <- wide[c("a","b","c")]
sd <- max(1e-3 * stats::sd(as.matrix(responses)),1e-6)
control <- gllvmTMBcontrol(n_init=1L,init_jitter=0,se=FALSE)
formula <- as.formula(paste0(helper,"(a,b,c) ~ 1 + latent(1 | unit,d=1,unique=TRUE) + ",
                            "latent(1 | unit_obs,d=1,unique=TRUE)"))
fit <- gllvmTMB(formula,wide,unit="unit",unit_obs="unit_obs",
                known_sigma_eps=sd,control=control,silent=TRUE)
emit(fit,"replicated")
