suppressPackageStartupMessages(library(gllvmTMB))
args <- commandArgs(TRUE)
out <- args[1]
dir.create(out,recursive=TRUE,showWarnings=FALSE)
options(digits=17)
modern <- "--responses" %in% args
helper <- if (modern) "responses" else "traits"

write_case <- function(x,name) {
  write.table(x,file.path(out,paste0(name,".tsv")),sep="\t",quote=FALSE,row.names=FALSE)
}

emit <- function(fit,tag,kind,...) {
  p <- plot(fit,type=kind,...)
  meta <- attr(p,"gllvmTMB_meta")
  stopifnot(meta$type == kind)
  data <- attr(p,"gllvmTMB_data")
  layers <- ggplot2::ggplot_build(p)$data
  if (kind == "loadings") {
    write_case(data,tag)
    write_case(layers[[1]][,c("x","y","fill","PANEL")],paste0(tag,"-tiles"))
    write_case(data.frame(layer=seq_along(layers),rows=vapply(layers,nrow,integer(1))),
               paste0(tag,"-layers"))
  } else {
    dots <- list(...)
    level <- if (is.null(dots$level)) "unit" else dots$level
    row_id <- rownames(suppressMessages(extract_ordination(fit,level=level))$scores)
    stopifnot(length(row_id) > 0L, nrow(data$scores) %% length(row_id) == 0L)
    data$scores$row_id <- rep(row_id,nrow(data$scores)/length(row_id))
    write_case(data$scores,paste0(tag,"-scores"))
    write_case(data$loadings,paste0(tag,"-loadings"))
    k <- if (identical(names(data$loadings),c("trait","loading","display_scale"))) 3 else 4
    write_case(layers[[k-1]][,c("x","y","PANEL")],paste0(tag,"-points"))
    write_case(layers[[k]][,c("x","y","xend","yend","PANEL")],paste0(tag,"-arrows"))
  }
  write_case(data.frame(type=meta$type,source=meta$source,level=meta$level,
                        rotation_status=meta$rotation_status),paste0(tag,"-meta"))
  ggplot2::ggsave(file.path(out,paste0(tag,".png")),p,width=12,height=6,dpi=90)
}

wide <- read.table(args[2],sep="\t",header=TRUE)
formula <- as.formula(paste0(helper,"(c,a,d,b) ~ 1 + latent(1 | unit,d=2,unique=FALSE)"))
fit <- gllvmTMB(formula,wide,unit="unit",silent=TRUE)
stopifnot(fit$opt$convergence == 0L)
emit(fit,"wide-loadings","loadings")
emit(fit,"wide-ordination","ordination")
emit(fit,"wide-raw-swapped","ordination",axes=c(2L,1L),rotation="none",standardize_loadings=TRUE)
emit(fit,"wide-unordered","ordination",order_axes=FALSE,sign_anchor="none")
emit(fit,"wide-anchors","ordination",anchor_traits=c("b","d"))
stopifnot(inherits(tryCatch(plot(fit,type="ordination",level=c("unit","unit_obs")),error=identity),"error"))

replicated <- read.csv(args[3])
sd <- max(1e-3 * stats::sd(as.matrix(replicated[c("a","b","c")])),1e-6)
formula <- as.formula(paste0(helper,"(a,b,c) ~ 1 + latent(1 | unit,d=1,unique=TRUE) + ",
                            "latent(1 | unit_obs,d=1,unique=TRUE)"))
two <- gllvmTMB(formula,replicated,unit="unit",unit_obs="unit_obs",known_sigma_eps=sd,
                control=gllvmTMBcontrol(n_init=1L,init_jitter=0,se=FALSE),silent=TRUE)
stopifnot(two$opt$convergence == 0L)
emit(two,"replicated-loadings","loadings")
emit(two,"record-loadings","loadings",level="unit_obs")
emit(two,"replicated-ordination","ordination")
emit(two,"record-ordination","ordination",level="unit_obs",standardize_loadings=TRUE)

set.seed(2103L)
n <- 125L
L <- rbind(c(.8,0,0),c(-.4,.8,0),c(.2,-.3,.65),c(.42,.54,.61),
           c(-.55,.48,.3),c(.34,-.55,.6))
Y <- L %*% matrix(rnorm(3*n),3) + matrix(rnorm(6*n,sd=.33),6)
three_data <- data.frame(unit=seq_len(n),t(Y))
names(three_data) <- c("unit","a","b","c","d","e","f")
write_case(three_data,"rank-three-data")
formula <- as.formula(paste0(helper,"(a,b,c,d,e,f) ~ 1 + latent(1 | unit,d=3,unique=FALSE)"))
three <- gllvmTMB(formula,three_data,unit="unit",silent=TRUE)
stopifnot(three$opt$convergence == 0L)
emit(three,"rank-three-default","ordination")
emit(three,"rank-three-explicit","ordination",axes=c(3L,1L,2L))

t <- seq(-4,4)
fixed <- data.frame(unit=1:9,a=t,b=.8*t+cos(t),c=-.4*t+sin(t))
formula <- as.formula(paste0(helper,"(a,b,c) ~ 0 + latent(1 | unit,d=1,unique=FALSE)"))
pins <- matrix(c(.65,NA_real_,NA_real_),ncol=1,dimnames=list(c("a","b","c"),"LV1"))
expect <- gllvmTMB(formula,fixed,unit="unit",lambda_constraint=list(unit=pins),silent=TRUE)
stopifnot(expect$opt$convergence == 0L)
emit(expect,"fixed-loadings","loadings")
