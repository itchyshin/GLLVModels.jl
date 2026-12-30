suppressPackageStartupMessages(library(gllvmTMB))
suppressPackageStartupMessages(library(ggplot2))
invisible(TMB::openmp(1))
args <- commandArgs(TRUE)
src <- args[[1L]]
dest <- args[[2L]]
policy <- args[[3L]]
stopifnot(as.character(packageVersion("gllvmTMB"))=="0.9.3",
          ("responses" %in% getNamespaceExports("gllvmTMB")) == (policy=="naming"))
rd <- function(f) as.matrix(read.csv(file.path(src,f),header=FALSE))
Y <- rd("Y.csv"); locs <- rd("locs.csv"); nodes <- rd("nodes.csv"); tris <- rd("tris.csv")
p <- nrow(Y); n <- ncol(Y)
fm <- fmesher::fm_rcdt_2d_inla(loc=nodes,tv=tris,extend=FALSE,refine=FALSE,delaunay=FALSE)
stopifnot(max(abs(fm$loc[,1:2]-nodes))<1e-12, identical(as.integer(fm$graph$tv),as.integer(tris)))
traits <- paste0("t",seq_len(p))
df <- data.frame(value=as.vector(Y), response=factor(rep(traits,times=n),levels=traits),
                 unit=factor(rep(paste0("s",seq_len(n)),each=p)),
                 lon=rep(locs[,1],each=p),lat=rep(locs[,2],each=p))
mesh <- gllvmTMB::make_mesh(df,c("lon","lat"),mesh=fm)
fit_one <- function(form) {
  call <- list(formula=form,data=df,unit="unit",family=stats::gaussian(),mesh=mesh,
               control=gllvmTMB::gllvmTMBcontrol(se=FALSE),silent=TRUE)
  call[[if (policy=="pin") "trait" else "response"]] <- "response"
  fit <- do.call(gllvmTMB::gllvmTMB,call)
  stopifnot(fit$opt$convergence==0)
  fit
}
err <- tryCatch(plot_anisotropy2(NULL,model=TRUE),error=identity)
stopifnot(inherits(err,"error"),grepl("must be 1",conditionMessage(err),fixed=TRUE))
err <- tryCatch(plot_anisotropy(NULL,return_data=1),error=identity)
stopifnot(inherits(err,"error"),grepl("logical value",conditionMessage(err),fixed=TRUE))
for (kind in c("latent","indep")) {
  # Both R builds require the literal spatial marker in this bar.
  label <- "trait"
  suffix <- if (kind=="latent") ", d=1" else ""
  form <- as.formula(sprintf("value ~ 0 + response + spatial_%s(0 + %s | coords%s)",kind,label,suffix))
  fit <- fit_one(form)
  coords <- plot_anisotropy(fit,return_data=TRUE)
  g <- plot_anisotropy(fit)
  built <- ggplot_build(g)
  stopifnot(inherits(g,"ggplot"), identical(g$coordinates$ratio,1),
            identical(built$data[[1L]]$x,coords$x),identical(built$data[[1L]]$y,coords$y),
            all(built$data[[2L]]$yintercept==0),all(built$data[[3L]]$xintercept==0),
            g$labels$x=="lon",g$labels$y=="lat",
            grepl("anisotropy is not estimated",g$labels$subtitle,fixed=TRUE))
  ggsave(file.path(dest,paste0(kind,"-gg.png")),g,width=9,height=5,dpi=110)
  grDevices::png(file.path(dest,paste0(kind,"-base.png")),width=660,height=550,res=110,type="cairo")
  response <- withVisible(plot_anisotropy2(fit))
  units <- diff(graphics::par("usr")[1:2])/graphics::par("pin")[1:2]
  units[2] <- diff(graphics::par("usr")[3:4])/graphics::par("pin")[2L]
  invisible(grDevices::dev.off())
  base <- response$value
  stopifnot(!response$visible,identical(base$data,coords),identical(base$H,diag(2)),
            identical(base$anisotropy_estimated,FALSE),
            abs(units[1]-units[2])<1e-12*max(units),nrow(coords)==361L,
            max(abs(sqrt(coords$x^2+coords$y^2)-base$range))<1e-12,
            identical(unname(base$range),sqrt(8)/base$kappa))
  previous_options <- options(digits=17)
  write.table(cbind(coords$x,coords$y,coords$theta),file.path(dest,paste0(kind,"-geometry.tsv")),
              col.names=FALSE,row.names=FALSE,sep="\t")
  write.table(matrix(c(as.numeric(logLik(fit)),base$kappa,base$range),nrow=1),
              file.path(dest,paste0(kind,"-fit.tsv")),col.names=FALSE,row.names=FALSE,sep="\t")
  cat(kind, "logLik",as.numeric(logLik(fit)), "kappa",base$kappa,
      "radius",base$range,"base units per inch",units,"points",nrow(coords),"\n")
  options(previous_options)
}
