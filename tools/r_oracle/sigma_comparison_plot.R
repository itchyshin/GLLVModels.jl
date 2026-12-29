library(gllvmTMB)
library(ggplot2)
args <- commandArgs(TRUE)
out <- args[[1L]]
input <- read.csv(args[[2L]])
wide <- if ("--responses" %in% args) "responses" else "traits"
form <- as.formula(sprintf("%s(a,b,c) ~ 1 + latent(1 | id, d=1, unique=FALSE)", wide))
fit <- gllvmTMB(form, input, unit="id")
stopifnot(fit$opt$convergence == 0)
truth <- matrix(c(2, .23, -.34, .23, 1, .41, -.34, .41, 3), 3,
                dimnames=list(c("c","b","a"),c("c","b","a")))
emit <- function(data, name) {
  write.table(data, file.path(out,paste0(name,".tsv")), sep="\t", quote=FALSE, row.names=FALSE)
}
save_plot <- function(p, name) {
  d <- attr(p, "gllvmTMB_data")
  names <- c("trait_i","trait_j","estimate","truth","error","abs_error",
             ".facet",".pair_label",".error_sign",".can_compare",".y")
  emit(d[,names], paste0(name,"-rows"))
  b <- ggplot_build(p)$data
  emit(b[[2L]][,c("x","y","xend","yend")], paste0(name,"-segments"))
  emit(b[[3L]][,c("x","y")], paste0(name,"-points"))
  ggsave(file.path(out,paste0(name,".png")),p,width=7,height=4,dpi=100)
}
save_plot(plot_Sigma_comparison(fit,truth), "fit-difference")
save_plot(plot_Sigma_comparison(fit,truth,measure="correlation",style="scatter"),
          "fit-scatter")
rows <- data.frame(trait_i=c("a","b","a","c","b"),trait_j=c("b","c","c","c","a"),
                   estimate=c(.2,-.5,NA,1,.3),truth=c(.1,-.2,.2,1,.2),
                   level=c("unit","phy","unit","phy","phy"),
                   comparison=c("A","B","A","B","B"))
rows$error <- rows$estimate - rows$truth
rows$abs_error <- abs(rows$error)
rows$comparison_status <- ifelse(is.finite(rows$error),"compared","missing")
for (which in c("level","comparison","none")) {
  save_plot(plot_Sigma_comparison(rows,facet=which,sort="truth",include_diagonal=TRUE),
            paste0("table-",which))
}
stopifnot(inherits(try(plot_Sigma_comparison(rows[3L,]),silent=TRUE),"try-error"))
cat("Pinned fitted comparison plots, row data and rendered layers passed.\n")
