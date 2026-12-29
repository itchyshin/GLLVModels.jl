suppressPackageStartupMessages(library(gllvmTMB))
args <- commandArgs(TRUE)
out <- args[[1L]]
axis <- if ("--responses" %in% args) "response" else "trait"
dir.create(out, showWarnings=FALSE, recursive=TRUE)
options(digits=17)
write_case <- function(x, name, header=TRUE) {
  write.table(x, file.path(out,paste0(name,".tsv")), sep="\t", row.names=FALSE,
              col.names=header, quote=FALSE)
}

set.seed(333L)
labels <- c("second","first","third")
groups <- sprintf("g%02d",1:52)
n <- length(groups)
K <- .72^abs(outer(seq_len(n),seq_len(n),"-"))
dimnames(K) <- list(groups,groups)
data <- expand.grid(label=factor(labels,levels=labels),
                    cluster=factor(groups,levels=groups),visit=1:2)
names(data)[1L] <- axis
data$unit <- paste0(data$cluster,"-",data$visit)
phy <- c(.65,.7,.8) * (matrix(rnorm(3L*n),3) %*% chol(K))
ordinary <- c(.65,.45,.6) * matrix(rnorm(3L*n),3)
phy <- phy + c(.9,-.8,.65) %o% as.numeric(t(chol(K)) %*% rnorm(n))
data$value <- (c(-.3,.55,.15) + phy + ordinary)[cbind(as.integer(data[[axis]]),
               as.integer(data$cluster))] + rnorm(nrow(data),sd=.3)
control <- gllvmTMBcontrol(optArgs=list(control=list(rel.tol=1e-8,x.tol=1e-8,
                                                  eval.max=4000L,iter.max=2500L)))
formula <- as.formula(sprintf(paste0("value ~ 0 + %s + ",
    "phylo_latent(cluster,d=1,unique=TRUE,vcv=K) + indep(0 + %s | cluster)"),axis,axis))

for (mode in c("indep","dep")) {
  diagonal <- mode == "indep"
  frame <- if (diagonal) data else data[data$visit == 1L,]
  if (!diagonal) frame$unit <- as.character(frame$cluster)
  options <- list(formula,frame,unit=if (diagonal) "unit" else "cluster",
                  cluster="cluster",control=control,silent=TRUE)
  options[[axis]] <- axis
  if (!diagonal) options$known_sigma_eps <- .3
  fit <- suppressWarnings(suppressMessages(do.call(gllvmTMB,options)))
  result <- if (diagonal) compare_indep_vs_two_psi(fit) else compare_dep_vs_two_psi(fit)
  stopifnot(fit$opt$convergence == 0L, result$alt_fit$opt$convergence == 0L,
            isTRUE(result$flag), result$threshold == .1,
            all(lengths(result$boundary) == 0L))
  if (diagonal) {
    refusal <- tryCatch(compare_dep_vs_two_psi(fit),error=identity)
    stopifnot(inherits(refusal,"gllvmTMB_two_psi_unit_cluster"))
  } else {
    stopifnot(fit$report$sigma_eps == .3, result$alt_fit$report$sigma_eps == .3,
              identical(result$joint$trait_names, labels))
  }
  write_case(data.frame(unit=frame$unit, response=as.character(frame[[axis]]),
                        cluster=as.character(frame$cluster), value=frame$value),
             paste0(mode,"-data"),FALSE)
  write_case(result$agreement,paste0(mode,"-agreement"))
  write_case(fit$report$sd_phy_diag,paste0(mode,"-joint-phy-sd"),FALSE)
  write_case(result$lrt,paste0(mode,"-lrt"))
  alternative <- result[[mode]]
  covariance <- function(component, side, label) {
    if (diagonal) {
      component <- setNames(as.vector(component),names(component))
      return(data.frame(row=names(component),col=names(component),value=unname(component),
                        side=side,component=label))
    }
    grid <- expand.grid(row=rownames(component),col=colnames(component))
    data.frame(grid,value=as.vector(component),side=side,component=label)
  }
  pieces <- lapply(c("joint","alternative"),function(side) {
    pair <- if (side == "joint") result$joint else alternative
    components <- names(pair)[grepl("^Sigma_", names(pair))]
    do.call(rbind,lapply(components,function(label) covariance(pair[[label]],side,label)))
  })
  write_case(do.call(rbind,pieces),paste0(mode,"-covariance"))
}
write_case(K,"kernel",FALSE)
