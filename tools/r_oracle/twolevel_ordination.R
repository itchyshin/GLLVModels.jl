# Rscript --vanilla twolevel_ordination.R out replicated-gaussian.csv
library(gllvmTMB)
args <- commandArgs(TRUE)
dir.create(args[1L],recursive=TRUE,showWarnings=FALSE)
emit <- function(data,name) {
  write.table(data,file.path(args[1L],paste0(name,".tsv")),sep="\t",quote=FALSE,row.names=FALSE)
}
modern <- "responses" %in% getNamespaceExports("gllvmTMB")
helper <- if (modern) "responses" else "traits"
label <- if (modern) "response" else "trait"
rank_one <- read.csv(args[2L])
rank_one$b <- rank_one$b + 1.2*sin(2.481*as.integer(substring(rank_one$unit,2)))

rank_two_fixture <- function() {
  set.seed(921L)
  p <- 6L
  n_unit <- 32L
  n_record <- 4L*n_unit
  unit_id <- rep(seq_len(n_unit),each=4L)
  B <- cbind(c(.9,.2,-.34,.44,.39,.21),c(0,.98,.21,-.30,.34,.7))
  W <- cbind(c(.55,-.36,.29,.47,-.22,.66),c(0,.70,-.65,.52,.17,-.41))
  error <- matrix(rnorm(p*n_record),p,n_record)
  unit <- B%*%matrix(rnorm(2*n_unit),2,n_unit)+.55*matrix(rnorm(p*n_unit),p,n_unit)
  within <- W%*%matrix(rnorm(2*n_record),2,n_record)+.62*matrix(rnorm(p*n_record),p,n_record)
  Y <- matrix(rep(seq_len(p)/2,n_record),p,n_record)+unit[,unit_id]+within+.35*error
  out <- data.frame(unit=sprintf("u%03d",unit_id),unit_obs=sprintf("o%03d",seq_len(n_record)),t(Y))
  names(out)[2+seq_len(p)] <- letters[seq_len(p)]
  out
}
rank_two <- rank_two_fixture()
for (rank in 1:2) {
  wide <- if (rank == 1L) rank_one else rank_two
  emit(wide,paste0(rank,"-data"))
  keys <- setdiff(names(wide),c("unit","unit_obs"))
  sd <- if (rank==1L) .001*sd(as.matrix(wide[keys])) else .35
  # Deliberately separate reference factor order from the physical data order.
  if (rank==2L) {
    wide$unit <- factor(wide$unit,levels=rev(sort(unique(wide$unit))))
    wide$unit_obs <- factor(wide$unit_obs,levels=rev(sort(unique(wide$unit_obs))))
  }
  long <- do.call(rbind,lapply(keys,function(key) {
    x <- data.frame(unit=wide$unit,unit_obs=wide$unit_obs,value=wide[[key]],label=key)
    names(x)[4L] <- label
    x
  }))
  wf <- as.formula(sprintf("%s(%s) ~ 1 + latent(1|unit,d=%s,unique=TRUE) + latent(1|unit_obs,d=%s,unique=TRUE)",
                           helper,paste(keys,collapse=","),rank,rank))
  lf <- as.formula(sprintf(paste0("value ~ 0+%s + latent(0+%s|unit,d=%s,unique=TRUE)",
                                  " + latent(0+%s|unit_obs,d=%s,unique=TRUE)"),
                           label,label,rank,label,rank))
  for (layout in c("wide","long")) {
    spec <- list(if (layout=="wide") wf else lf,if (layout=="wide") wide else long,
                 unit="unit",unit_obs="unit_obs",known_sigma_eps=sd,silent=TRUE,
                 control=gllvmTMBcontrol(n_init=1L,init_jitter=0,se=rank==1L))
    if (layout=="long") spec[[label]] <- label
    fit <- do.call(gllvmTMB,spec)
    tag <- paste(rank,layout,sep="-")
    emit(data.frame(sd=sd,ll=as.numeric(suppressWarnings(logLik(fit)))),paste0(tag,"-fit"))
    fixed <- predict(fit,re_form=~0)
    emit(data.frame(response=keys,mean=fixed$est[match(keys,fixed[[fit$trait_col]])]),
         paste0(tag,"-fixed"))
    emit(data.frame(response=keys,Bsd=fit$report$sd_B,Wsd=fit$report$sd_W),paste0(tag,"-unique"))
    for (tier in c("unit","unit_obs")) {
      ord <- extract_ordination(fit,level=tier)
      stopifnot(identical(ord$scores,extract_latent_scores(fit,level=tier)),
                identical(ord$scores,getLV(fit,level=tier)),
                identical(ord$loadings,suppressMessages(getLoadings(fit,level=tier))),
                identical(ord$loadings,suppressMessages(extract_loadings(fit,level=tier))),
                all(extract_ordination(fit,level=tier,component="mean")$scores==0))
      emit(data.frame(key=ord$row_id,ord$scores),paste(tag,tier,"scores",sep="-"))
      emit(data.frame(response=rownames(ord$loadings),ord$loadings),paste(tag,tier,"loadings",sep="-"))
      if (rank==1L) {
        out <- getLV(fit,level=tier,se=TRUE)
        stopifnot(identical(out$scores,ord$scores),all(is.finite(out$se)))
        emit(data.frame(key=rownames(out$se),out$se),paste(tag,tier,"se",sep="-"))
      } else {
        for (method in c("varimax","promax")) {
          rotated_scores <- getLV(fit,level=tier,rotate=method)
          rotated_loadings <- getLoadings(fit,level=tier,rotate=method)
          rotated_fit <- rotated_scores %*% t(rotated_loadings)
          stopifnot(max(abs(rotated_fit-ord$scores %*% t(ord$loadings)))<1e-10)
          emit(data.frame(key=rownames(rotated_scores),rotated_scores),
               paste(tag,tier,method,"scores",sep="-"))
          emit(data.frame(response=rownames(rotated_loadings),rotated_loadings),
               paste(tag,tier,method,"loadings",sep="-"))
        }
        stopifnot(inherits(try(getLV(fit,level=tier,rotate="varimax",se=TRUE),silent=TRUE),"try-error"))
      }
    }
  }
}
