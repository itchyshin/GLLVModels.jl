# Rscript --vanilla twolevel_reports.R out replicated-gaussian.csv ordination-oracle-dir
library(gllvmTMB)
args <- commandArgs(TRUE)
dir.create(args[1L],recursive=TRUE,showWarnings=FALSE)
emit <- function(data,name) {
  write.table(data,file.path(args[1L],paste0(name,".tsv")),sep="\t",quote=FALSE,row.names=FALSE)
}
modern <- "responses" %in% getNamespaceExports("gllvmTMB")
helper <- if (modern) "responses" else "traits"
label <- if (modern) "response" else "trait"
base <- read.csv(args[2L])
base$b <- base$b + 1.2*sin(2.481*as.integer(substring(base$unit,2)))
rank_two <- read.delim(file.path(args[3L],"2-data.tsv"))
for (scenario in c("interior","boundary","rank2")) {
  rank <- if (scenario=="rank2") 2L else 1L
  sd <- switch(scenario,interior=.06,boundary=.6,rank2=.35)
  wide <- if (rank==2L) rank_two else base
  emit(wide,paste(scenario,"data",sep="-"))
  keys <- setdiff(names(wide),c("unit","unit_obs"))
  long <- do.call(rbind,lapply(keys,function(key) {
    data <- data.frame(unit=wide$unit,unit_obs=wide$unit_obs,value=wide[[key]],label=key)
    names(data)[4L] <- label
    data
  }))
  wf <- as.formula(sprintf("%s(%s) ~ 1 + latent(1|unit,d=%s,unique=TRUE) + latent(1|unit_obs,d=%s,unique=TRUE)",
                           helper,paste(keys,collapse=","),rank,rank))
  lf <- as.formula(sprintf("value ~ 0+%s + latent(0+%s|unit,d=%s,unique=TRUE) + latent(0+%s|unit_obs,d=%s,unique=TRUE)",
                           label,label,rank,label,rank))
  for (layout in c("wide","long")) {
    spec <- list(if (layout=="wide") wf else lf,if (layout=="wide") wide else long,
                 unit="unit",unit_obs="unit_obs",known_sigma_eps=sd,silent=TRUE,
                 control=gllvmTMBcontrol(n_init=1L,init_jitter=0,se=TRUE))
    if (layout=="long") spec[[label]] <- label
    fit <- do.call(gllvmTMB,spec)
    tag <- paste(scenario,layout,sep="-")
    save <- function(x,suffix) emit(x,paste(tag,suffix,sep="-"))
    save(data.frame(sd=sd,ll=as.numeric(suppressWarnings(logLik(fit)))),"fit")
    fixed <- predict(fit,re_form=~0)
    save(data.frame(response=keys,mean=fixed$est[match(keys,fixed[[fit$trait_col]])]),"fixed")
    save(data.frame(response=keys,Bsd=fit$report$sd_B,Wsd=fit$report$sd_W),"unique")
    save(data.frame(VP(fit),check.names=FALSE),"vp")
    save(extract_proportions(fit,format="long"),"proportions-long")
    save(extract_proportions(fit,format="wide",link_residual="none"),"proportions-wide")
    save(extract_residual_split(fit),"residual")
    save(data.frame(extract_Omega(fit)$Omega),"omega")
    save(data.frame(extract_Omega(fit,tiers="W",link_residual="none")$Omega),"omega-within")
    save(data.frame(R=extract_ICC_site(fit)),"icc")
    for (tier in c("unit","unit_obs")) {
      ord <- extract_ordination(fit,level=tier)
      save(data.frame(response=keys,ord$loadings),paste(tier,"loadings",sep="-"))
      save(data.frame(c2=extract_communality(fit,level=tier)),paste(tier,"communality",sep="-"))
      if (scenario=="interior") {
        save(extract_communality(fit,level=tier,ci=TRUE),paste(tier,"ci",sep="-"))
      }
      if (scenario=="rank2") {
        uncertainty <- ordination_uncertainty(fit,level=tier)
        stopifnot(all(is.finite(uncertainty$cov)),
                  max(abs(uncertainty$se-getLV(fit,level=tier,se=TRUE)$se))<1e-7)
        blocks <- do.call(rbind,lapply(seq_len(dim(uncertainty$cov)[3L]),function(i)
          as.vector(uncertainty$cov[,,i])))
        save(data.frame(key=ord$row_id,blocks),paste(tier,"score-covariance",sep="-"))
      }
    }
    if (scenario=="interior") save(extract_repeatability(fit),"repeatability")
  }
}
