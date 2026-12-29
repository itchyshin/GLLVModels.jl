library(gllvmTMB)
args <- commandArgs(TRUE)
set.seed(1227)
n <- 24L
unit <- sprintf("u%02d", seq_len(n))
p <- 3L
a <- seq_len(n)
cor <- 0.75^abs(outer(a,a,"-"))
# Nonconstant diagonal exposes whether each accessor reports loading-space
# covariance or scales it by provider diagonal.
size <- rep(c(0.8,1.2,1.4),length.out=n)
K <- cor * outer(size,size)
dimnames(K) <- list(unit,unit)
loadings <- c(.8,.5,-.75)
phy <- drop(t(chol(K)) %*% rnorm(n))
y <- c(.4,1,-.7)+tcrossprod(loadings,phy)+matrix(rnorm(p*n,sd=.4),p,n)
df <- data.frame(unit=rep(unit,each=p),trait=factor(rep(c("c","a","b"),n),levels=c("c","a","b")),value=as.numeric(y))
f <- gllvmTMB(value ~ 0+trait+phylo_latent(unit,d=1,vcv=K),
              data=df,unit="unit",trait="trait",control=gllvmTMBcontrol(se=FALSE))
auto <- extract_Omega(f)
phy_cov <- suppressMessages(extract_Sigma(f,level="phy",part="total",link_residual="none"))$Sigma
stopifnot(f$opt$convergence==0,identical(auto$tiers_used,"phy"),identical(auto$Omega,phy_cov))

stopifnot(max(abs(auto$Omega-tcrossprod(f$report$Lambda_phy))) < 1e-12)
save <- function(a, file) write.table(a,file.path(args[2],file),sep="\t",quote=FALSE,row.names=FALSE)
emit <- function(fit, scenario, key, tiers, link="auto") {
  a <- extract_Omega(fit,tiers=tiers,link_residual=link)
  g <- expand.grid(row=rownames(a$Omega),column=colnames(a$Omega),stringsAsFactors=FALSE)
  save(cbind(g,covariance=as.vector(a$Omega),correlation=as.vector(a$R_Omega)),paste0(scenario,"-",key,".tsv"))
  writeLines(c(paste(a$tiers_used,collapse=","),a$note),file.path(args[2],paste0(scenario,"-",key,".txt")))
  if (!is.null(a$residual_split)) stopifnot(all(a$residual_split$sigma2_total==0))
}
write.csv(y,file.path(args[2],"phy-y.csv"),row.names=FALSE)
write.csv(K,file.path(args[2],"phy-K.csv"),row.names=FALSE)
for (key in c("auto","phy","B","W","repeat")) {
  tiers <- switch(key,auto=NULL,"repeat"=c("phy","W","phy"),key)
  emit(f,"phy",key,tiers)
}
save(data.frame(loglik=as.numeric(logLik(f))),"phy-fit.tsv")

data <- read.csv(file.path(args[1],"long.csv"))
K <- as.matrix(read.csv(file.path(args[1],"kernel.csv")))
rownames(K) <- colnames(K)
ctl <- gllvmTMBcontrol(se=FALSE,optArgs=list(control=list(rel.tol=1e-12,sing.tol=1e-12,x.tol=1e-12)))
forms <- list(
  latent=value~0+trait+x+kernel_latent(cluster,K=K,d=2,name="cross"),
  dependent=value~0+trait+x+kernel_dep(cluster,K=K,name="cross"),
  independent=value~0+trait+x+kernel_indep(cluster,K=K,name="cross",rho=0.55)
)
for (key in names(forms)) {
  fit <- gllvmTMB(forms[[key]],data,unit="unit",trait="trait",control=ctl)
  stopifnot(fit$opt$convergence==0L)
  for (select in c("auto","phy","cross","B","W","repeat","none")) {
    tiers <- switch(select,auto=NULL,"repeat"=c("cross","phy","cross"),none="cross",select)
    emit(fit,key,select,tiers,if (select=="none") "none" else "auto")
  }
  stopifnot(inherits(try(extract_Omega(fit,tiers="absent"),silent=TRUE),"try-error"))
  save(data.frame(loglik=as.numeric(logLik(fit))),paste0(key,"-fit.tsv"))
}
