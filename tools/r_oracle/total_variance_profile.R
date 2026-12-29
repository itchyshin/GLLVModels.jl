library(gllvmTMB)
args <- commandArgs(TRUE)
base <- read.csv(args[[1]])
out <- args[[2]]
dir.create(out,recursive=TRUE,showWarnings=FALSE)
wide <- if ("--responses" %in% args) "responses" else "traits"
driver <- function(dat,tag,rhs,idx,level,missing=miss_control()) {
  labels <- setdiff(names(dat),"id")
  form <- as.formula(sprintf("%s(%s) ~ 1 + %s",wide,paste(labels,collapse=","),rhs))
  control <- gllvmTMBcontrol(se=TRUE,optimizer="optim",optimizer_passes=4L,
      optArgs=list(method="BFGS",control=list(reltol=1e-15,maxit=2000)))
  fit <- suppressMessages(suppressWarnings(gllvmTMB(form,dat,unit="id",missing=missing,control=control)))
  stopifnot(fit$opt$convergence==0L)
  reported <- profile_ci_total_variance(fit,trait_idx=idx,level=level)
  diagonal <- extract_Sigma_table(fit,entries="diag")
  stopifnot(identical(reported$trait,diagonal$trait_i[idx]),
            isTRUE(all.equal(reported$estimate,diagonal$estimate[idx],tolerance=1e-12)),
            all(reported$interval_status %in% c("route-only","none")))
  write.table(reported,file.path(out,paste0(tag,"-profile.tsv")),row.names=FALSE,sep="\t",quote=FALSE)
  write.table(dat,file.path(out,paste0(tag,"-input.tsv")),row.names=FALSE,sep="\t",quote=FALSE)
  writeLines(sprintf("%.17g",as.numeric(logLik(fit))),file.path(out,paste0(tag,"-loglik.txt")))
  fit
}
rank1 <- driver(base,"rank1","latent(1 | id,d=1,unique=TRUE)",c(3L,1L,3L),.90)
driver(base,"common","indep(1 | id,common=TRUE)",c(2L,1L),.95)
set.seed(1230)
n <- 240L
loadings <- matrix(c(.8,-.5,.3,.1,.6, 0,.6,-.5,.2,.4),5L,2L)
Y <- loadings %*% matrix(rnorm(2L*n),2L,n) + sqrt(c(.8,.9,.42,.7,.58)) *
    matrix(rnorm(5L*n),5L,n)
Y <- sweep(Y,1L,c(1,-1,.1,.8,1.1),"+")
masked <- data.frame(id=seq_len(n),as.data.frame(t(Y)))
names(masked)[-1L] <- letters[1:5]
masked[seq(3L,n,by=11L),"a"] <- NA_real_
masked[seq(7L,n,by=12L),"c"] <- NA_real_
driver(masked,"masked","latent(1 | id,d=2,unique=TRUE)",c(4L,1L),.90,
       missing=miss_control(response="include"))
for (tier in c("unit_obs","phy")) {
  error <- tryCatch(profile_ci_total_variance(rank1,tier=tier,trait_idx=1),error=conditionMessage)
  stopifnot(is.character(error),grepl("need a latent and/or diagonal",error,fixed=TRUE))
}
label_warn <- FALSE
legacy <- withCallingHandlers(
  profile_ci_total_variance(rank1,tier="B",trait_idx=3L,level=.9),
  warning=function(w){ label_warn <<- grepl("deprecated",conditionMessage(w)); invokeRestart("muffleWarning") })
stopifnot(label_warn,identical(legacy$tier,"unit"))
bare <- suppressMessages(gllvmTMB(as.formula(sprintf("%s(a,b,c) ~ 1 + latent(1 | id,d=1,unique=FALSE)",wide)),
                                  base,unit="id"))
error <- tryCatch(profile_ci_total_variance(bare,trait_idx=1),error=conditionMessage)
stopifnot(is.character(error),grepl("need the diagonal component",error,fixed=TRUE))
