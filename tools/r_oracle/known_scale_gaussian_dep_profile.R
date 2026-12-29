# Seeded fixed-mean interval and readiness oracle for the known-SD Gaussian unit fit.
library(gllvmTMB)
args <- commandArgs(TRUE)
if (length(args) != 2L) stop("Usage: known_scale_gaussian_dep_profile.R INPUT.csv OUTPUT")
wide <- read.csv(args[[1]])
out <- args[[2]]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
helper <- if ("responses" %in% getNamespaceExports("gllvmTMB")) "responses" else "traits"
label <- if (helper=="responses") "response" else "trait"
names(wide)[names(wide)=="id"] <- "unit"
labels <- letters[1:4]
long <- do.call(rbind, lapply(labels,function(x) {
  data <- data.frame(unit=wide$unit,value=wide[[x]])
  data[[label]] <- x
  data
}))
long <- long[rev(seq_len(nrow(long))),]

emit <- function(key, value, header=FALSE) {
  write.table(value,file.path(out,paste0(key,".tsv")),sep="\t",row.names=FALSE,
              col.names=header,quote=FALSE,na="NA")
}
fw <- as.formula(sprintf("%s(a,b,c,d) ~ 1 + dep(1 | unit)",helper))
fl <- as.formula(sprintf("value ~ 0 + %s + dep(0 + %s | unit)",label,label))

selected <- c("b_fix[4]", "b_fix[2]", "b_fix[2]")
for (layout in c("wide","long")) {
  for (scenario in c("interior","floor","skipped")) {
    sd <- if (scenario=="floor") .65 else .30
    control <- gllvmTMBcontrol(optimizer="optim", se=scenario!="skipped",
                             optArgs=list(method="BFGS",control=list(reltol=1e-13)))
    request <- list(if (layout=="wide") fw else fl, if (layout=="wide") wide else long,
                    unit="unit",known_sigma_eps=sd,control=control)
    if (layout=="long") request[[label]] <- label
    fit <- do.call(gllvmTMB,request)
    key <- paste(layout,scenario,sep="-")
    emit(paste0(key,"-targets"),profile_targets(fit),TRUE)
    emit(paste0(key,"-ready"),profile_targets(fit,ready_only=TRUE),TRUE)
    stopifnot(!any(grepl("sigma_eps",profile_targets(fit)$parm,fixed=TRUE)))
    interval <- confint(fit,parm=selected,level=.9)
    stopifnot(identical(rownames(interval),c("b_fix[2]","b_fix[4]")))
    emit(paste0(key,"-profile"),interval)
    if (scenario=="skipped") {
      err <- tryCatch(confint(fit,parm=selected,method="wald",level=.9),error=conditionMessage)
      stopifnot(is.character(err),grepl("standard errors",err,fixed=TRUE))
    } else {
      emit(paste0(key,"-wald"),confint(fit,parm=selected,method="wald",level=.9))
      numeric <- confint(fit,parm=c(4,2,2),method="wald",level=.9)
      emit(paste0(key,"-numeric"),cbind(rownames(numeric),numeric))
      emit(paste0(key,"-default-wald"),confint(fit,method="wald",level=.9))
    }
  }
}
# A separate direct Gaussian maximum with the scatter eigenvalue floor.
Y <- as.matrix(wide[labels])
n <- nrow(Y)
S <- crossprod(sweep(Y,2,colMeans(Y))) / n
for (i in c(2L,4L)) {
  floor <- .65^2
  value <- function(d) {
    eg <- eigen(S+tcrossprod(d),symmetric=TRUE,only.values=TRUE)$values
    v <- pmax(eg,floor)
    sum(log(v)+eg/v)
  }
  optimum <- value(rep(0,ncol(Y)))
  profile <- function(delta) {
    setup <- function(x) append(x,delta,after=i-1L)
    start <- S[-i,i]/S[i,i]*delta
    opt <- optim(start,function(x)value(setup(x)),method="BFGS",
                 control=list(reltol=1e-14,ndeps=rep(1e-5,length(start))))
    stopifnot(opt$convergence==0L)
    n*(opt$value-optimum)
  }
  points <- c(.07,.20,.5)
  emit(paste0("floor-moved-",i),cbind(points,vapply(points,profile,numeric(1))))
  cutoff <- qchisq(.9,1)
  radius <- uniroot(function(x)profile(x)-cutoff,c(0,1),tol=1e-11)$root
  emit(paste0("floor-exact-",i),t(colMeans(Y)[i]+c(-radius,radius)))
}
