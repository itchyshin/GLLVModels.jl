library(gllvmTMB)
argv <- commandArgs(TRUE)
out <- argv[1L]
candidate <- "--responses" %in% argv
dir.create(out, recursive=TRUE, showWarnings=FALSE)
set.seed(418L)
n <- 60L
z <- rnorm(n)
data <- data.frame(unit=seq_len(n), a=.20+.75*z+rnorm(n,sd=.5),
                   b=-.1-.62*z+rnorm(n,sd=.5), c=.9+.45*z+rnorm(n,sd=.5))
options(digits=17)
write.table(data,file.path(out,"gaussian-data.tsv"),sep="\t",row.names=FALSE)
helper <- if (candidate) "responses" else "traits"
options(digits=17)
for (rank in 0:2) {
    formula <- as.formula(paste0(helper,"(a,b,c) ~ 1", if (rank) sprintf(" + latent(1 | unit,d=%d,unique=FALSE)",rank) else ""))
    fit <- suppressMessages(suppressWarnings(gllvmTMB(formula,data,unit="unit",
                                    control=gllvmTMBcontrol(se=FALSE))))
    stopifnot(fit$opt$convergence==0L)
    p <- fit$opt$par
    b <- which(names(p)=="b_fix")
    stopifnot(length(b)==3)
    contrast <- numeric(length(p))
    contrast[b[1:2]] <- c(1,-1)
    rows <- list(
      mean_default=tmbprofile_wrapper(fit,name="b_fix"),
      mean_abs_index=tmbprofile_wrapper(fit,name=b[2L],level=.9),
      mean_block_index=tmbprofile_wrapper(fit,name="b_fix",which=2L,level=.9),
      residual_sd=tmbprofile_wrapper(fit,name="log_sigma_eps",level=.9,transform=exp),
      contrast=tmbprofile_wrapper(fit,lincomb=contrast,level=.9),
      bounded=tmbprofile_wrapper(fit,name="b_fix",level=.9,parm.range=p[b[1]]+c(-.05,.05)),
      one_side=tmbprofile_wrapper(fit,name="b_fix",level=.9,parm.range=c(-Inf,p[b[1]]+.05)),
      tight_budget=tmbprofile_wrapper(fit,name="b_fix",level=.9,ytol=.05),
      step_middle=tmbprofile_wrapper(fit,name="b_fix",level=.9,ystep=.05),
      step_small=tmbprofile_wrapper(fit,name="b_fix",level=.9,ystep=.005))
    result <- data.frame(case=names(rows),do.call(rbind,rows),row.names=NULL)
    stopifnot(identical(rows$mean_abs_index,rows$mean_block_index),
              is.na(rows$bounded[["lower"]]),is.na(rows$bounded[["upper"]]),
              is.finite(rows$one_side[["lower"]]),is.na(rows$one_side[["upper"]]))
    write.table(result,file.path(out,paste0("rank",rank,"-bounds.tsv")),sep="\t",row.names=FALSE)
    write.table(data.frame(name=names(p),coordinate=unname(p)),file.path(out,paste0("rank",rank,"-coords.tsv")),
                sep="\t",row.names=FALSE)
}

response <- if (candidate) "response" else "trait"
long <- data.frame(unit=rep(data$unit,each=3L),
                   value=as.vector(t(as.matrix(data[c("a","b","c")]))) )
long[[response]] <- factor(rep(c("a","b","c"),nrow(data)),levels=c("a","b","c"))
long_formula <- as.formula(sprintf("value ~ 0 + %s + latent(0 + %s | unit,d=1,unique=FALSE)",
                                    response,response))
call <- list(long_formula,long,unit="unit",control=gllvmTMBcontrol(se=FALSE))
call[[response]] <- response
long_fit <- suppressMessages(suppressWarnings(do.call(gllvmTMB,call)))
stopifnot(long_fit$opt$convergence==0)
long_bound <- tmbprofile_wrapper(long_fit,name="b_fix",level=.9)
write.table(as.data.frame(as.list(long_bound)),file.path(out,"long-bounds.tsv"),
            sep="\t",row.names=FALSE)
writeLines(format(as.numeric(logLik(long_fit)),digits=17), file.path(out,"long-ll.txt"))
