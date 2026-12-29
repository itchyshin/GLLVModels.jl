suppressPackageStartupMessages(library(gllvmTMB))
args <- commandArgs(TRUE)
out <- args[[1L]]
helper <- if ("--responses" %in% args) "responses" else "traits"
options(digits=17)
write_case <- function(value, name) {
    write.table(value, file.path(out, paste0(name, ".tsv")),
                sep="\t", row.names=FALSE, col.names=FALSE, quote=FALSE)
}

set.seed(624L)
n <- 100L
z <- rnorm(n)
data <- data.frame(unit=seq_len(n), a=0.5+0.8*z+rnorm(n,sd=.45),
                   b=-.3+0.5*z+rnorm(n,sd=.65), c=1-.65*z+rnorm(n,sd=.35))
f <- as.formula(paste0(helper, "(a,b,c) ~ 1 + latent(1 | unit, d=1, unique=FALSE)"))
for (name in c("ordered","reversed")) {
    if (name == "reversed") data <- data[rev(seq_len(n)), ]
    write_case(data,name)
    fit <- gllvmTMB(f,data,unit="unit",family=gaussian(),
                    control=gllvmTMBcontrol(se=FALSE),silent=TRUE)
    stopifnot(fit$opt$convergence==0L)
    warned <- character()
    report <- withCallingHandlers(
        bootstrap_Sigma(fit,n_boot=8L,level="unit",what=c("Sigma","R","communality"),
                        conf=.8,seed=19L,progress=FALSE,keep_draws=TRUE),
        warning=function(w) { warned <<- c(warned,conditionMessage(w)); invokeRestart("muffleWarning") }
    )
    stopifnot(any(grepl("cannot deliver",warned)), report$n_failed == 0L,
              identical(report$level,"B"), length(report$draws)==8L)
    write_case(c(as.numeric(logLik(fit)),report$n_failed,report$coverage_ceiling,report$conf),
               paste0(name,"-summary"))
    for (key in names(report$point_est)) {
        for (source in c("point_est","ci_lower","ci_upper","n_effective")) {
            x <- report[[source]][[key]]
            if (!is.null(x)) write_case(x,paste(name,source,key,sep="-"))
        }
        width <- length(report$point_est[[key]])
        values <- vapply(report$draws,function(draw) as.numeric(draw[[key]]),numeric(width))
        write_case(values,paste(name,"draws",key,sep="-"))
    }
    write_case(simulate(fit,nsim=8L,seed=19L),paste0(name,"-simulated"))
}
