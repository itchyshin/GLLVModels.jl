# Arguments: counts.csv, output directory, R library, pin or candidate.
args <- commandArgs(TRUE)
suppressPackageStartupMessages(library(gllvmTMB,lib.loc=args[3]))
base <- read.csv(args[1])
formula <- if (args[4] == "pin") traits(t1,t2,t3) ~ 1 + latent(1|unit,d=1,unique=FALSE) else
                               responses(t1,t2,t3) ~ 1 + latent(1|unit,d=1,unique=FALSE)
keys <- sprintf("b_fix[%d]",1:3)
for (scenario in c("complete","masked")) {
    wide <- base
    if (scenario == "masked") {
        wide$t2[3] <- wide$t1[6] <- NA
        wide[nrow(wide),1:3] <- NA
    }
    run <- function(se) gllvmTMB(formula,wide,unit="unit",family=poisson(),
                                control=gllvmTMBcontrol(aghq=15L,aghq_ridge=Inf,se=se),
                                missing=miss_control(response="include"))
    fit <- run(TRUE)
    point <- run(FALSE)
    stopifnot(isTRUE(fit$aghq$used), isTRUE(fit$aghq$converged),
              isTRUE(point$aghq$used), isTRUE(point$aghq$converged),
              identical(fit$opt$par, point$opt$par))
    refusal <- tryCatch(confint(point, parm=keys, method="wald", level=0.90),
                        error=conditionMessage)
    stopifnot(is.character(refusal), grepl("standard errors",refusal,fixed=TRUE))
    before <- point$opt$par
    delayed <- standard_errors(point)
    stopifnot(identical(before,delayed$opt$par),is.null(point$sd_report))
    immediate <- confint(fit,parm=keys,method="wald",level=0.90)
    recovered <- confint(delayed,parm=keys,method="wald",level=0.90)
    stopifnot(identical(rownames(immediate),keys), identical(rownames(recovered),keys),
              max(abs(immediate-recovered)) < 1e-8)
    estimate <- as.numeric(fit$opt$par[which(names(fit$opt$par)=="b_fix")])
    stopifnot(length(estimate)==3L, max(abs(estimate-rowMeans(recovered))) < 1e-12)
    out <- data.frame(term=keys,estimate=estimate,lower=recovered[,1],upper=recovered[,2],
                      se=(recovered[,2]-recovered[,1])/(2*qnorm(0.95)))
    write.table(out,file.path(args[2],paste0(scenario,".tsv")),sep="\t",row.names=FALSE,quote=FALSE)
    cat(scenario, "deferred / immediate Wald gap", max(abs(immediate-recovered)), "\n")
}
