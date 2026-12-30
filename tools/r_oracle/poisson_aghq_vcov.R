# Arguments: counts.csv, output directory, R library, pin or candidate.
args <- commandArgs(TRUE)
suppressPackageStartupMessages(library(gllvmTMB,lib.loc=args[3]))
base <- read.csv(args[1])
order <- c("t3","t1","t2")
formula <- if (args[4] == "pin") traits(t3,t1,t2) ~ 1 + latent(1|unit,d=1,unique=FALSE) else
                               responses(t3,t1,t2) ~ 1 + latent(1|unit,d=1,unique=FALSE)
for (scenario in c("complete","masked")) {
    wide <- base
    if (scenario == "masked") {
        wide$t2[3] <- wide$t1[6] <- NA
        wide[nrow(wide),1:3] <- NA
    }
    fit <- gllvmTMB(formula,wide,unit="unit",family=poisson(),
                    control=gllvmTMBcontrol(aghq=15L,aghq_ridge=Inf,se=FALSE),
                    missing=miss_control(response="include"))
    stopifnot(isTRUE(fit$aghq$used), isTRUE(fit$aghq$converged), !isTRUE(fit$aghq$nested_poisson))
    absent <- tryCatch(vcov(fit),error=conditionMessage)
    stopifnot(is.character(absent),grepl("standard errors",absent,fixed=TRUE))
    restored <- standard_errors(fit)
    stopifnot(identical(restored$opt$par,fit$opt$par),is.null(fit$sd_report))
    values <- vcov(restored)
    correlations <- vcov(restored,corr=TRUE)
    names <- sub("^(trait|response)","",rownames(values))
    stopifnot(identical(names,order),identical(rownames(values),colnames(values)),
              identical(dimnames(correlations),dimnames(values)),all(is.finite(values)),
              max(abs(correlations-cov2cor(values))) < 1e-15,
              max(abs(values[upper.tri(values)])) > 1e-4)
    for (kind in c("covariance","correlation")) {
        matrix <- if (kind == "covariance") values else correlations
        out <- expand.grid(response=names, other=names, stringsAsFactors=FALSE)
        out$value <- as.numeric(matrix)
        write.table(out,file.path(args[2],paste0(scenario,"-",kind,".tsv")),sep="\t",
                    row.names=FALSE,quote=FALSE)
    }
    cat(scenario, "observations", nobs(fit), "order", names, "\n")
}
