# Arguments: counts.csv, output directory, R library, pin or candidate.
args <- commandArgs(TRUE)
suppressPackageStartupMessages(library(gllvmTMB,lib.loc=args[3]))
base <- read.csv(args[1])
labels <- c("t1","t2","t3")
legacy <- args[4] == "pin"
nsim <- 3L
seed <- 384L
for (layout in c("wide","long")) {
    wide <- base
    wide$unit <- factor(wide$unit,levels=rev(wide$unit))
    if (layout == "long") {
        wide$t2[3] <- wide$t1[6] <- NA
        wide[nrow(wide),labels] <- NA
    }
    long <- data.frame(unit=rep(wide$unit,length(labels)),
                       response=factor(rep(labels,each=nrow(wide)),levels=labels),
                       value=unlist(wide[labels],use.names=FALSE))
    long <- long[rev(seq_len(nrow(long))),]
    ctl <- gllvmTMBcontrol(aghq=15L,aghq_ridge=Inf,se=FALSE)
    missing <- miss_control(response="include")
    if (layout == "wide") {
        formula <- if (legacy) traits(t1,t2,t3) ~ 1 + latent(1|unit,d=1,unique=FALSE) else
                               responses(t1,t2,t3) ~ 1 + latent(1|unit,d=1,unique=FALSE)
        fit <- gllvmTMB(formula,wide,unit="unit",family=poisson(),control=ctl,missing=missing)
    } else {
        call <- list(formula=value ~ 0 + response + latent(0+response|unit,d=1,unique=FALSE),
                     data=long,unit="unit",family=poisson(),control=ctl,missing=missing)
        call[[if (legacy) "trait" else "response"]] <- "response"
        fit <- do.call(gllvmTMB,call)
    }
    stopifnot(isTRUE(fit$aghq$used),isTRUE(fit$aghq$converged),!isTRUE(fit$aghq$nested_poisson))
    td <- fit$tmb_data
    cond <- predict(fit,type="link")
    fixed <- predict(fit,type="link",re_form=~0)
    unit <- as.character(cond$unit)
    response <- as.character(cond[[fit$trait_col]])
    observed <- td$is_y_observed == 1L
    if (is.null(td$is_y_observed)) observed <- rep(TRUE,length(unit))
    ord <- extract_ordination(fit)
    sites <- match(unit,ord$row_id)
    traits <- match(response,rownames(ord$loadings))
    stopifnot(identical(sites,td$site_id+1L),
              identical(traits,td$trait_id+1L),sum(observed)==nobs(fit))
    slots <- ord$row_id
    write.table(data.frame(unit=unit,response=response,observed=observed,link=cond$est,fixed=fixed$est,
                           loading=ord$loadings[traits,1]),
                file.path(args[2],paste0(layout,"-rows.tsv")),sep="\t",row.names=FALSE,quote=FALSE)
    writeLines(slots,file.path(args[2],paste0(layout,"-levels.txt")))
    for (conditional in c(TRUE,FALSE)) {
        set.seed(791L)
        old <- .Random.seed
        actual <- simulate(fit,nsim=nsim,seed=seed,condition_on_RE=conditional)
        stopifnot(identical(old,.Random.seed))
        set.seed(seed)
        reference <- replicate(nsim, {
            eta <- if (conditional) cond$est else
                fixed$est + ord$loadings[traits,1]*rnorm(length(slots))[sites]
            result <- rpois(length(eta),exp(eta))
            result[!observed] <- NA
            result
        })
        stopifnot(identical(is.na(actual),is.na(reference)),
                  all(actual[!is.na(actual)]==reference[!is.na(reference)]))
        type <- if (conditional) "conditional" else "marginal"
        write.table(actual,file.path(args[2],paste0(layout,"-",type,".tsv")),sep="\t",
                    row.names=FALSE,col.names=FALSE,quote=FALSE)
        if (!conditional) stopifnot(identical(actual,simulate(fit,nsim=nsim,seed=seed)))
        cat(layout,type,nrow(actual),"rows,",sum(observed),"measured, exact replay\n")
    }
}
