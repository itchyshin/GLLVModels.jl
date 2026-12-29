# Pass the existing parity runtime directory and output TSV.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
options(digits=17)
args <- commandArgs(TRUE)
runtime <- args[[1L]]
candidate <- "responses" %in% getNamespaceExports("gllvmTMB")
marker <- if (candidate) "responses" else "traits"
selector <- if (candidate) "response" else "trait"
families <- list(bernoulli = binomial(), grouped = binomial(), nb1 = nbinom1(),
                 nb2 = nbinom2(), beta = Beta(), gamma = Gamma(link="log"))
read_panel <- function(tag, layout) {
    if (tag %in% c("bernoulli", "grouped")) {
        prefix <- if (tag=="bernoulli") "bernoulli-" else ""
        return(read.csv(file.path(runtime,"binomial-training-frame-1229","pin",
                                  paste0(prefix,layout,".csv"))))
    }
    base <- if (tag=="beta") "beta-training-frame-1229" else "scalar-training-frame-1229"
    read.csv(file.path(runtime,base,"pin",paste(tag,layout,"input.csv",sep="-")))
}
check_one <- function(tag, layout, rank, policy, ridge = Inf) {
    data <- read_panel(tag, layout)
    if (layout=="wide") {
        entries <- if(tag=="grouped") "c = cbind(c,cf), b = cbind(b,bf), a = cbind(a,af)" else "c,b,a"
        extra <- if(rank==1L) "+ latent(1 | unit,d=1,unique=FALSE)" else ""
        formula <- as.formula(sprintf("%s(%s) ~ 1 %s",marker,entries,extra))
    } else {
        y <- if(tag=="grouped") "cbind(value,failure)" else "value"
        extra <- if(rank==1L) "+ latent(0 + response | unit,d=1,unique=FALSE)" else ""
        formula <- as.formula(sprintf("%s ~ 0 + response %s",y,extra))
    }
    control_opts <- list(se=FALSE,n_init=1L,laplace_auto_refit=FALSE)
    if (is.finite(ridge)) control_opts$aghq_ridge <- ridge
    control <- do.call(gllvmTMBcontrol, control_opts)
    opts <- list(formula=formula,data=data,unit="unit",family=families[[tag]],
                 missing=miss_control(response=policy),control=control)
    if(layout=="long") opts[[selector]] <- "response"
    fit <- do.call(gllvmTMB,opts)
    expected <- data.frame(trait=character(),cutpoint_index=integer(),cutpoint_label=character(),
                           tau_estimate=numeric(),tau_se=numeric(),stringsAsFactors=FALSE)
    stopifnot(inherits(fit,"gllvmTMB_multi"),is.null(fit$sd_report),!isTRUE(fit$likelihood_weights$active))
    for (quiet in c(FALSE, TRUE)) {
        out <- withCallingHandlers(extract_cutpoints(fit,quiet=quiet),
                                  message=function(m) stop(conditionMessage(m)),
                                  warning=function(w) stop(conditionMessage(w)))
        stopifnot(identical(out, expected))
    }
    if (is.finite(ridge)) {
        stopifnot(isTRUE(fit$aghq$penalised), identical(fit$aghq$ridge_tau, ridge),
                  fit$objective_components$ridge_penalty > 0)
    }
    df <- df.residual(fit)
    likelihood <- suppressWarnings(logLik(fit))
    stopifnot(df==nobs(fit)-attr(likelihood,"df"))
    data.frame(tag,layout,rank,policy,nobs=nobs(fit),df,status=fit$convergence_status,
               loglik=as.numeric(likelihood),ridge)
}
rows <- list()
for(tag in names(families)) for(layout in c("wide","long")) {
    rows[[length(rows)+1L]] <- check_one(tag,layout,0L,if(layout=="wide") "include" else "drop")
}
rows[[length(rows)+1L]] <- check_one("grouped","wide",1L,"drop")
rows[[length(rows)+1L]] <- check_one("beta","long",1L,"include")
rows[[length(rows)+1L]] <- check_one("bernoulli","long",1L,"include",ridge=1.5)
out <- do.call(rbind,rows)
write.table(out,args[[2L]],sep="\t",row.names=FALSE,quote=FALSE)
print(out)
