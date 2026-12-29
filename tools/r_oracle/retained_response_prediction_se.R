# Pass the runtime directory and output directory.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
options(digits=17)
args <- commandArgs(TRUE)
rt <- args[[1]]
out <- args[[2]]
candidate <- "responses" %in% getNamespaceExports("gllvmTMB")
verb <- if (candidate) "responses" else "traits"
key <- if (candidate) "response" else "trait"
families <- list(poisson=poisson(), bernoulli=binomial(), grouped=binomial(),
                 nb1=nbinom1(),nb2=nbinom2(),beta=Beta(),gamma=Gamma(link="log"))
get_data <- function(tag, layout) {
    if (tag == "poisson")
        return(read.csv(file.path(rt,"poisson-training-frame-1229","pin",paste0(layout,".csv"))))
    if (tag %in% c("bernoulli","grouped")) {
        name <- if (tag=="bernoulli") paste0("bernoulli-",layout) else layout
        return(read.csv(file.path(rt,"binomial-training-frame-1229","pin",paste0(name,".csv"))))
    }
    folder <- if(tag=="beta") "beta-training-frame-1229" else "scalar-training-frame-1229"
    read.csv(file.path(rt,folder,"pin",paste(tag,layout,"input.csv",sep="-")))
}
evaluate <- function(tag,layout,rank,policy) {
    data <- get_data(tag,layout)
    keys <- if(layout=="wide") "trait" else "response"
    if (layout=="wide") {
        lhs <- if(tag=="grouped") "c=cbind(c,cf), b=cbind(b,bf), a=cbind(a,af)" else "c,b,a"
        rhs <- if(rank==1) "+ latent(1 | unit,d=1,unique=FALSE)" else ""
        formula <- as.formula(sprintf("%s(%s) ~ 1 %s",verb,lhs,rhs))
    } else {
        lhs <- if(tag=="grouped") "cbind(value,failure)" else if(tag=="poisson") "count" else "value"
        rhs <- if(rank==1) "+ latent(0+response | unit,d=1,unique=FALSE)" else ""
        formula <- as.formula(sprintf("%s ~ 0 + response %s",lhs,rhs))
    }
    opts <- list(formula=formula,data=data,unit="unit",family=families[[tag]],
                 missing=miss_control(response=policy),
                 control=gllvmTMBcontrol(se=TRUE,n_init=1L,laplace_auto_refit=FALSE))
    if(layout=="long") opts[[key]] <- "response"
    fit <- do.call(gllvmTMB,opts)
    stopifnot(inherits(fit,"gllvmTMB_multi"), isTRUE(fit$sd_report$pdHess))
    i <- which(names(fit$sd_report$par.fixed)=="b_fix")
    X <- as.matrix(fit$X_fix)
    V <- fit$sd_report$cov.fixed[i,i,drop=FALSE]
    stopifnot(length(i)==ncol(X))
    exact_se <- sqrt(rowSums((X %*% V)*X))
    for (re in c("all","zero")) {
        re_form <- if(re=="all") ~. else ~0
        link <- predict(fit,type="link",se.fit=TRUE,re_form=re_form)
        response <- predict(fit,type="response",se.fit=TRUE,re_form=re_form)
        f <- fitted(fit,se.fit=TRUE,re_form=re_form)
        derivative <- if(tag %in% c("bernoulli","grouped","beta")) {
            q <- plogis(link$est); q*(1-q)
        } else exp(link$est)
        stopifnot(max(abs(link$se.fit-exact_se))<1e-12,
                  max(abs(response$se.fit-exact_se*derivative))<1e-10,
                  identical(attr(f,"se.fit"),response$se.fit),
                  isTRUE(all.equal(as.numeric(f),response$est)))
        label <- paste(tag,layout,rank,policy,re,sep="-")
        write.table(data.frame(unit=link$unit,response=link[[keys]],link=link$est,
                    response_mean=response$est, link_se=link$se.fit,response_se=response$se.fit),
                    file.path(out,paste0(label,".tsv")),sep="\t",quote=FALSE,row.names=FALSE)
    }
    fresh <- data.frame(unit=1L)
    fresh[[keys]] <- "a"
    refusal <- tryCatch(predict(fit,newdata=fresh,se.fit=TRUE),error=identity)
    stopifnot(inherits(refusal,"gllvmTMB_predict_se_newdata_unsupported"))
    cat(tag,layout,rank,policy,nobs(fit),nrow(X),fit$convergence_status,"\n")
}
for(tag in names(families)) {
    evaluate(tag,"wide",0,"include")
    evaluate(tag,"long",0,"drop")
}
evaluate("grouped","wide",1,"drop")
evaluate("poisson","long",1,"include")
evaluate("beta","long",1,"include")
