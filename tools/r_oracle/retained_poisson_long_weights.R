library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[2L]
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
data <- read.csv(args[1L])
data$case_weight <- c(0.5, 0.8, 1.2, 1.7)[1L + (data$unit + 2L * match(data$response, letters)) %% 4L]
data$case_weight[(data$unit %% 17L == 0L) | (data$unit %% 11L == 0L & data$response == "b")] <- 0
data$value[c(17L, 142L, 396L)] <- NA_integer_
modern <- "responses" %in% getNamespaceExports("gllvmTMB")
data <- data[rev(seq_len(nrow(data))), ]
ctl <- gllvmTMBcontrol(n_init=1L, laplace_auto_refit=FALSE, optimizer="optim",
    optArgs=list(method="BFGS", control=list(reltol=1e-13,maxit=1000)))
refused <- function(expr, cls) inherits(tryCatch(force(expr), error=identity), cls)
save <- function(x, path) write.table(x, file.path(out,path), sep="\t",
                                     quote=FALSE,row.names=FALSE,na="NA")
for (rank in 0:1) for (policy in c("include","drop")) {
    rhs <- if (rank) "0 + response + offset(log_exposure) + latent(0 + response | unit, d=1, unique=FALSE)" else
        "0 + response + offset(log_exposure)"
    form <- as.formula(paste("value ~",rhs))
    fit <- if (modern) {
        gllvmTMB(form,data,unit="unit",response="response",family=poisson(),weights=case_weight,
                 control=ctl,missing=miss_control(response=policy))
    } else {
        gllvmTMB(form,data,unit="unit",trait="response",family=poisson(),weights=case_weight,
                 control=ctl,missing=miss_control(response=policy))
    }
    stopifnot(nobs(fit) == 397L, identical(fit$convergence_status,"converged"),
              isTRUE(fit$likelihood_weights$active),
              refused(logLik(fit),"gllvmTMB_weighted_objective_no_logLik"),
              refused(AIC(fit),"gllvmTMB_weighted_objective_no_information_criterion"),
              refused(BIC(fit),"gllvmTMB_weighted_objective_no_information_criterion"),
              refused(vcov(fit),"gllvmTMB_weighted_inference_unsupported"))
    link <- predict(fit, type="link")
    fixed <- predict(fit, type="link", re_form=~0)
    mean <- predict(fit, type="response")
    weights <- fit$tmb_data$weights_i
    measured <- fit$tmb_data$is_y_observed==1L
    rows <- fit$data
    r <- diagnostic_table(residuals(fit,seed=173L))
    stopifnot(identical(r$status[measured & weights==0], rep("ok",sum(measured & weights==0))),
              all(r$status[!measured]=="missing_response"),
              max(abs(ppois(r$observed[measured],mean$est[measured])-r$cdf_upper[measured])) < 1e-12)
    set.seed(473L)
    state <- .Random.seed
    draws <- simulate(fit,nsim=3L,seed=173L,condition_on_RE=TRUE)
    stopifnot(identical(state,.Random.seed))
    set.seed(173L)
    expected <- matrix(rpois(3L*nrow(rows),lambda=mean$est),nrow=nrow(rows))
    expected[!measured,] <- NA_real_
    stopifnot(identical(is.na(as.matrix(draws)), is.na(expected)), max(abs(as.matrix(draws)-expected), na.rm=TRUE) == 0)
    stem <- paste(rank,policy,sep="-")
    save(data.frame(unit=link$unit,response=link[[fit$trait_col]],weight=weights, measured,
                    link=link$est,fixed=fixed$est,mean=mean$est,lower=r$cdf_lower,
                    upper=r$cdf_upper,u=r$u,residual=r$residual,status=r$status,draws),
         paste0(stem,".tsv"))
    save(data.frame(nobs=nobs(fit),objective=fit$opt$objective,
                    coefficient=as.numeric(coef(fit))),paste0(stem,".fit"))
    cat(stem, "rows", nrow(rows), "of which zero-weight measured",sum(measured & weights==0),
        "objective",fit$opt$objective,"\n")
}
