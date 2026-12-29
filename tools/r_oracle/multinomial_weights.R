suppressPackageStartupMessages(library(gllvmTMB))
args <- commandArgs(TRUE)
d <- read.delim(args[1L])
out <- args[2L]
candidate <- length(args) > 2L && args[3L] == "candidate"
dir.create(out, recursive = TRUE, showWarnings = FALSE)
write <- function(x, name) {
  write.table(x, file.path(out,paste0(name,".tsv")), row.names = FALSE, quote = FALSE, sep = "\t")
}
has_failed <- function(expr) inherits(tryCatch(expr,error=identity),"error")
d$value <- factor(d$value, levels = c("frugivore","insectivore","granivore","unused"))
d <- d[c(5:120,1:4),]
d$value[d$unit == 29] <- NA
opts <- multinomial(baseline = "granivore")
form <- if (candidate) value ~ 0 + response + (0 + response):bill else value ~ 0 + trait + (0 + trait):bill
fit <- function(weights, policy) {
  m <- miss_control(response = policy)
  if (candidate) {
    suppressWarnings(gllvmTMB(form,d,family=opts,unit="unit",response="response",weights=weights,missing=m))
  } else {
    suppressWarnings(gllvmTMB(form,d,family=opts,unit="unit",weights=weights,missing=m))
  }
}
n <- nrow(d)
mixed <- rep(c(0,2,0.5,3), length.out=2*n)
nonanchor <- rep(c(1,3), n)
masked_only <- rep(1,2*n)
missing_position <- which(is.na(d$value))
masked_only[c(2*missing_position-1L,2*missing_position)] <- c(3,0)
for (policy in c("drop","include")) {
  for (case in c("ones","nonanchor","mixed","masked_only","nearunit")) {
    weights <- switch(case,ones=rep(1,2*n),nonanchor=nonanchor,mixed=mixed,
                      masked_only=masked_only,nearunit=rep(1+1e-9,2*n))
    result <- fit(weights, policy)
    stopifnot(result$opt$convergence == 0)
    active <- isTRUE(result$likelihood_weights$active)
    stopifnot(active == (case %in% c("nonanchor","mixed")))
    label <- paste(policy,case,sep="-")
    if (active) {
      stopifnot(has_failed(logLik(result)),has_failed(vcov(result)),has_failed(standard_errors(result)),
                has_failed(AIC(result)),has_failed(BIC(result)))
    } else {
      stopifnot(is.finite(logLik(result)), all(is.finite(vcov(result))))
    }
    if (!active) {
      write(data.frame(aic=AIC(result), bic=BIC(result), aic_k3=AIC(result,k=3)),
            paste0(label,"-criteria"))
    }
    p <- predict(result, type="response")
    names(p)[2] <- "response"
    write(p,paste0(label,"-response"))
    write(data.frame(active=active, nobs=nobs(result), objective=result$opt$objective),
          paste0(label,"-metrics"))
    v <- coef(result)
    names(v) <- sub("^trait","response",names(v))
    write(data.frame(label=names(v),estimate=unname(v)),paste0(label,"-coef"))
  }
  stopifnot(has_failed(fit(rep(1,n),policy)))
}
