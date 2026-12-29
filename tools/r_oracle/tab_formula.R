library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
new_names <- "--responses" %in% args
response <- if (new_names) "response" else "trait"
helper <- if (new_names) "responses" else "traits"
options(digits = 17)
write_case <- function(x, name) write.table(x, file.path(out, paste0(name, ".tsv")),
    sep = "\t", row.names = FALSE, quote = FALSE)
control <- gllvmTMBcontrol(se = TRUE)
formula <- function(txt) as.formula(gsub("RESPONSE", response, txt, fixed = TRUE))
clip <- function(y, delta) ifelse(y < delta, 0, ifelse(y > 1-delta, 1, y))

fit_long <- function(f, data, family, ...) {
  named <- list(f, data, unit = "unit", family = family, control = control, silent = TRUE, ...)
  named[[response]] <- response
  suppressMessages(do.call(gllvmTMB, named))
}

emit <- function(fit, name, diagnose=FALSE) {
  stopifnot(fit$opt$convergence == 0L)
  fit_data <- fit$data
  response_key <- if (response %in% names(fit_data)) response else "trait"
  n <- length(fit$tmb_data$y)
  prediction <- data.frame(unit=as.character(fit_data$unit),
                            response=as.character(fit_data[[response_key]]),
                            link=fitted(fit,type="link"), mean=fitted(fit))
  stopifnot(nrow(prediction)==n)
  write_case(prediction, paste0(name,"-prediction"))
  p <- which(names(fit$opt$par) == "b_fix")
  write_case(data.frame(beta=as.numeric(fit$opt$par[p])), paste0(name,"-beta"))
  write_case(as.data.frame(unname(fit$sd_report$cov.fixed[p,p,drop=FALSE])), paste0(name,"-cov"))
  ids <- levels(fit_data[[response_key]])
  phi <- fit$report$phi_beta
  zi <- fit$report$zi
  if (is.null(zi) || length(zi) != length(phi)) zi <- rep(0,length(phi))
  if (!grepl("^zitab",name)) zi[] <- 0
  write_case(data.frame(response=ids,phi,zi),paste0(name,"-family"))
  weighted <- isTRUE(fit$likelihood_weights$active)
  if (weighted) {
    stopifnot(inherits(try(logLik(fit),silent=TRUE),"try-error"))
    stopifnot(inherits(try(vcov(fit),silent=TRUE),"try-error"))
  }
  write_case(data.frame(loglik=if (weighted) -fit$opt$objective else as.numeric(logLik(fit)),
                        nobs=nobs(fit), weighted),paste0(name,"-lik"))
  if (diagnose) {
    rq <- residuals(fit,scale="uniform",seed=94L)
    write_case(data.frame(lower=rq$cdf_lower,upper=rq$cdf_upper,residual=rq$residual),
               paste0(name,"-residual"))
    draw <- simulate(fit,nsim=2L,seed=82L,condition_on_RE=TRUE)
    write_case(as.data.frame(draw),paste0(name,"-draw"))
  }
}

for (zi in c(FALSE,TRUE)) {
  name <- if (zi) "zitab" else "tab"
  n <- if (zi) 240L else 180L
  delta <- if (zi) 0.1 else 0.15
  set.seed(if (zi) 674L else 671L)
  v <- if (zi) rbeta(n,3.3,2.7) else rbeta(n,1.6,2.4)
  v <- clip(v,delta)
  if (zi) v[runif(n) < .24] <- 0
  data <- data.frame(unit=seq_len(n), response=factor("cover"), value=v)
  write_case(data,paste0(name,"-input"))
  names(data)[2L] <- response
  f <- if (zi) zi_tab(delta) else tab(delta)
  fit <- fit_long(formula("value ~ 1"),data,f)
  emit(fit,name,TRUE)
  if (zi) {
    alias <- fit_long(formula("value ~ 1"),data,zitab(delta))
    stopifnot(identical(fit$opt$par,alias$opt$par))
  }
  stopifnot(inherits(try(simulate(fit,newdata=data),silent=TRUE),"try-error"))
  fresh <- data[1:3,c("unit",response)]
  fresh$unit <- c(921L,301L,406L)
  values <- predict(fit,newdata=fresh,type="response")
  write_case(data.frame(unit=fresh$unit, response=as.character(fresh[[response]]), mean=values$est),
             paste0(name,"-fresh"))
}

set.seed(3191L)
n <- 120L
delta <- 0.13
x <- sin(seq_len(n)/6)
mu_a <- plogis(-0.25+0.45*x)
mu_b <- plogis(0.37-0.4*x)
wide <- data.frame(unit=seq_len(n),x=x,
                   a=clip(rbeta(n,mu_a*5,(1-mu_a)*5),delta),
                   b=clip(rbeta(n,mu_b*4,(1-mu_b)*4),delta))
wide$a[c(4,22)] <- NA_real_
wide$b[c(14,22)] <- NA_real_
w <- rep(c(0.4,1,1.8,1,0,1.6), length.out=n)
write_case(transform(wide,weight=w),"tab-weighted-input")
fit_w <- gllvmTMB(as.formula(paste0(helper,"(b,a) ~ 1 + x")),wide,unit="unit",
                  family=tab(delta),weights=w,missing=miss_control(response="include"),
                  control=control,silent=TRUE)
emit(fit_w,"tab-weighted-wide")
long <- data.frame(unit=rep(wide$unit,each=2), x=rep(wide$x,each=2),
                   value=as.vector(t(as.matrix(wide[c("b","a")]))))
long[[response]] <- factor(rep(c("b","a"),n), levels=c("b","a"))
pick <- rev(seq_len(nrow(long)))
write_case(data.frame(unit=long$unit[pick],response=as.character(long[[response]][pick]),
                      value=long$value[pick],x=long$x[pick],weight=rep(w,each=2)[pick]),
           "tab-weighted-long-input")
fit_l <- fit_long(formula("value ~ 0 + RESPONSE + RESPONSE:x"),long[pick,],tab(delta),
                  weights=rep(w,each=2)[pick], missing=miss_control(response="include"))
emit(fit_l,"tab-weighted-long")
stopifnot(abs(fit_l$opt$objective-fit_w$opt$objective)<1e-6)
