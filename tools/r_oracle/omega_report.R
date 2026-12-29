library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
preferred <- "--responses" %in% args
datawide <- read.csv(args[[2L]])
data_bin <- read.csv(args[[3L]])
data_pois <- read.csv(args[[4L]])
data_pois$trait <- data_pois$response
data_bin$response <- data_bin$trait
control <- gllvmTMBcontrol(se=FALSE)
stopifnot(as.character(getRversion()) == "4.5.3")

emit <- function(value, name) {
  write.table(value, file.path(out, paste0(name, ".tsv")), sep = "\t",
              quote = FALSE, row.names = FALSE)
}
prefix <- if (preferred) "responses" else "traits"
form <- function(rhs) as.formula(sprintf("%s(c, a, b) ~ %s", prefix, rhs))
fits <- list(
  shared = gllvmTMB(form("1 + latent(1 | id, d=1, unique=FALSE)"), datawide,
                   unit="id", control=control),
  unique = gllvmTMB(form("1 + latent(1 | id, d=1, unique=TRUE)"), datawide,
                   unit="id", control=control),
  fixed = gllvmTMB(form("1"), datawide, unit="id", control=control))
fit_count <- function(lhs, data, family) {
  label <- if (preferred) "response" else "trait"
  formula <- as.formula(sprintf("%s ~ 0 + %s + latent(0 + %s | unit, d=1, unique=FALSE)",
                                lhs, label, label))
  if (preferred) {
    gllvmTMB(formula, data=data, response="response", unit="unit", family=family, control=control)
  } else {
    gllvmTMB(formula, data=data, trait="trait", unit="unit", family=family, control=control)
  }
}
for (link in c("logit", "probit", "cloglog")) {
  fits[[link]] <- fit_count("cbind(successes, failures)", data_bin, binomial(link=link))
}
fits$poisson <- fit_count("value", data_pois, poisson())

cases <- list(auto=list(), none=list(link_residual="none"),
              aliases=list(tiers=c("unit_obs","unit"),link_residual="none"),
              repeated=list(tiers=c("B","B")), absent=list(tiers="W"),
              absent_none=list(tiers="W",link_residual="none"),
              empty=list(tiers=character()), phy=list(tiers="phy"),
              invalid=list(tiers="unknown"))
for (name in names(fits)) {
  fit <- fits[[name]]
  stopifnot(fit$opt$convergence == 0L)
  pars <- fit$opt$par
  lambda <- fit$report$Lambda_B
  if (name %in% c("logit","probit","cloglog","poisson")) {
    emit(data.frame(beta=pars[names(pars)=="b_fix"], loading=as.numeric(lambda)), paste0(name,"-fit"))
  }
  for (option in names(cases)) {
    spec <- cases[[option]]
    result <- tryCatch(do.call(extract_Omega, c(list(fit=fit),spec)), error=identity)
    key <- paste(name, option, sep="-")
    if (inherits(result,"error")) {
      stopifnot(option %in% c("phy","invalid","empty") || name=="fixed")
      writeLines(conditionMessage(result)[[1L]], file.path(out,paste0(key,"-error.txt")))
      next
    }
    covariance <- result$Omega
    variables <- expand.grid(response=rownames(covariance), other=colnames(covariance),
                             stringsAsFactors=FALSE)
    stopifnot(identical(rownames(result$R_Omega),rownames(covariance)),
              identical(colnames(result$R_Omega),colnames(covariance)))
    emit(cbind(variables, omega=as.numeric(covariance), correlation=as.numeric(result$R_Omega)),key)
    writeLines(result$note,file.path(out,paste0(key,"-note.txt")))
    writeLines(result$tiers_used,file.path(out,paste0(key,"-tiers.txt")))
    if (!is.null(result$residual_split)) emit(result$residual_split,paste0(key,"-residual"))
    if (option=="none" && !is.null(lambda)) {
      expected <- tcrossprod(lambda)
      if (name=="unique") diag(expected) <- diag(expected) + as.numeric(fit$report$sd_B)^2
      stopifnot(max(abs(covariance-expected))<1e-10)
    }
    if (!is.null(result$residual_split) && name=="poisson") {
      d <- predict(fit)
      means <- tapply(exp(d$est), d[[fit$trait_col]], mean)
      stopifnot(max(abs(log1p(1/means)-result$residual_split$sigma2_d))<1e-10)
    }
  }
}
