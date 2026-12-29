library(gllvmTMB)
args <- commandArgs(TRUE)
output <- args[[1L]]
naming <- args[[2L]] == "naming"
stopifnot(packageVersion("gllvmTMB") == "0.9.3",
          identical(naming, "responses" %in% getNamespaceExports("gllvmTMB")))
wide_marker <- if (naming) "responses" else "traits"
long_selector <- if (naming) "response" else "trait"
source <- args[[3L]]
set.seed(618203)
n <- 180L
axes <- matrix(rnorm(n * 2L), n, 2L)
loadings <- rbind(c(1.3, 0), c(0.9, 0.3), c(0.7,-0.6),
                  c(0.05, 1.1), c(0.3, 0.95), c(-0.6, 0.9))
eta <- axes %*% t(loadings)
levels <- list(c(0, 1.1), c(0, 0.8, 1.4), 0, c(0, 1.3), c(0, 0.85, 1.5), c(0, 1.2))
logit <- sapply(seq_along(levels), function(j) {
  as.integer(findInterval(eta[, j] + rlogis(n), levels[[j]]) + 1L)
})
colnames(logit) <- letters[1:6]
for (which in c("probit", "logit")) {
  rank <- if (which == "probit") 1L else 2L
  family <- if (which == "probit") ordinal_probit() else ordinal_logit()
  responses <- if (rank == 1L) c("c","a","b") else c("d","a","b","c","e","f")
  # Start with the exact established R ordinal-probit fixture.
  if (rank == 1L) {
    input <- read.csv(file.path(source, "complete-data.csv"))
    names(input)[2:3] <- c("label","value")
    frame <- reshape(input, idvar="unit", timevar="label", direction="wide")
    names(frame) <- sub("^value[.]", "", names(frame))
  } else {
    frame <- data.frame(unit=seq_len(n), logit)
  }
  for (masked in c(FALSE, TRUE)) {
    data <- frame
    if (masked) {
      data[[responses[1L]]][seq(13L, nrow(data), 13L)] <- NA_integer_
      data[15L, responses] <- NA_integer_
    }
    long <- data.frame(unit=rep(data$unit, length(responses)),
                       response=factor(rep(responses, each=nrow(data)), levels=responses),
                       value=unlist(data[responses], use.names=FALSE))
    long <- long[rev(seq_len(nrow(long))), ]
    wide_formula <- as.formula(sprintf("%s(%s) ~ 1 + latent(1 | unit, d=%d, unique=FALSE)",
                               wide_marker, paste(responses,collapse=","), rank))
    long_formula <- as.formula(sprintf("value ~ 0 + response + latent(0 + response | unit, d=%d, unique=FALSE)",rank))
    opts <- list(unit="unit",family=family,missing=miss_control(response="include"),
                 control=gllvmTMBcontrol(se=TRUE,n_init=1L),silent=TRUE)
    key <- paste(which, if(masked) "masked" else "complete", sep="-")
    write.csv(data[c("unit",responses)],file.path(output,paste0(key,"-data.csv")),row.names=FALSE)
    for (layout in c("wide","long")) {
      f <- if(layout=="wide") {
        do.call(gllvmTMB,c(list(formula=wide_formula,data=data),opts))
      } else {
        do.call(gllvmTMB,c(list(formula=long_formula,data=long),opts,setNames(list("response"),long_selector)))
      }
      stopifnot(nobs(f)==sum(!is.na(long$value)), identical(f$convergence_status,"converged"),
                isTRUE(f$sd_report$pdHess))
      csv <- function(value, names) write.csv(value, file.path(output,paste0(key,"-",layout,"-",names,".csv")),row.names=FALSE)
      csv(data.frame(nobs=nobs(f), loglik=as.numeric(logLik(f))),"lik")
      pred <- predict(f,type="link")
      cols <- f$data
      stopifnot(identical(pred[[f$unit_col]],cols[[f$unit_col]]),
                identical(pred[[f$trait_col]],cols[[f$trait_col]]))
      predictions <- data.frame(unit=pred[[f$unit_col]], response=as.character(pred[[f$trait_col]]),
                                measured=ifelse(f$tmb_data$is_y_observed==1L,
                                  cols[[if(layout=="wide") ".y_wide_" else "value"]],NA),
                                eta=pred$est)
      csv(predictions[order(predictions$unit,predictions$response),],"pred")
      cuts <- extract_cutpoints(f)
      csv(cuts[order(cuts$trait,cuts$cutpoint_index),],"cuts")
      L <- getLoadings(f)
      S <- tcrossprod(L[sort(rownames(L)),,drop=FALSE])
      csv(S,"cov")
      cat(key, layout, nobs(f), format(as.numeric(logLik(f)),digits=14), "\n")
    }
  }
}
