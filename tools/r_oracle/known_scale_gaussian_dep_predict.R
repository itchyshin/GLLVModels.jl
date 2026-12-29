# Pinned prediction tables for the known-SD Gaussian unit fit.
library(gllvmTMB)
args <- commandArgs(TRUE)
if (length(args) != 2L) stop("Usage: ORACLE.R INPUT.csv OUTPUT")
wide <- read.csv(args[[1]])
out <- args[[2]]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
names(wide)[names(wide)=="id"] <- "unit"
preferred <- "responses" %in% getNamespaceExports("gllvmTMB")
helper <- if (preferred) "responses" else "traits"
label <- if (preferred) "response" else "trait"
labels <- letters[1:4]
units <- wide$unit
long <- do.call(rbind, lapply(labels, function(name) {
  data <- data.frame(unit=units, value=wide[[name]])
  data[[label]] <- name
  data
}))
long <- long[rev(seq_len(nrow(long))),]
known <- .3
ctl <- gllvmTMBcontrol(optimizer="optim",
                       optArgs=list(method="BFGS",control=list(reltol=1e-13)))
w <- gllvmTMB(as.formula(sprintf("%s(a,b,c,d) ~ 1 + dep(1 | unit)", helper)),
               wide, unit="unit", known_sigma_eps=known, control=ctl)
long_call <- list(as.formula(sprintf("value ~ 0 + %s + dep(0 + %s | unit)", label,label)),
                  long, unit="unit", known_sigma_eps=known, control=ctl)
long_call[[label]] <- label
l <- do.call(gllvmTMB, long_call)
for (layout in c("wide","long")) {
  fit <- if (layout=="wide") w else l
  grouping <- if (is.null(fit$unit_col)) "unit" else fit$unit_col
  response <- if (is.null(fit$trait_col)) "trait" else fit$trait_col
  train_order <- if (layout=="wide") {
    data.frame(unit=rep(units, each=length(labels)), response=rep(labels,length(units)))
  } else {
    data.frame(unit=long$unit, response=as.character(long[[label]]))
  }
  fresh_order <- expand.grid(unit=c(units[4],units[2],max(units)+1L),
                             response=c("d","b"), stringsAsFactors=FALSE)
  fresh <- fresh_order
  names(fresh) <- c(grouping,response)
  fresh[[response]] <- factor(fresh[[response]],levels=labels)
  beta <- as.numeric(fit$tmb_obj$env$parList()$b_fix)
  B <- extract_Sigma(fit, level="unit")$Sigma
  C <- B + diag(known^2,length(labels))
  observed <- t(as.matrix(wide[labels]))
  modes <- B %*% solve(C,observed-beta)
  for (new in c(FALSE, TRUE)) for (conditional in c(FALSE,TRUE)) {
    mode <- if (conditional) ~. else ~0
    rows <- if (new) fresh_order else train_order
    observed <- suppressMessages(predict(fit, newdata=if(new) fresh else NULL,
                   type=if(new) "response" else "link", re_form=mode, se.fit=!new))
    response_label <- setdiff(names(observed), c(grouping,"est","se.fit"))
    stopifnot(length(response_label)==1L,
              identical(as.character(observed[[grouping]]),as.character(rows$unit)),
              identical(as.character(observed[[response_label]]),rows$response))
    response_index <- match(rows$response,labels)
    unit_index <- match(rows$unit,units)
    expected <- beta[response_index]
    if (conditional) {
      seen <- !is.na(unit_index)
      expected[seen] <- expected[seen] + modes[cbind(response_index[seen],unit_index[seen])]
    }
    stopifnot(max(abs(observed$est-expected)) < 1e-10)
    if (!new) {
      stopifnot(max(abs(observed$se.fit-sqrt(diag(C)/length(units))[response_index])) < 1e-10)
      fitted_values <- fitted(fit, re_form=mode, type="link", se.fit=TRUE)
      stopifnot(identical(as.numeric(fitted_values), observed$est),
                identical(attr(fitted_values, "se.fit"), observed$se.fit))
      reason <- tryCatch(predict(fit, newdata=fresh, se.fit=TRUE), error=conditionMessage)
      stopifnot(is.character(reason), grepl("not yet supported", reason, fixed=TRUE))
    }
    key <- paste(layout, if(new) "fresh" else "train", if(conditional) "all" else "fixed", sep="-")
    write.table(observed, file.path(out,paste0(key,".tsv")), sep="\t", quote=FALSE, row.names=FALSE)
    cat(key,paste(names(observed),collapse=","),nrow(observed),"\n")
  }
  new_rows <- list(
    missing_unit=data.frame(unit=NA_integer_, label="a"),
    missing_response=data.frame(unit=1L, label=NA_character_),
    boolean_unit=data.frame(unit=TRUE, label="a"),
    omitted_unit=data.frame(label="a"),
    existing_est=data.frame(est=99, unit=1L, label="a")
  )
  if (layout=="wide") new_rows$both_labels <- data.frame(unit=1L, label="a", response="d")
  for (key in names(new_rows)) {
    input <- new_rows[[key]]
    names(input)[names(input)=="label"] <- response
    re_form <- if (key=="omitted_unit") ~0 else ~.
    result <- suppressMessages(predict(fit, newdata=input, re_form=re_form))
    expected <- switch(key,
        missing_unit=beta[1L], missing_response=NA_real_, boolean_unit=beta[1L],
        omitted_unit=beta[1L], beta[1L]+modes[1L,1L])
    stopifnot(identical(length(result$est), length(expected)))
    if (!isTRUE(all.equal(as.numeric(result$est), as.numeric(expected), tolerance=1e-10))) {
      stop(sprintf("%s %s returned %s; expected %s", layout,key,result$est,expected))
    }
    write.table(result, file.path(out,paste0(layout,"-edge-",key,".tsv")),
                sep="\t",quote=FALSE,row.names=FALSE)
  }

}
