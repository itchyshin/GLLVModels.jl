# Pinned known-sampling-covariance formula fits, keyed on retained rows.
library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[1]
family_name <- if (length(args) > 1L) args[2L] else "gaussian"
family <- switch(family_name, gaussian = gaussian(), poisson = poisson(),
                 stop("Choose gaussian or poisson."))
dir.create(out, showWarnings = FALSE, recursive = TRUE)
labels <- c("a", "b", "c")
units <- sprintf("u%02d", 1:12)
keys <- expand.grid(unit = units, response = labels, stringsAsFactors = FALSE)
n <- nrow(keys)
x <- seq(-1, 1, length.out = n)
V <- diag(seq(.015, .085, length.out = n)) +
  .018 * outer(cos(seq_len(n)), cos(seq_len(n)))
set.seed(422)
eta <- rep(c(.15, -.4, .7), each = length(units)) + .17*x
keys$value <- if (family_name == "poisson") {
  rpois(n, exp(eta + as.numeric(crossprod(chol(V), rnorm(n)))))
} else {
  eta + as.numeric(crossprod(chol(V + diag(.3^2, n)), rnorm(n)))
}
keys$x <- x
keys$sampling_var <- diag(V)
modern <- "responses" %in% getNamespaceExports("gllvmTMB")
helper <- if (modern) "responses" else "traits"
selector <- if (modern) "response" else "trait"

save <- function(d, key, headers = TRUE) {
  old <- options(digits = 17)
  on.exit(options(old))
  write.table(d, file.path(out, paste0(key, ".tsv")), sep = "\t",
              row.names = FALSE, col.names = headers, quote = FALSE, na = "NA")
}
save(keys, "input")
save(V, "covariance", FALSE)
wide <- reshape(keys[c("unit", "response", "value")], idvar = "unit",
                timevar = "response", direction = "wide")
names(wide) <- c("unit", labels)
wide <- wide[rev(seq_len(nrow(wide))), ]
wide_original <- match(paste(rep(wide$unit, each = 3), rep(labels, nrow(wide))),
                       paste(keys$unit, keys$response))
long_original <- rev(seq_len(n))
stopifnot(!anyNA(wide_original), all(unique(wide_original) == wide_original))
long <- keys[long_original, ]
names(long)[names(long) == "response"] <- selector
wide_na <- wide
wide_na$b[2] <- NA
long_na <- long
long_na$value[4] <- NA
control <- gllvmTMBcontrol(integration = "laplace", optimizer = "optim",
                           optArgs = list(method = "BFGS", control = list(reltol = 1e-13)))
long_form <- function(marker, extra = "") {
  as.formula(sprintf("value ~ 0 + %s %s + %s", selector, extra, marker))
}
wide_form <- as.formula(sprintf("%s(a,b,c) ~ 1 + meta_V(V=V)", helper))

run <- function(key, d, f, i, long_layout) {
  cv <- V[i, i]
  req <- list(f, d, unit = "unit", known_V = cv, control = control, silent = TRUE, family = family)
  if (long_layout) req[[selector]] <- selector
  fit <- do.call(gllvmTMB, req)
  stopifnot(fit$opt$convergence == 0L, isTRUE(fit$sd_report$pdHess))
  pred <- predict(fit, type = "response")
  X <- model.matrix(fit)
  stopifnot(all(as.character(pred$unit) == keys$unit[i]),
            all(as.character(pred[[fit$trait_col]]) == keys$response[i]))
  fixed <- summary(fit$sd_report, "fixed")
  effects <- fixed[rownames(fixed) == "b_fix", , drop = FALSE]
  info <- as.numeric(logLik(fit))
  save(data.frame(loglik = info, nobs = nobs(fit), dof = attr(logLik(fit), "df"),
                  aic = AIC(fit), bic = BIC(fit)), paste0(key, "-fit"))
  save(data.frame(name = fit$X_fix_names, estimate = effects[,1],
                  se = effects[,2]), paste0(key, "-coef"))
  save(vcov(fit), paste0(key, "-vcov"), FALSE)
  save(X, paste0(key, "-design"), FALSE)
  save(data.frame(unit = pred$unit, response = pred[[fit$trait_col]], conditional = pred$est,
                  fixed = predict(fit, type = "response", re_form = ~0)$est,
                  link = predict(fit, type = "link")$est,
                  fixed_link = predict(fit, type = "link", re_form = ~0)$est),
       paste0(key, "-predicted"))
  stopifnot(max(abs(fitted(fit) - pred$est)) < 1e-9,
            identical(predict(fit)$est, predict(fit, type = "link")$est))
  fresh <- data.frame(unit = c("new2", "new1", "new3"), x = c(.68, -.3, .17))
  fresh[[fit$trait_col]] <- c("c", "b", "c")
  fresh_fixed <- predict(fit, newdata = fresh, re_form = ~0, type = "response")$est
  warned <- FALSE
  fresh_default <- withCallingHandlers(predict(fit, newdata = fresh, type = "response"), warning = function(w) {
    if (grepl("equalto", conditionMessage(w), fixed = TRUE)) {
      warned <<- TRUE
      invokeRestart("muffleWarning")
    }
  })
  stopifnot(warned, identical(fresh_default$est, fresh_fixed))
  save(data.frame(unit = fresh$unit, response = fresh[[fit$trait_col]], x = fresh$x,
                  est = fresh_fixed,
                  link = predict(fit, newdata = fresh, re_form = ~0, type = "link")$est),
       paste0(key, "-fresh"))
}
run("long", long, long_form("meta_V(V=V)"), long_original, TRUE)
run("wide", wide, wide_form, wide_original, FALSE)
run("long-x", long, long_form("meta_V(V=V)", "+ x"), long_original, TRUE)
run("long-missing", long_na, long_form("meta_V(V=V)"), long_original[-4], TRUE)
run("wide-missing", wide_na, wide_form, wide_original[-5], FALSE)
run("legacy", long, long_form("meta_known_V(V=V)"), long_original, TRUE)
run("meta", long, long_form("meta(value, sampling_var=sampling_var)"), long_original, TRUE)
for (bad in list(NULL, V)) {
  f <- long_form("meta_V(V=V)")
  req <- list(f, long_na, unit = "unit", known_V = bad, control = control, family = family)
  req[[selector]] <- selector
  err <- tryCatch(do.call(gllvmTMB, req), error = conditionMessage)
  stopifnot(is.character(err), grepl("known_V", err, fixed = TRUE))
}
stopifnot(is.null(meta(1, .05)))
