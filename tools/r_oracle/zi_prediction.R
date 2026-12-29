# Native gllvmTMB prediction oracle for the complete zero-inflated fixtures.
library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[[1L]]
preferred <- "--responses" %in% args
stopifnot(as.character(getRversion()) == "4.5.3")
emit <- function(value, name) {
  write.table(value, file.path(out, paste0(name, ".tsv")), sep = "\t", quote = FALSE, row.names = FALSE)
}

prediction_rows <- function(fit, response_key) {
  link <- predict(fit)
  observed <- predict(fit, type = "response")
  fixed_link <- predict(fit, re_form = ~0)
  fixed_response <- predict(fit, type = "response", re_form = ~0)
  key <- c(response_key, "unit")
  cat("Prediction columns:", paste(names(link), collapse = ", "), "\n")
  stopifnot(all(c(key, "est") %in% names(link)),
            identical(link, predict(fit, type = "link")),
            identical(link[key], observed[key]),
            identical(link[key], fixed_link[key]),
            identical(link[key], fixed_response[key]),
            identical(fitted(fit), observed$est),
            identical(fitted(fit, type = "link"), link$est))
  data.frame(response = as.character(link[[response_key]]), unit = as.character(link$unit),
             link = link$est, observed = observed$est, fixed_link = fixed_link$est,
             fixed_response = fixed_response$est)
}

for (name in c("zi_poisson", "zi_nbinom2", "zi_binomial")) {
  d <- read.csv(file.path("test", "fixtures", paste0(name, "_p1_data.csv")))
  n <- max(d$site)
  family <- getExportedValue("gllvmTMB", name)()
  control <- gllvmTMBcontrol(se = FALSE)
  grouped <- name == "zi_binomial"
  wide <- data.frame(unit = seq_len(n), setNames(as.data.frame(matrix(d$y, nrow = n)), letters[1:3]))
  if (grouped) wide[c("af", "bf", "cf")] <- as.data.frame(matrix(d$trials - d$y, nrow = n))
  lhs <- if (grouped) "a = cbind(a, af), b = cbind(b, bf), c = cbind(c, cf)" else "a, b, c"
  verb <- if (preferred) "responses" else "traits"
  form <- as.formula(sprintf("%s(%s) ~ 1 + latent(1 | unit, d = 1, unique = FALSE)", verb, lhs))
  fit <- gllvmTMB(form, wide, unit = "unit", family = family, control = control)
  stopifnot(fit$opt$convergence == 0L)
  rows <- prediction_rows(fit, "trait")
  stopifnot(identical(rows$response, rep(letters[1:3], n)),
            identical(rows$unit, rep(as.character(seq_len(n)), each = 3L)))
  emit(rows, paste0(name, "-wide"))
  pick <- c(10L, 4L, 12L, 1L, 10L)
  fresh <- fit$data[pick, c("unit", "trait"), drop = FALSE]
  fresh$unit <- as.character(fresh$unit)
  fresh$unit[2L] <- "unseen-unit"
  new_link <- suppressMessages(predict(fit, newdata = fresh))
  new_response <- suppressMessages(predict(fit, newdata = fresh, type = "response"))
  new_fixed <- suppressMessages(predict(fit, newdata = fresh, type = "response", re_form = ~0))
  link_expected <- rows$link[pick]
  response_expected <- rows$observed[pick]
  link_expected[2L] <- rows$fixed_link[pick[2L]]
  response_expected[2L] <- rows$fixed_response[pick[2L]]
  stopifnot(identical(as.character(new_link$unit), fresh$unit),
            identical(as.character(new_link$trait), as.character(fresh$trait)),
            identical(new_link[c("unit", "trait")], new_response[c("unit", "trait")]),
            identical(new_link[c("unit", "trait")], new_fixed[c("unit", "trait")]),
            isTRUE(all.equal(new_link$est, link_expected, tolerance = 1e-10)),
            isTRUE(all.equal(new_response$est, response_expected, tolerance = 1e-10)),
            isTRUE(all.equal(new_fixed$est, rows$fixed_response[pick], tolerance = 1e-10)))
  unknown <- fresh
  unknown$trait <- as.character(unknown$trait)
  unknown$trait[1L] <- "unseen-response"
  failure <- suppressMessages(tryCatch(predict(fit, newdata = unknown), error = identity))
  stopifnot(inherits(failure, "gllvmTMB_predict_unseen_level"))
  emit(data.frame(unit = new_link$unit, response = new_link$trait, link = new_link$est,
                  observed = new_response$est, fixed = new_fixed$est), paste0(name, "-newdata"))

  if ("--wide-newdata-response" %in% args) {
    modern <- setNames(fresh, c("unit", "response"))
    for (scale in c("link", "response")) {
      for (conditioning in list(~., ~0)) {
        old <- suppressMessages(predict(fit, newdata = fresh, type = scale, re_form = conditioning))
        current <- suppressMessages(predict(fit, newdata = modern, type = scale, re_form = conditioning))
        stopifnot(identical(current, setNames(old, c("unit", "response", "est"))))
      }
    }
    unseen <- transform(modern, response = "unseen-response")
    failure <- suppressMessages(tryCatch(predict(fit, newdata = unseen), error = identity))
    stopifnot(inherits(failure, "gllvmTMB_predict_unseen_level"))
    cat(name, "fresh response alias matches legacy predictions and refusal\n")
  }

  pars <- fit$opt$par
  phi <- if (name == "zi_nbinom2") as.numeric(fit$report$phi_nbinom2) else rep(NA_real_, 3L)
  emit(data.frame(beta = pars[names(pars) == "b_fix"], loadings = as.numeric(fit$report$Lambda_B),
                  logit_zi = pars[names(pars) == "logit_zi"], zi = as.numeric(fit$report$zi), phi),
       paste0(name, "-parameters"))

  if (grouped) {
    d$response <- factor(d$trait, labels = letters[1:3])
    d$trait <- d$response
    d$unit <- factor(d$site)
    d$failure <- d$trials - d$y
    order <- c(seq.int(2L, nrow(d), 2L), seq.int(1L, nrow(d), 2L))
    shuffled <- d[order, ]
    fit_long <- if (preferred) {
      gllvmTMB(cbind(y, failure) ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE),
               shuffled, response = "response", unit = "unit", family = family, control = control)
    } else {
      gllvmTMB(cbind(y, failure) ~ 0 + trait + latent(0 + trait | unit, d = 1, unique = FALSE),
               shuffled, trait = "trait", unit = "unit", family = family, control = control)
    }
    stopifnot(fit_long$opt$convergence == 0L)
    long_rows <- prediction_rows(fit_long, if (preferred) "response" else "trait")
    stopifnot(identical(long_rows$response, as.character(shuffled$response)),
              identical(long_rows$unit, as.character(shuffled$unit)))
    emit(long_rows, "zi_binomial-long")

    wide$a[1L] <- wide$af[1L] <- 0L
    fit_zero <- gllvmTMB(form, wide, unit = "unit", family = family, control = control)
    zero_rows <- prediction_rows(fit_zero, "trait")
    cell <- zero_rows$response == "a" & zero_rows$unit == "1"
    stopifnot(sum(cell) <= 1L)
    emit(data.frame(retained = sum(cell), finite = sum(is.finite(zero_rows$observed[cell]))),
         "zi_binomial-zero-row")
  }
}
