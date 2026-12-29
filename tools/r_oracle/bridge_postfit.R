library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
args <- commandArgs(TRUE)
out <- args[[1L]]
wide_verb <- if ("--responses" %in% args) "responses" else "traits"
for (tag in c("gaussian", "poisson", "poisson-masked")) {
  family <- sub("-masked$", "", tag)
  read_payload <- function(field) {
    as.matrix(read.table(file.path(out, paste0(tag, "-payload-", field, ".tsv"))))
  }
  payload <- list(
    family = family, alpha = as.numeric(read_payload("alpha")),
    loadings = read_payload("loadings"),
    dispersion = as.numeric(read_payload("dispersion")),
    df = as.numeric(read_payload("df")), nobs = as.numeric(read_payload("nobs")),
    loglik = as.numeric(read_payload("loglik")),
    n_traits = as.numeric(read_payload("n_traits")), n_units = as.numeric(read_payload("n_units")),
    trait_names = as.character(read_payload("labels")),
    unit_names = as.character(read_payload("units")), scores = read_payload("scores"),
    sigma_eps = as.numeric(read_payload("sigma_eps")), bridge_input = list(y = read_payload("y"))
  )
  if (tag == "poisson-masked") payload$bridge_input$mask <- read_payload("mask") != 0
  fit <- structure(gllvmTMB:::.gllvm_julia_normalise_result(payload), class = c("gllvmTMB_julia", "list"))
  for (type in c("link", "response")) {
    frame <- predict(fit, type = type)
    matrix <- fitted(fit, type = type)
    stopifnot(identical(names(frame), c("trait", "unit", "est")),
              identical(frame$trait, rep(payload$trait_names, length(payload$unit_names))),
              identical(frame$unit, rep(payload$unit_names, each = length(payload$trait_names))),
              identical(dimnames(matrix), list(payload$trait_names, payload$unit_names)),
              identical(frame$est, as.vector(matrix)))
    write.table(frame, file.path(out, paste0(tag, "-r-predict-", type, ".tsv")),
                sep = "\t", row.names = FALSE, col.names = FALSE, quote = FALSE)
  }
  stopifnot(identical(predict(fit), predict(fit, type = "link")),
            identical(fitted(fit), fitted(fit, type = "response")),
            inherits(tryCatch(predict(fit, newdata = data.frame(unit = "new")), error = identity),
                     "gllvmTMB_julia_predict_newdata"))
  if (family == "gaussian") {
    fit$response_mask <- matrix(TRUE, payload$n_traits, payload$n_units)
    fit$response_mask[1L, 2L] <- fit$response_mask[3L, 7L] <- FALSE
    fit$response_mask[, 9L] <- FALSE
  }
  for (type in c("response", "pearson")) {
    value <- residuals(fit, type = type)
    stopifnot(identical(dimnames(value), list(payload$trait_names, payload$unit_names)))
    write.table(value, file.path(out, paste0(tag, "-r-residual-", type, ".tsv")),
                sep = "\t", row.names = FALSE, col.names = FALSE, na = "NA")
  }
  if (tag == "poisson-masked") next
  likelihood <- logLik(fit)
  coefficient <- coef(fit)
  stopifnot(inherits(likelihood, "logLik"), identical(names(coefficient), c("alpha", "loadings")),
            identical(names(coefficient$alpha), payload$trait_names),
            identical(rownames(coefficient$loadings), payload$trait_names),
            identical(attr(likelihood, "df"), payload$df),
            identical(attr(likelihood, "nobs"), payload$nobs))
  units <- as.character(read_payload("units"))
  original_y <- read_payload("y")
  dimnames(original_y) <- list(payload$trait_names, units)
  # Exercise the original R formula parser and Julia-engine adapter. The
  # replacement is the transport endpoint, whose payload was fitted in Julia.
  transport <- function(y, family, num.lv, X, X_lv, mask, sources, ...) {
    response_order <- match(rownames(y), payload$trait_names)
    stopifnot(num.lv == 1L, is.null(X), is.null(X_lv), is.null(mask), is.null(sources),
              !anyNA(response_order),
              isTRUE(all.equal(as.numeric(y), as.numeric(original_y[rownames(y), colnames(y)]))))
    reordered <- payload
    reordered$trait_names <- rownames(y)
    reordered$unit_names <- colnames(y)
    reordered$alpha <- payload$alpha[response_order]
    reordered$loadings <- payload$loadings[response_order, , drop = FALSE]
    reordered$dispersion <- payload$dispersion[response_order]
    reordered$scores <- payload$scores[match(colnames(y), units), , drop = FALSE]
    reordered$bridge_input <- list(y = y)
    structure(gllvmTMB:::.gllvm_julia_normalise_result(reordered), class = c("gllvmTMB_julia", "list"))
  }
  assignInNamespace("gllvm_julia_fit", transport, ns = "gllvmTMB")
  table <- data.frame(unit = units, t(original_y), check.names = FALSE)
  formula <- as.formula(sprintf("%s(r3, r1, r4, r2) ~ 1 + latent(1 | unit, d = 1, unique = FALSE)",
                                wide_verb))
  distribution <- if (family == "gaussian") gaussian() else poisson()
  from_formula <- gllvmTMB(formula, table, unit = "unit", family = distribution, engine = "julia")
  formula_coef <- coef(from_formula)
  stopifnot(identical(logLik(from_formula), likelihood),
            identical(formula_coef$alpha[payload$trait_names], coefficient$alpha),
            identical(formula_coef$loadings[payload$trait_names, , drop = FALSE], coefficient$loadings),
            isTRUE(all.equal(fitted(from_formula)[payload$trait_names, units], fitted(fit))))
  write.table(t(c(as.numeric(likelihood), attr(likelihood, "df"), attr(likelihood, "nobs"))),
              file.path(out, paste0(family, "-r-likelihood.tsv")), sep = "\t",
              row.names = FALSE, col.names = FALSE)
  write.table(data.frame(names(coefficient$alpha), coefficient$alpha, coefficient$loadings),
              file.path(out, paste0(family, "-r-coefficient.tsv")), sep = "\t",
              row.names = FALSE, col.names = FALSE, quote = FALSE)
}
cat("Pinned R accessor and formula dispatch passed for Gaussian and Poisson using transported Julia fits.\n")
