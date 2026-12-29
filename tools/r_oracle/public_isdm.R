library(gllvmTMB)
args <- commandArgs(TRUE)
target <- args[[1L]]
selector <- if ("--candidate-names" %in% args) list(response = "response") else list(trait = "response")
options(digits = 17L)
set.seed(7L)
units <- paste0("c", seq_len(30L))
env <- as.numeric(scale(runif(length(units))))
input <- do.call(rbind, lapply(c("gbif", "literature", "survey"), function(source) {
  data <- expand.grid(unit = units, response = c("sp1", "sp2"))
  data$env <- env[match(data$unit, units)]
  data$isdm_source <- source
  data$log_support <- log(if (source == "survey") 0.9 else 1.5)
  data
}))
input$obs <- sin(seq_len(nrow(input)) / 3)
input$response <- factor(input$response)
input$unit <- factor(input$unit)
input$row <- seq_len(nrow(input))
set.seed(924L)
unit_score <- rnorm(nlevels(input$unit))
eta <- c(-0.2, 0.15)[input$response] + c(0.3, -0.25)[input$response] * input$env +
  c(0.7, -0.8)[input$response] * unit_score[input$unit] + 0.35 * input$obs
detection <- input$isdm_source == "survey"
input$value[!detection] <- rpois(sum(!detection),
  exp(eta[!detection] + input$log_support[!detection]))
input$value[detection] <- rbinom(sum(detection), 1L,
  -expm1(-exp(eta[detection] + input$log_support[detection])))
declared <- isdm_sources(
  literature = isdm_source(poisson(), ~ 1 + obs),
  survey = binomial("cloglog"),
  gbif = isdm_source(poisson(), observation = ~ 1 + obs)
)
stopifnot(identical(names(declared), c("literature", "survey", "gbif")))
formula <- value ~ 0 + response + response:env + offset(log_support) +
  latent(0 + response | unit, d = 1, unique = FALSE)
fit_sources <- function(data, ...) {
  do.call(gllvmTMB, c(list(formula = formula, data = data, unit = "unit",
    family = declared, silent = TRUE, control = gllvmTMBcontrol(se = FALSE, n_init = 1L),
    ...), selector))
}
f <- fit_sources(input)
stopifnot(f$opt$convergence == 0L)
selected <- input[c(128L, 12L, 80L, 107L, 17L, 141L), ]
trained <- predict(f, type = "link")$est
conditional <- predict(f, newdata = selected, type = "link")$est
population <- predict(f, newdata = selected, type = "link", re_form = ~0)$est
stopifnot(max(abs(conditional - trained[selected$row])) < 1e-12,
          max(abs(conditional - population)) > 0.05)
stopifnot(length(trained) == nrow(input), length(population) == nrow(selected))
response <- predict(f, newdata = selected, type = "response")$est
unseen <- selected
unseen$unit <- "new-unit"
fresh <- predict(f, newdata = unseen, type = "link")$est
stopifnot(max(abs(fresh - population)) < 1e-12)
write_data <- function(data, file) {
  write.table(data, file.path(target, file), sep = "\t", quote = FALSE, row.names = FALSE)
}
write_data(input, "data.tsv")
write_data(data.frame(row = selected$row, source = selected$isdm_source,
  response_label = selected$response, training = trained[selected$row],
  conditional, population, fresh, response), "prediction.tsv")
write_data(data.frame(loglik = -f$opt$objective, nobs = nobs(f)), "metrics.tsv")
L <- as.matrix(f$report$Lambda_B)
write_data(as.data.frame(tcrossprod(L)), "covariance.tsv")

missing_rows <- c(3L, 78L, 142L)
dropped <- input
dropped$value[missing_rows] <- NA_real_
d <- fit_sources(dropped, missing = miss_control(response = "drop"))
stopifnot(d$opt$convergence == 0L, nobs(d) == nrow(input) - length(missing_rows))
retained <- which(!is.na(dropped$value))
write_data(data.frame(row = retained, eta = predict(d, type = "link")$est), "dropped.tsv")
write_data(data.frame(loglik = -d$opt$objective, nobs = nobs(d)), "dropped-metrics.tsv")
design <- f$tmb_data$X_fix
stopifnot(nrow(design) == nrow(input), ncol(design) == length(f$X_fix_names))
for (source in c("gbif", "literature")) {
  columns <- startsWith(f$X_fix_names, paste0("isdm_source:", source, ":"))
  stopifnot(sum(columns) == 2L, all(design[input$isdm_source != source, columns] == 0))
}
b <- f$opt$par[names(f$opt$par) == "b_fix"]
stopifnot(length(b) == length(f$X_fix_names))
write_data(data.frame(column = f$X_fix_names, estimate = unname(b)), "coefficients.tsv")
guards <- list(
  unnamed = function() isdm_sources(poisson(), binomial("cloglog")),
  duplicate = function() do.call(isdm_sources, setNames(list(poisson(), poisson()), c("a", "a"))),
  detection_only = function() isdm_sources(a = binomial("cloglog"), b = binomial("cloglog")),
  inadmissible_law = function() isdm_sources(a = poisson(), b = binomial("logit")),
  two_sided = function() isdm_source(poisson(), y ~ obs),
  weights = function() fit_sources(input, weights = rep(1, nrow(input)))
)
failures <- vapply(guards, function(call) {
  error <- tryCatch(call(), error = identity)
  stopifnot(inherits(error, "error"))
  paste(class(error)[1L], gsub("\n", " ", conditionMessage(error)), sep = ": ")
}, character(1L))
write.table(data.frame(guard = names(failures), failure = unname(failures)),
  file.path(target, "guards.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
cat("Pinned integrated-source complete and dropped fits passed.\n")
