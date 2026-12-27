args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
out <- args[[1L]]
ref_lib <- Sys.getenv("R_LIBS_USER")
stopifnot(nzchar(ref_lib))
library(gllvmTMB, lib.loc = ref_lib)
provenance <- read.dcf(file.path(find.package("gllvmTMB"), "build-provenance.dcf"))
stopifnot(provenance[1L, "GitSHA"] == "0e60c077003aec9b3b138ace1e6bfd416ac72031")

set.seed(241213L)
n_groups <- 30L
reps <- 4L
n_obs <- n_groups * reps
traits <- paste0("t", 1:3)
group_index <- rep(seq_len(n_groups), each = reps)
x <- seq(-1.8, 1.8, length.out = n_obs)[sample.int(n_obs)]
b <- c(0.9, 1.4, 1.1)
lambda <- c(0.7, -0.55, 0.45)
log_mu <- outer(lambda, rnorm(n_groups)[group_index]) + b +
  matrix(rep(0.52 * x, each = 3L), nrow = 3L)
y <- matrix(rpois(length(log_mu), lambda = exp(log_mu)), nrow = 3L)
train_path <- file.path(out, "train.tsv")
write.table(data.frame(group = group_index, x = x, t(y)), train_path,
  sep = "\t", quote = FALSE, row.names = FALSE)
training <- read.delim(train_path)
x <- training$x
y <- t(as.matrix(training[, 3:5]))
data <- data.frame(
  trait = factor(rep(traits, n_obs), levels = traits),
  observation = factor(rep(seq_len(n_obs), each = 3L)),
  group = factor(rep(group_index, each = 3L)),
  x = rep(x, each = 3L), value = as.vector(y)
)

fit <- gllvmTMB(value ~ 0 + trait + x + latent(0 + trait | group, d = 1, unique = FALSE),
  data = data, family = poisson(), trait = "trait", unit = "group",
  control = gllvmTMBcontrol(n_init = 1L, se = FALSE),
  silent = TRUE)
x_new <- c(0.4, -1.4, 1.2, -0.3)
newdata <- data.frame(
  trait = factor(rep(traits, length(x_new)), levels = traits),
  observation = factor(rep(c(8L, 28L, 45L, 86L), each = 3L), levels = levels(data$observation)),
  group = factor(rep(group_index[c(8L, 28L, 45L, 86L)], each = 3L), levels = levels(data$group)),
  x = rep(x_new, each = 3L)
)
reference <- predict(fit, newdata = newdata, type = "response", re_form = ~0)
stopifnot(nrow(reference) == nrow(newdata))
stopifnot(identical(as.character(reference$trait), as.character(newdata$trait)))
stopifnot(identical(as.character(reference$observation), as.character(newdata$observation)))
info <- data.frame(logLik = as.numeric(logLik(fit)), convergence = fit$opt$convergence)
print(info)
write.table(reference[c("observation", "trait", "x", "est")], file.path(out, "predict.tsv"),
  sep = "\t", quote = FALSE, row.names = FALSE)
write.table(info, file.path(out, "fit.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
