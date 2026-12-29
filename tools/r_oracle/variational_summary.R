suppressPackageStartupMessages(library(gllvmTMB))
args <- commandArgs(TRUE)
out <- args[[1]]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
options(digits=17)
responses_helper <- if ("--responses" %in% args) "responses" else "traits"
control <- gllvmTMBcontrol(integration="va", se=FALSE, warn_runaway=FALSE)

capture <- function(fit, input, name) {
  report <- summary(fit)
  stopifnot(inherits(report,"summary.gllvmTMB_va"), report$header$status == "healthy")
  write.csv(input, file.path(out,paste0(name,"-data.csv")), row.names=FALSE, na="missing")
  write.csv(as.data.frame(report$header), file.path(out,paste0(name,"-header.csv")), row.names=FALSE)
  write.csv(report$estimates, file.path(out,paste0(name,"-estimate.csv")), row.names=FALSE)
  # The actual fit retains R's lexical call. Test its presence separately
  # and remove it from the copy used to compare the summary body with Julia.
  stopifnot(!is.null(report$call))
  report$call <- NULL
  for (digits in c(3L, 1L)) {
    text <- capture.output(returned <- print(report, digits=digits))
    stopifnot(identical(returned, report))
    writeLines(text, file.path(out,paste0(name,"-",digits,".txt")))
  }
}

set.seed(521L)
n <- 140L
latent_score <- rnorm(n)
response_names <- c("a","b","c","d","e")
measurements <- data.frame(unit=seq_len(n))
for (i in seq_along(response_names)) {
  measurements[[response_names[i]]] <- .25*i + (.32+.1*i)*latent_score + rnorm(n,sd=.6)
}
single <- as.formula(paste0(responses_helper, "(a,b,c,d,e) ~ 1 + latent(1 | unit,d=1,unique=FALSE)"))
g <- gllvmTMB(single, measurements, unit="unit", family=gaussian(), control=control,silent=TRUE)
capture(g, measurements,"gaussian")
set.seed(521L)
counts <- measurements
for (name in response_names) {
  counts[[name]] <- rpois(n, lambda=exp(.5+.35*as.numeric(scale(counts[[name]]))))
}
p <- gllvmTMB(single, counts, unit="unit", family=poisson(), control=control,silent=TRUE)
capture(p, counts,"poisson")

two <- read.csv(args[[2]], na.strings="missing")
pair <- as.formula(paste0(responses_helper, "(r1,r2,r3,r4,r5,r6,r7) ~ 1 + latent(1 | unit,d=2,unique=FALSE)"))
fit <- gllvmTMB(pair, two, unit="unit", family=poisson(), control=control,
               missing=miss_control(response="include"), silent=TRUE)
capture(fit,two,"poisson-two")

trials <- read.csv(args[[3]], na.strings="missing")
lhs <- paste(sprintf("r%d=cbind(s%d,f%d)",1:5,1:5,1:5), collapse=",")
grouped <- as.formula(paste0(responses_helper,"(",lhs,") ~ 1 + latent(1 | unit,d=1,unique=FALSE)"))
jj_control <- gllvmTMBcontrol(integration="va",se=FALSE,warn_runaway=FALSE,va_eval_method="jj")
fit <- gllvmTMB(grouped, trials, unit="unit", family=binomial(), control=jj_control,
               missing=miss_control(response="include"),silent=TRUE)
capture(fit,trials,"grouped-binomial")
