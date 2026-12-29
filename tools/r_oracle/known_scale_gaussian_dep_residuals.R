# Exact residuals for the complete known-SD Gaussian dependent unit fit.
library(gllvmTMB)
args <- commandArgs(TRUE)
if (length(args) != 2L) stop("Usage: known_scale_gaussian_dep_residuals.R INPUT.csv OUTPUT")
wide <- read.csv(args[[1]])
out <- args[[2]]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
helper <- if ("responses" %in% getNamespaceExports("gllvmTMB")) "responses" else "traits"
label <- if (helper=="responses") "response" else "trait"
names(wide)[names(wide)=="id"] <- "unit"
labels <- letters[1:4]
long <- do.call(rbind, lapply(labels,function(x) {
  data <- data.frame(unit=wide$unit,value=wide[[x]])
  data[[label]] <- x
  data
}))
long <- long[rev(seq_len(nrow(long))),]
sd <- .30
control <- gllvmTMBcontrol(optimizer="optim",
                           optArgs=list(method="BFGS",control=list(reltol=1e-13)))
w <- gllvmTMB(as.formula(sprintf("%s(a,b,c,d) ~ 1 + dep(1 | unit)",helper)),
               wide,unit="unit",known_sigma_eps=sd,control=control)
fl <- as.formula(sprintf("value ~ 0 + %s + dep(0 + %s | unit)",label,label))
request <- list(fl,long,unit="unit",known_sigma_eps=sd,control=control)
request[[label]] <- label
l <- do.call(gllvmTMB,request)
emit <- function(table,key) {
  for (name in c("observed","cdf_lower","cdf_upper","u","residual")) {
    table[[name]] <- sprintf("%.17g", table[[name]])
  }
  write.table(table,file.path(out,paste0(key,".tsv")),
              sep="\t",row.names=FALSE,quote=FALSE)
}
for (layout in c("wide","long")) {
  fit <- if (layout=="wide") w else l
  set.seed(17)
  saved <- .Random.seed
  a <- residuals(fit)
  u <- residuals(fit,scale="uniform")
  selected <- residuals(fit,trait=c("unknown","b"),seed=103.5,condition_on_RE=FALSE)
  stopifnot(nrow(a)==256L, nrow(selected)==64L, identical(.Random.seed,saved),
            identical(selected$.row,a$.row[a$trait=="b"]),
            identical(selected$residual,a$residual[a$trait=="b"]),
            all(selected$seed==103.5),
            identical(attr(a,"method"),"exact_family_cdf"))
  stopifnot(identical(u, residuals(fit,type="r",scale="u",condition_on_RE="ignored")))
  missing_reason <- tryCatch(residuals(fit,trait=NA),error=conditionMessage)
  stopifnot(is.character(missing_reason), grepl("No rows matched",missing_reason,fixed=TRUE))
  reason <- tryCatch(residuals(fit,trait="unknown"),error=conditionMessage)
  stopifnot(is.character(reason), grepl("No rows matched",reason,fixed=TRUE))
  z <- (a$observed - predict(fit)$est) / sd
  stopifnot(max(abs(a$residual-z)) < 1e-12, max(abs(u$residual-pnorm(z))) < 1e-12)
  emit(a,paste0(layout,"-normal"))
  emit(u,paste0(layout,"-uniform"))
  emit(selected,paste0(layout,"-selected"))
}
tails <- data.frame(unit=seq_len(128),a=c(50,rep(0,127)),b=c(0,-50,rep(0,126)))
tail_fit <- suppressWarnings(gllvmTMB(as.formula(sprintf("%s(a,b) ~ 1 + dep(1 | unit)",helper)),
               tails,unit="unit",known_sigma_eps=5,control=control))
a <- suppressWarnings(residuals(tail_fit))
i <- which(abs(a$observed)==50)
stopifnot(length(i)==2L, a$cdf_lower[i[1L]]==1, a$cdf_lower[i[2L]] < .Machine$double.eps,
          identical(a$u[i],c(1-.Machine$double.eps,.Machine$double.eps)),
          all(is.finite(a$residual[i])))
emit(a[i,],"clipped")
