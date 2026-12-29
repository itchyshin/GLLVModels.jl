suppressPackageStartupMessages(library(gllvmTMB))
args <- commandArgs(TRUE)
out <- args[[1L]]
helper <- if ("--responses" %in% args) "responses" else "traits"
options(digits=17)
write_case <- function(x,name,header=TRUE) {
  write.table(x,file.path(out,paste0(name,".tsv")),sep="\t",row.names=FALSE,
              col.names=header,quote=FALSE)
}

set.seed(624L)
unit <- seq_len(100L)
z <- rnorm(length(unit))
wide <- data.frame(unit,a=.5+.8*z+rnorm(length(unit),sd=.45),
                   b=-.3+.5*z+rnorm(length(unit),sd=.65),
                   c=1-.65*z+rnorm(length(unit),sd=.35))
long <- data.frame(unit=rep(unit,each=3), label=rep(c("c","a","b"),length(unit)),
                   value=as.vector(t(wide[c("c","a","b")])))
long <- long[rev(seq_len(nrow(long))),]
long$w <- 1
ctl <- gllvmTMBcontrol(se=FALSE,optArgs=list(control=list(rel.tol=1e-12,x.tol=1e-11)))
f <- as.formula(paste0(helper,"(c,a,b) ~ 1 + latent(1 | unit,d=1,unique=FALSE)"))
g <- value ~ 0 + label + latent(0 + label | unit,d=1,unique=FALSE)
grid <- c(2, .5, Inf, 2)
w <- ridge_path(f,wide,gaussian(),tau=grid,unit="unit",control=ctl,silent=TRUE)
l <- ridge_path(g,long,gaussian(),tau=grid,unit="unit",trait="label",weights=w,
                control=ctl,silent=TRUE)
stopifnot(all(w$convergence==0L),all(l$convergence==0L),
          identical(w$tau,rep(sort(grid),each=3L)),identical(w$trait,rep(c("c","a","b"),4L)),
          identical(l$trait,rep(c("a","b","c"),4L)),all(is.na(w$fit_error)),
          all(is.na(l$fit_error)), all(w$communality==1), all(l$communality==1))
write_case(wide,"input")
write_case(long,"long")
write_case(w,"wide-path")
write_case(l,"long-path")
coords <- lapply(sort(unique(grid)),function(tau) {
  control <- ctl
  control$aghq_ridge <- control$loading_ridge <- tau
  control$aghq_ridge_explicit <- control$loading_ridge_explicit <- TRUE
  fit <- suppressWarnings(gllvmTMB(f,wide,family=gaussian(),unit="unit",
                                   control=control,estimator="ml",silent=TRUE))
  stopifnot(fit$opt$convergence==0L)
  c(tau,fit$opt$par[names(fit$opt$par)=="b_fix"],as.numeric(fit$report$Lambda_B),
    fit$report$sigma_eps,as.numeric(logLik(fit)),fit$opt$objective)
})
write_case(do.call(rbind,coords),"coordinates",FALSE)

# Check the print classifier independently of the optimizer, including an Inf
# row with a retained loading but an unsuccessful or unavailable verdict.
ridge_row <- function(response, tau, loading, convergence = rep(0L, length(tau))) {
  data.frame(tau = tau, trait = response, max_loading = loading, communality = .2,
             logLik_at_map = -30, convergence = convergence, fit_error = NA_character_)
}
report_cases <- rbind(
  ridge_row("growth", c(1, 4, Inf), c(1, 1, 1.3)),
  ridge_row("shrink", c(1, 4, Inf), c(1, 2, 1)),
  ridge_row("finite", c(10, 11, Inf), c(1, 1.07, 3), c(0L, 0L, 2L)),
  ridge_row("unknown", c(2, Inf), c(.3, .4), c(0L, NA_integer_)),
  ridge_row("near-zero", c(2, Inf), c(0, 1e-12)),
  ridge_row("duplicate", c(2, 2, Inf), c(1, 2, NA))
)
class(report_cases) <- c("gllvmTMB_ridge_path", "data.frame")
classification <- function(path, ...) {
  lines <- capture.output(print(path, ...))
  header <- grep("Per-trait classification", lines, fixed = TRUE)
  stopifnot(length(header) == 1L)
  trimws(lines[seq.int(header + 1L, length(lines))])
}
default_report <- classification(report_cases)
custom_report <- classification(report_cases, elasticity_thresh = .8,
                                boundary_rel_thresh = .5)
stopifnot(grepl("penalty-determined.*relative change to Inf", default_report[1L]),
          grepl("interior.*-50.0%", default_report[2L]),
          grepl("penalty-determined.*log-log elasticity.*did not converge", default_report[3L]),
          grepl("insufficient.*did not converge", default_report[4L]),
          grepl("penalty-determined", default_report[5L]),
          grepl("insufficient", default_report[6L]),
          grepl("interior", custom_report[1L]),
          grepl("interior", custom_report[3L]))
write_case(report_cases, "report-cases")
writeLines(default_report, file.path(out, "report-default.txt"))
writeLines(custom_report, file.path(out, "report-custom.txt"))
writeLines(classification(w), file.path(out, "report-wide-fit.txt"))
writeLines(classification(l), file.path(out, "report-long-fit.txt"))
