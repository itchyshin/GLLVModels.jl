library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[1L]
dir.create(out, recursive=TRUE, showWarnings=FALSE)
helper <- if ("--responses" %in% args) "responses" else "traits"
set.seed(418L)
n <- 60L
z <- rnorm(n)
data <- data.frame(unit=seq_len(n), a=.20+.75*z+rnorm(n,sd=.5),
                   b=-.1-.62*z+rnorm(n,sd=.5), c=.9+.45*z+rnorm(n,sd=.5))
counts <- data.frame(unit=seq_len(n),a=rpois(n,exp(.8+.5*z)),
                     b=rpois(n,exp(1-.3*z)),c=rpois(n,exp(.4+.4*z)))
long <- data.frame(unit=rep(data$unit,3L),
                   response=rep(c("a","b","c"),each=n),
                   value=c(data$a,data$b,data$c))
cases <- list(gaussian=list(data,gaussian(),TRUE),
              gaussian_long=list(long,gaussian(),TRUE),
              gaussian_no_se=list(data,gaussian(),FALSE),
              poisson=list(counts,poisson(),TRUE))
formula <- as.formula(paste0(helper,"(a,b,c) ~ 1 + latent(1 | unit,d=1,unique=FALSE)"))
options(digits=17)
for (name in names(cases)) {
  case <- cases[[name]]
  case_formula <- if (name == "gaussian_long") {
    value ~ 0 + response + latent(0 + response | unit,d=1,unique=FALSE)
  } else formula
  controls <- list(case_formula,case[[1L]],unit="unit",family=case[[2L]],
                   control=gllvmTMBcontrol(se=case[[3L]]))
  if (name == "gaussian_long") {
    selector <- if (helper == "responses") "response" else "trait"
    controls[[selector]] <- "response"
  }
  fit <- suppressWarnings(suppressMessages(do.call(gllvmTMB, controls)))
  stopifnot(fit$opt$convergence == 0L)
  original <- fit$tmb_data$y
  native_template <- fit$tmb_obj$simulate(complete=TRUE)$y
  public_draw <- simulate(fit,nsim=1L,seed=420L)
  stopifnot(identical(native_template,original),
            length(public_draw)==length(original),
            any(as.numeric(public_draw)!=as.numeric(original)))
  modes <- expand.grid(n_sim=c(1L,12L),estimate=c(FALSE,TRUE))
  modes$class <- vapply(seq_len(nrow(modes)),function(i) {
    res <- tryCatch(gllvmTMB_check_consistency(fit,n_sim=modes$n_sim[i],seed=420L,
                                               estimate=modes$estimate[i]), error=identity)
    stopifnot(inherits(res,"gllvmTMB_check_consistency_simulation_unavailable"))
    class(res)[1L]
  },character(1))
  default <- tryCatch(gllvmTMB_check_consistency(fit),error=identity)
  stopifnot(inherits(default,"gllvmTMB_check_consistency_simulation_unavailable"))
  write.table(case[[1L]],file.path(out,paste0(name,"-data.tsv")),sep="\t",row.names=FALSE)
  write.table(modes,file.path(out,paste0(name,"-refusals.tsv")),sep="\t",row.names=FALSE)
  writeLines(format(as.numeric(logLik(fit)),digits=17),file.path(out,paste0(name,"-ll.txt")))
}

# The checked public R fits refuse above. Exercise the S3 printer separately
# with controlled results, including its messages and printed means.
options(cli.num_colors=1L, cli.unicode=FALSE, width=100L, digits=7L)
scored_report <- function(n_sim, p, diagnostics, marginal_bias=numeric(),
                          flagged=character(), joint_p=NA_real_) {
  structure(list(n_sim=n_sim, marginal_p_value=p, joint_p_value=joint_p,
                 diagnostics=diagnostics, flagged_parameters=flagged,
                 threshold=.5, marginal_bias=marginal_bias),
            class="gllvmTMB_check_consistency")
}
displays <- list(
  regular=scored_report(12L,.758994057,"no_centring_warning",c(beta=.0211234)),
  singular=scored_report(5L,NA_real_,"information_matrix_singular",c(beta=-.0519234)),
  flagged=scored_report(24L,.0123456,"marginal_score_non_centred",
                        c(beta=.612349,loading=-.70673),c("beta","loading"),.0054321),
  unavailable=scored_report(24L,NA_real_,"marginal_p_value_unavailable")
)
for (name in names(displays)) {
  value <- displays[[name]]
  messages <- capture.output(cells <- capture.output(result <- print(value)), type="message")
  stopifnot(identical(value,result), any(grepl(paste0("n_sim: ",value$n_sim), messages, fixed=TRUE)))
  writeLines(c(messages,cells),file.path(out,paste0("display-",name,".txt")))
}
