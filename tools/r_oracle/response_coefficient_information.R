library(gllvmTMB)
args <- commandArgs(TRUE)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
source <- args[[1L]]
out <- args[[2L]]
read_fixture <- function(name) read.csv(file.path(source, name), check.names = FALSE)
masked <- read_fixture("varied-basis-missing-training.csv")
complete <- read_fixture("training.csv")
K <- as.matrix(read_fixture("kernel.csv"))
rownames(K) <- colnames(K)
wide <- read_fixture("varied-wide-missing.csv")
metadata <- read_fixture("wide-reference-interleaved/metadata.csv")
modern <- "responses" %in% getNamespaceExports("gllvmTMB")
marker <- if (modern) "responses" else "traits"
key <- if (modern) "response" else "trait"
names(metadata)[1L] <- "trait"
ctl <- gllvmTMBcontrol(se = FALSE)

run <- function(kind, policy, se = FALSE) {
  data <- if (kind == "wide") wide else if (kind == "estimated") complete else masked
  if (kind != "wide") data[[key]] <- factor(data$trait, levels = colnames(K))
  response <- if (kind == "wide") paste0(marker, "(", paste(colnames(K), collapse=", "), ")") else "value"
  group <- if (kind == "wide") "trait" else key
  rhs <- switch(kind,
      iid = paste0("1 + x_var + column_coef(1 + x_var | ", group, ")"),
      dense = paste0("1 + x_var + kernel_coef(1 + x_var | ", group, ", K = K, rho = 0.58)"),
      independent = paste0("1 + x_var + kernel_coef(1 + x_var || ", group, ", K = K, rho = 0.58)"),
      slope = paste0("1 + x_var + kernel_slope(x_var | ", group, ", K = K)"),
      estimated = paste0("1 + x + phylo_coef(1 + x | ", group, ", vcv = K)"),
      wide = "0 + pathway + x:pathway + kernel_coef(1 + x | trait, K = K, rho = 0.58)")
  opt <- list(formula = as.formula(paste(response, "~", rhs)), data = data, unit = "unit",
              silent = TRUE, control = gllvmTMBcontrol(se = se),
              missing = miss_control(response = policy))
  if (kind == "wide") opt$column_data <- metadata else opt[[key]] <- key
  fit <- do.call(gllvmTMB, opt)
  ll <- logLik(fit)
  measured <- nobs(fit)
  df <- attr(ll,"df")
  stopifnot(fit$fit_health$convergence_status == "converged",
            measured == attr(ll,"nobs"), measured == if (kind=="estimated") 288L else 267L,
            df.residual(fit) == measured-df,
            abs(AIC(fit) - (-2*as.numeric(ll)+2*df)) < 1e-10,
            abs(AIC(fit,k=3.5) - (-2*as.numeric(ll)+3.5*df)) < 1e-10,
            abs(BIC(fit) - (-2*as.numeric(ll)+log(measured)*df)) < 1e-10)
  data.frame(kind,policy,measured,retained=nrow(fit$data),df,residual=df.residual(fit),
             loglik=as.numeric(ll),aic=AIC(fit),aic_alt=AIC(fit,k=3.5),bic=BIC(fit))
}
cases <- do.call(rbind, lapply(c("iid","dense","independent","slope","wide","estimated"),
                             function(kind) do.call(rbind,lapply(c("drop","include"), function(policy) run(kind,policy)))))
write.table(cases,file.path(out,"reports.tsv"),sep="\t",row.names=FALSE,quote=FALSE)
print(cases)
