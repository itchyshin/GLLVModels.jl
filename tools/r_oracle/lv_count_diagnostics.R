# Rscript --vanilla lv_count_diagnostics.R interior.csv boundary.csv poisson.csv output-dir
library(gllvmTMB)
args <- commandArgs(TRUE)
interior <- read.csv(args[1])
boundary <- read.csv(args[2])
poisson_data <- read.csv(args[3])
out <- args[4]
dir.create(out, showWarnings=FALSE, recursive=TRUE)
preferred <- "responses" %in% getNamespaceExports("gllvmTMB")
response_name <- if (preferred) "response" else "trait"
make_fit <- function(data, family, se, layout, cap=FALSE) {
  labels <- setdiff(names(data), c("unit", "x"))
  if (layout == "wide") {
    lhs <- sprintf("%s(%s)", if (preferred) "responses" else "traits", paste(labels, collapse=","))
    formula <- as.formula(paste(lhs, "~ 1 + latent(1|unit,d=1,lv=~x)"))
    table <- data
  } else {
    table <- data.frame(unit=rep(data$unit, length(labels)), x=rep(data$x, length(labels)),
                        label=rep(labels, each=nrow(data)), value=unlist(data[labels], use.names=FALSE))
    names(table)[3] <- response_name
    table <- table[rev(seq_len(nrow(table))), ]
    formula <- as.formula(sprintf("value ~ 0 + %s + latent(0+%s|unit,d=1,lv=~x)",
                                  response_name,response_name))
  }
  optimizer <- if (cap) list(control=list(iter.max=1L,eval.max=10L)) else list()
  spec <- list(formula, table, unit="unit", family=family, silent=TRUE,
               control=gllvmTMBcontrol(se=se,n_init=1L,init_jitter=0,optArgs=optimizer))
  if (layout == "long") spec[[response_name]] <- response_name
  suppressWarnings(suppressMessages(do.call(gllvmTMB,spec)))
}
cases <- list(interior=list(interior, nbinom2(), TRUE,"wide"),
              skipped=list(interior,nbinom2(),FALSE,"long"),
              boundary=list(boundary,nbinom2(),FALSE,"wide"),
              boundary_se=list(boundary,nbinom2(),TRUE,"long"),
              poisson=list(poisson_data,poisson(),TRUE,"long"),
              capped=list(interior,nbinom2(),FALSE,"wide",TRUE))
for (name in names(cases)) {
  fit <- do.call(make_fit, cases[[name]])
  report <- suppressWarnings(suppressMessages(check_gllvmTMB(fit,laplace_accuracy=FALSE)))
  write.table(as.data.frame(report),file.path(out,paste0(name,".tsv")),
              sep="\t",row.names=FALSE,quote=FALSE)
  if (name == "interior") {
    stricter <- check_gllvmTMB(fit,laplace_accuracy=FALSE,phi_nbinom2_ceiling_thresh=1)
    write.table(as.data.frame(stricter),file.path(out,"custom.tsv"),
                sep="\t",row.names=FALSE,quote=FALSE)
  }
}
