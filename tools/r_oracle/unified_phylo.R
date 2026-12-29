# Rscript --vanilla unified_phylo.R responses.csv tree.newick out [--legacy]
library(gllvmTMB)
args <- commandArgs(TRUE)
wide <- read.csv(args[1])
tree <- ape::read.tree(args[2])
out <- args[3]
dir.create(out, showWarnings = FALSE, recursive = TRUE)
modern <- "responses" %in% getNamespaceExports("gllvmTMB") && !("--legacy" %in% args)
helper <- if (modern) "responses" else "traits"
label <- if (modern) "response" else "trait"
long <- data.frame(unit = rep(wide$unit, each = 4L),
                   cluster = rep(wide$cluster, each = 4L),
                   role = rep(letters[1:4], times = nrow(wide)),
                   x = rep(wide$x, each = 4L),
                   value = as.vector(t(as.matrix(wide[, letters[1:4]]))))
names(long)[3L] <- label
levels <- sort(unique(wide$cluster))
A <- ape::vcv(tree, corr = TRUE)[levels, levels]
control <- gllvmTMBcontrol(se = FALSE, optArgs = list(control = list(
  rel.tol = 1e-12, sing.tol = 1e-12, x.tol = 1e-12, eval.max = 4000L, iter.max = 3000L)))

fit_one <- function(term, layout) {
  lhs <- if (layout == "wide") sprintf("%s(a,b,c,d) ~ 1+shared(x)", helper) else
    sprintf("value ~ 0+%s+x", label)
  formula <- as.formula(paste(lhs, "+", term), env = parent.frame())
  call <- list(formula, if (layout == "wide") wide else long,
               unit = "unit", cluster = "cluster", control = control, silent = TRUE)
  if (layout == "long") call[[label]] <- label
  messages <- character()
  fit <- withCallingHandlers(do.call(gllvmTMB, call), warning = function(w) {
    messages <<- c(messages, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  list(fit = fit, messages = messages)
}


response_bar <- sprintf("0+%s|cluster", label)
cases <- list(
  wide_scalar = c("wide", "phylo(1|cluster,tree=tree)", "phylo_indep(1|cluster,tree=tree,common=TRUE)", "scalar"),
  long_scalar = c("long", "phylo(1|cluster,mode='scalar',tree=tree)", sprintf("phylo_indep(%s,tree=tree,common=TRUE)",response_bar), "scalar"),
  bare = c("long", "phylo(cluster,vcv=A)", sprintf("phylo_indep(%s,vcv=A,common=TRUE)",response_bar), "scalar"),
  indep = c("long", sprintf("phylo(%s,mode='indep',tree=tree)",response_bar), sprintf("phylo_indep(%s,tree=tree)",response_bar), "independent"),
  diag = c("long", sprintf("phylo(%s,mode='diag',tree=tree)",response_bar), sprintf("phylo_indep(%s,tree=tree)",response_bar), "independent"),
  dep = c("long", sprintf("phylo(%s,mode='dep',tree=tree)",response_bar), sprintf("phylo_dep(%s,tree=tree)",response_bar), "dependent"),
  latent_default = c("long", sprintf("phylo(%s,mode='latent',tree=tree)",response_bar), "phylo_latent(cluster,tree=tree)", "latent"),
  latent_two = c("long", sprintf("phylo(%s,mode='latent',tree=tree,d=2)",response_bar), "phylo_latent(cluster,tree=tree,d=2)", "latent"),
  latent_unique = c("long", sprintf("phylo(%s,mode='latent',tree=tree,unique=TRUE)",response_bar), "phylo_latent(cluster,tree=tree,unique=TRUE)", "latent")
)
for (family in c("phylo","animal")) for (kind in c("scalar","unique")) {
  marker <- paste(family,kind,sep="_")
  provider <- if (family=="phylo") "tree=tree" else "A=A"
  canonical <- sprintf("%s_indep(%s,%s,common=%s)",family,response_bar,provider,
                       if(kind=="scalar") "TRUE" else "FALSE")
  cases[[paste0(marker,"_bar")]] <- c("long",sprintf("%s(%s,%s)",marker,response_bar,provider),
                                     canonical,if(kind=="scalar") "scalar" else "independent")
}

covariance <- function(fit, kind) {
  if (kind == "scalar") return(diag(as.numeric(fit$report$lam_phy),4L))
  extract_Omega(fit, tiers="phy",link_residual="none")$Omega
}
for (name in names(cases)) {
  spec <- cases[[name]]
  old <- fit_one(spec[2L],spec[1L])$fit
  current <- fit_one(spec[3L],spec[1L])$fit
  V <- covariance(old,spec[4L])
  stopifnot(nobs(old)==256L, nobs(old)==nobs(current),
            max(abs(V-covariance(current,spec[4L])))<1e-10,
            abs(as.numeric(logLik(old))-as.numeric(logLik(current)))<1e-10,
            max(abs(fitted(old)-fitted(current)))<1e-10)
  write.table(c(nobs(old), as.numeric(logLik(old)), gllvmTMB:::.gllvmTMB_b_fix_values(old)),
              file.path(out,paste0(name,"-fit.tsv")),sep="\t",row.names=FALSE,col.names=FALSE)
  write.table(V,file.path(out,paste0(name,"-covariance.tsv")),sep="\t",row.names=FALSE,col.names=FALSE)
  write.table(fitted(old),file.path(out,paste0(name,"-means.tsv")),sep="\t",row.names=FALSE,col.names=FALSE)
}
refused <- function(term, text) {
  message <- tryCatch(fit_one(term,"long"),error=conditionMessage)
  stopifnot(is.character(message),grepl(text,message,fixed=TRUE))
}
refused(sprintf("phylo(%s,tree=tree)",response_bar),"requires")
refused("phylo(1|cluster,mode='indep',tree=tree)","degenerate")
refused(sprintf("phylo(%s,mode='unknown',tree=tree)",response_bar),"not a recognised mode")
cat("Thirteen ordinary relationship formula pairs and three mode refusals passed.\n")
