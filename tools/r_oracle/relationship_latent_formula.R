# Rscript --vanilla relationship_latent_formula.R responses.csv tree.newick out [--legacy]
library(gllvmTMB)
args <- commandArgs(TRUE)
wide <- read.csv(args[1])
tree <- ape::read.tree(args[2])
out <- args[3]
dir.create(out, showWarnings = FALSE, recursive = TRUE)

modern <- "responses" %in% getNamespaceExports("gllvmTMB") && !("--legacy" %in% args)
label <- if (modern) "response" else "trait"
helper <- if (modern) "responses" else "traits"
long <- data.frame(unit = rep(wide$unit, each = 4L), cluster = rep(wide$cluster, each = 4L),
                   x = rep(wide$x, each = 4L), label = rep(letters[1:4], times = nrow(wide)),
                   value = as.vector(t(as.matrix(wide[, letters[1:4]]))))
names(long)[4L] <- label
ctl <- gllvmTMBcontrol(se = FALSE, optArgs = list(control = list(
  rel.tol = 1e-12, sing.tol = 1e-12, x.tol = 1e-12, eval.max = 4000L, iter.max = 3000L)))

fit_one <- function(layout, marker, source, data = NULL) {
  if (layout == "wide") {
    text <- sprintf("%s(a,b,c,d) ~ 1+shared(x)+%s(cluster,%s)", helper, marker, source)
    data <- if (is.null(data)) wide else data
  } else {
    text <- sprintf("value ~ 0+%s+x+%s(cluster,%s)", label, marker, source)
    data <- if (is.null(data)) long else data
  }
  formula <- as.formula(text, env = parent.frame())
  spec <- list(formula, data, unit = "unit", cluster = "cluster", control = ctl, silent = TRUE)
  if (layout == "long") spec[[label]] <- label
  suppressWarnings(suppressMessages(do.call(gllvmTMB, spec)))
}



labels <- sort(unique(wide$cluster))
C <- ape::vcv.phylo(tree,corr=TRUE)[labels,labels]
Q <- solve(C)
Qs <- Matrix::Matrix(Q,sparse=TRUE)
d_bound <- 2L
parents <- head(labels, length(labels) %/% 2L)
ped <- data.frame(id = labels, sire = c(rep(NA_character_, length(parents)), parents),
                  dam = c(rep(NA_character_, length(parents)), rev(parents)))
for (marker in c("phylo_latent","animal_latent")) {
  named_source <- if (marker=="phylo_latent") "tree=tree" else "A=C"
  variants <- c(default=named_source,
                rank_two=paste(named_source,"d=d_bound","rho=.55",sep=","),
                unique=paste(named_source,"d=1","unique=TRUE","rho=.55",sep=","),
                inverse=if (marker=="phylo_latent") "Ainv=Q,d=1" else "Ainv=Qs,d=1")
  if (marker == "animal_latent") variants["pedigree"] <- "pedigree=ped,d=1,unique=TRUE,rho=.55"
  for (setting in names(variants)) {
    for (layout in c("wide","long")) {
      f <- fit_one(layout,marker,variants[[setting]])
      stopifnot(f$opt$convergence==0L)
      covariance <- suppressMessages(extract_Sigma(f,level="phy",link_residual="none"))$Sigma
      file <- function(kind) file.path(out,paste(marker, setting, layout,paste0(kind,".csv"),sep="-"))
      write.csv(covariance,file("covariance"),row.names=FALSE)
      write.csv(data.frame(loglik=as.numeric(logLik(f)),nobs=nobs(f),sigma=f$report$sigma_eps[[1L]]),
                file("fit"),row.names=FALSE)
      write.csv(data.frame(coef=gllvmTMB:::.gllvmTMB_b_fix_values(f)),file("coef"),row.names=FALSE)
    }
  }
  bad_rank <- tryCatch(fit_one("long",marker,paste0(named_source,",d=0,unique=TRUE")),error=identity)
  stopifnot(inherits(bad_rank,"error"),grepl("whole number >= 1",conditionMessage(bad_rank),fixed=TRUE))
}
cat("18 labelled covariance cases and two rank refusals passed.\n")
