# Rscript --vanilla gaussian_source_prediction.R responses.csv tree.newick out [--legacy]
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

fit_one <- function(layout, marker, source, data = NULL, with_factor = FALSE) {
  term <- if (endsWith(marker,"_latent")) "cluster" else if (layout == "wide") "1|cluster" else
    sprintf("0+%s|cluster",label)
  if (layout == "wide") {
    factors <- if (with_factor) "+shared(habitat)" else ""
    text <- sprintf("%s(a,b,c,d) ~ 1+shared(x)%s+%s(%s,%s)", helper, factors, marker, term, source)
    data <- if (is.null(data)) wide else data
  } else {
    factors <- if (with_factor) "+habitat" else ""
    text <- sprintf("value ~ 0+%s+x%s+%s(%s,%s)", label, factors, marker, term, source)
    data <- if (is.null(data)) long else data
  }
  formula <- as.formula(text, env = parent.frame())
  spec <- list(formula, data, unit = "unit", cluster = "cluster", control = ctl, silent = TRUE)
  if (layout == "long") spec[[label]] <- label
  suppressWarnings(suppressMessages(do.call(gllvmTMB, spec)))
}



labels <- sort(unique(wide$cluster))
A <- ape::vcv.phylo(tree,corr=TRUE)[labels,labels]
sources <- c(phylo_indep="tree=tree,rho=.55",phylo_dep="tree=tree,rho=.55",
             phylo_latent="tree=tree,d=1,unique=TRUE,rho=.55",animal_dep="A=A,rho=.55")
for (marker in names(sources)) for (layout in c("wide","long")) {
  fit <- fit_one(layout,marker,sources[[marker]])
  stopifnot(fit$opt$convergence==0L)
  fixed <- as.vector(model.matrix(fit) %*% gllvmTMB:::.gllvmTMB_b_fix_values(fit))
  y <- as.vector(t(as.matrix(wide[,letters[1:4]])))
  B <- suppressMessages(extract_Sigma(fit,level="phy",link_residual="none"))$Sigma
  td <- fit$tmb_data
  K <- solve(as.matrix(td$Ainv_phy_rr))[labels,labels]
  if (isTRUE(as.logical(td$structured_rho_sparse))) K <- .55*K+.45*diag(diag(K))
  marginal <- kronecker(K[wide$cluster,wide$cluster],B)
  sigma <- fit$report$sigma_eps[[1L]]
  expected <- y - sigma^2 * solve(marginal + diag(sigma^2,length(y)),y-fixed)
  training <- predict(fit)
  fixed_training <- predict(fit,re_form=~0)
  stopifnot(max(abs(training$est-expected))<2e-12,
            max(abs(fixed_training$est-fixed))<2e-12,
            max(abs(fitted(fit)-training$est))==0)
  i <- c(31,3,197,102)
  fresh <- long[i,,drop=FALSE]
  fresh$x <- fresh$x+c(1.2,-.4,.5,-.8)
  fresh$value <- NULL
  fresh$cluster[2] <- "unmeasured"
  fresh$cluster[4] <- "outside"
  fixed_expected <- fixed[i]+tail(gllvmTMB:::.gllvmTMB_b_fix_values(fit),1L)*(fresh$x-long$x[i])
  expected_fresh <- fixed_expected+c(expected[i[1]]-fixed[i[1]],0,expected[i[3]]-fixed[i[3]],0)
  actual <- predict(fit,newdata=fresh)
  stopifnot(max(abs(actual$est-expected_fresh))<2e-12,
            identical(as.character(actual$unit),as.character(fresh$unit)))
  name <- function(kind) file.path(out,paste(marker,layout,kind,sep="-"))
  training_rows <- long
  names(training_rows)[4L] <- "response"
  names(fresh)[4L] <- "response"
  write.csv(data.frame(training_rows,est=training$est,fixed=fixed),paste0(name("training"),".csv"),row.names=FALSE)
  write.csv(data.frame(fresh,est=actual$est,fixed=fixed_expected),paste0(name("fresh"),".csv"),row.names=FALSE)
  cat(marker,layout,max(abs(training$est-expected)),max(abs(actual$est-expected_fresh)),"\n")
}
shuffled <- long[rev(seq_len(nrow(long))),,drop=FALSE]
fit <- fit_one("long","phylo_dep",sources[["phylo_dep"]],data=shuffled)
actual <- predict(fit)
actual_label <- if ("response" %in% names(actual)) "response" else "trait"
stopifnot(identical(as.character(actual$unit),as.character(shuffled$unit)),
          identical(as.character(actual[[actual_label]]),as.character(shuffled[[label]])))
names(actual)[names(actual)==actual_label] <- "response"
write.csv(actual,file.path(out,"shuffled-training.csv"),row.names=FALSE)

wide$habitat <- factor(rep(c("edge","core","open"),length.out=nrow(wide)),
                      levels=c("edge","open","core"))
long$habitat <- rep(wide$habitat,each=4L)
for (layout in c("wide","long")) {
  fit <- fit_one(layout,"phylo_dep",sources[["phylo_dep"]],with_factor=TRUE)
  rows <- c(5L,9L,17L,21L)
  fresh <- long[rows,,drop=FALSE]
  fresh$habitat <- factor(rep("core",length(rows)),levels="core")
  fresh$x <- fresh$x+c(.7,-.4,.8,-1.1)
  fresh$cluster[2:3] <- c("unmeasured","outside-tree")
  fresh$value <- NULL
  coefficients <- gllvmTMB:::.gllvmTMB_b_fix_values(fit)
  design <- model.matrix(~x+habitat,
      transform(fresh,habitat=factor(as.character(habitat),levels=levels(wide$habitat))))
  fixed <- coefficients[match(fresh[[label]],letters[1:4])] +
      as.vector(design[,-1L,drop=FALSE]%*%coefficients[5:7])
  training <- predict(fit)
  fixed_training <- predict(fit,re_form=~0)
  conditional <- fixed + (training$est[rows]-fixed_training$est[rows])*c(1,0,0,1)
  predicted <- suppressMessages(predict(fit,newdata=fresh))
  population <- suppressMessages(predict(fit,newdata=fresh,re_form=~0))
  stopifnot(max(abs(predicted$est-conditional))<2e-12,
            max(abs(population$est-fixed))<2e-12)
  names(fresh)[4L] <- "response"
  write.csv(data.frame(fresh,est=predicted$est,fixed=population$est),
            file.path(out,paste0(layout,"-factor.csv")),row.names=FALSE)
}
cat("Eight structured prediction cases, two factor cases and shuffled training passed.\n")
