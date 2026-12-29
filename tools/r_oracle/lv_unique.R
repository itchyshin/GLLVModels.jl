# Rscript --vanilla lv_unique.R gaussian-latent-predictor.csv output-dir
library(gllvmTMB)
args <- commandArgs(TRUE)
out <- args[2L]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
wide <- read.csv(args[1L])
response_names <- c("a", "b", "c")
is_candidate <- "responses" %in% getNamespaceExports("gllvmTMB")
helper <- if (is_candidate) "responses" else "traits"
label <- if (is_candidate) "response" else "trait"
set.seed(87271)
n2 <- 124L
x2 <- seq(-1.2, 1.4, length.out = n2) + 1.5
L <- rbind(c(.8,0),c(-.3,.7),c(.4,-.3),c(.35,.45),c(.5,.3),c(-.2,.4))
Z <- c(.55,-.39) %o% (x2-mean(x2)) + matrix(rnorm(2*n2),2,n2)
Y <- c(.1,.35,-.2,0,.77,-.62) + L%*%Z + c(.29,.31,.23,.36,.28,.27)*matrix(rnorm(6*n2),6,n2)
rank2 <- data.frame(unit=sprintf("u%03d",seq_len(n2)),x=x2,
                    a=Y[1,],b=Y[2,],c=Y[3,],d=Y[4,],e=Y[5,],f=Y[6,])
write.table(rank2, file.path(out,"rank-two-data.tsv"), sep="\t", quote=FALSE, row.names=FALSE)

for (case in c("default", "explicit", "known", "fixed", "boundary22", "boundary40", "rank2")) {
  unique <- switch(case, default = "", explicit = ",unique=TRUE", known = ",unique=TRUE",
                  fixed = ",unique=FALSE", "")
  data <- if (case == "rank2") rank2 else wide
  keys <- if (case == "rank2") letters[1:6] else response_names
  wide_keys <- if (case == "rank2") keys else c("c","a","b")
  rank_requested <- if (case == "rank2") 2L else 1L
  n <- nrow(data)
  long <- data.frame(unit = rep(data$unit, length(keys)), label = rep(keys, each = n),
                     x = rep(data$x, length(keys)), value = unlist(data[keys], use.names = FALSE))
  names(long)[2L] <- label
  long <- long[rev(seq_len(nrow(long))), , drop = FALSE]
  for (layout in c("wide", "long")) {
    formula <- if (layout == "wide") {
      as.formula(sprintf("%s(%s) ~ 1 + latent(1|unit,d=%d,lv=~x%s)", helper,
                         paste(wide_keys, collapse=","), rank_requested, unique))
    } else {
      as.formula(sprintf("value ~ 0 + %s + latent(0+%s|unit,d=%d,lv=~x%s)", label, label, rank_requested, unique))
    }
    spec <- list(formula, if (layout == "wide") data else long,
                 unit = "unit", silent = TRUE,
                 control = gllvmTMBcontrol(n_init = 1L, init_jitter = 0))
    if (layout == "long") spec[[label]] <- label
    spec$known_sigma_eps <- switch(case, known=.08, fixed=.20, boundary22=.22, boundary40=.40, NULL)
    fit <- suppressMessages(suppressWarnings(do.call(gllvmTMB, spec)))
    stopifnot(fit$opt$convergence == 0L)
    save <- function(data, field) {
      write.table(data, file.path(out, paste0(case, "-", layout, "-", field, ".tsv")),
                  sep = "\t", row.names = FALSE, quote = FALSE, na = "NA")
    }
    save(data.frame(loglik = as.numeric(logLik(fit)), sigma = fit$report$sigma_eps,
                    count = nobs(fit)), "fit")
    save(extract_lv_effects(fit), "axis")
    save(extract_lv_effects(fit, type = "trait_effect", conf.level = .90), "effects")
    for (component in c("mean", "innovation", "total")) {
      sc <- extract_ordination(fit, component = component)$scores
      save(data.frame(unit = rownames(sc), sc), component)
    }
    for (mode in c("conditional", "fixed")) {
      tab <- predict(fit, re_form = if (mode == "fixed") ~0 else NULL)
      save(data.frame(unit = tab$unit, response = tab[[fit$trait_col]], est = tab$est), mode)
    }
    if (layout == "long") {
      grid <- long[long$unit %in% c("u001","u002"), , drop = FALSE]
      grid$unit[grid$unit == "u002"] <- "new_unit"
      grid$x <- grid$x + 3
      tab <- suppressMessages(predict(fit, newdata = grid))
      save(data.frame(unit=tab$unit,response=tab[[fit$trait_col]],est=tab$est), "fresh")
    }
    for (part in c("shared", "total")) {
      S <- extract_Sigma(fit, part = part, link_residual = "none")$Sigma
      save(data.frame(response = rownames(S), S, check.names = FALSE), paste0("sigma-", part))
    }
    if (case != "fixed") {
      unique_diagonal <- extract_Sigma(fit, part = "unique")$s
      save(data.frame(response=names(unique_diagonal), variance=as.numeric(unique_diagonal)), "sigma-unique")
    }
    part <- VP(fit)
    save(data.frame(response = rownames(part), part, check.names = FALSE), "vp")
  }
}
