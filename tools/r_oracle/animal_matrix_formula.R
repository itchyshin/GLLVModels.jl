# Rscript --vanilla animal_matrix_formula.R responses.csv covariance.csv out [--legacy]
library(gllvmTMB)
args <- commandArgs(TRUE)
wide <- read.csv(args[1])
K <- as.matrix(read.csv(args[2], check.names = FALSE))
rownames(K) <- colnames(K)
out <- args[3]
dir.create(out, showWarnings = FALSE, recursive = TRUE)

modern <- "responses" %in% getNamespaceExports("gllvmTMB") && !("--legacy" %in% args)
label <- if (modern) "response" else "trait"
helper <- if (modern) "responses" else "traits"
long <- data.frame(unit = rep(wide$unit, each = 4L), cluster = rep(wide$cluster, each = 4L),
                   x = rep(wide$x, each = 4L), label = rep(letters[1:4], times = nrow(wide)),
                   value = as.vector(t(as.matrix(wide[, letters[1:4]]))))
names(long)[4L] <- label
order <- rev(seq_len(nrow(K)))
C <- K[order, order]
Q <- solve(C)
Qs <- Matrix::Matrix(Q, sparse = TRUE)
Z <- diag(nrow(K))
dimnames(Z) <- dimnames(C)
ids <- colnames(C)
founders <- length(ids) %/% 2L
parents <- head(ids, founders)
ped <- data.frame(id = ids, sire = c(rep(NA_character_, founders), parents),
                  dam = c(rep(NA_character_, founders), rev(parents)))
ctl <- gllvmTMBcontrol(se = FALSE, optArgs = list(control = list(
  rel.tol = 1e-12, sing.tol = 1e-12, x.tol = 1e-12, eval.max = 4000L, iter.max = 3000L)))

fit_one <- function(layout, marker, source, data = NULL) {
  if (layout == "wide") {
    text <- sprintf("%s(a,b,c,d) ~ 1+shared(x)+%s(1|cluster,%s)", helper, marker, source)
    data <- if (is.null(data)) wide else data
  } else {
    text <- sprintf("value ~ 0+%s+x+%s(0+%s|cluster,%s)", label, marker, label, source)
    data <- if (is.null(data)) long else data
  }
  formula <- as.formula(text, env = parent.frame())
  spec <- list(formula, data, unit = "unit", cluster = "cluster", control = ctl, silent = TRUE)
  if (layout == "long") spec[[label]] <- label
  suppressWarnings(suppressMessages(do.call(gllvmTMB, spec)))
}

scenarios <- c(dense = "A=C,rho=.55", dense_inverse = "Ainv=Q",
               sparse_inverse = "Ainv=Qs,rho=.55", sparse_full = "Ainv=Qs",
               pedigree = "pedigree=ped,rho=.55", covariance_first = "A=C,Ainv=Z",
               pedigree_first = "pedigree=ped,A=C,Ainv=Z",
               common = "A=C,common=TRUE,rho=.55",
               common_sparse = "Ainv=Qs,common=TRUE,rho=.55",
               common_pedigree = "pedigree=ped,common=TRUE,rho=.55",
               sparse_A = "A=Qs,rho=.55")
for (marker in c("animal_indep", "animal_dep")) {
  for (name in names(scenarios)) {
    if (startsWith(name, "common") && marker == "animal_dep") next
    for (layout in c("wide", "long")) {
      fit <- fit_one(layout, marker, scenarios[[name]])
      stopifnot(fit$opt$convergence == 0L)
      V <- suppressMessages(extract_Sigma(fit, level = "phy", link_residual = "none"))$Sigma
      td <- fit$tmb_data
      precision <- if (startsWith(name, "common")) td$Cphy_inv else td$Ainv_phy_rr
      effective <- solve(as.matrix(precision))
      if (isTRUE(as.logical(td$structured_rho_sparse))) {
        effective <- td$structured_rho_value * effective
        diag(effective) <- td$structured_rho_diagonal[match(rownames(effective), sort(unique(wide$cluster)))]
      }
      path <- function(report) file.path(out, paste(marker, name, layout, paste0(report, ".csv"), sep = "-"))
      write.csv(data.frame(loglik = as.numeric(logLik(fit)), nobs = nobs(fit),
                           sigma = fit$report$sigma_eps[[1L]]), path("fit"), row.names = FALSE)
      write.csv(data.frame(coef = gllvmTMB:::.gllvmTMB_b_fix_values(fit)), path("coef"), row.names = FALSE)
      write.csv(V, path("response-covariance"), row.names = FALSE)
      write.csv(effective, path("kernel"), row.names = FALSE)
    }
  }
}

refuses <- function(marker, source, phrase, data = NULL) {
  fit <- tryCatch(fit_one("wide", marker, source, data), error = identity)
  stopifnot(inherits(fit, "error"), grepl(phrase, conditionMessage(fit), fixed = TRUE))
}
refuses("animal_dep", "common=TRUE,A=C", "unused argument")
refuses("animal_indep", "rho=.55", "requires one of")
refuses("animal_dep", "A=C", "At least two levels", wide[wide$cluster == wide$cluster[1L], ])
cat("38 animal covariance fits and three refusals passed.\n")
