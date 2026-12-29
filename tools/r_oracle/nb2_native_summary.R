# Run on the five-response fixture used by nb2_checkpoint.R.
library(gllvmTMB)
args <- commandArgs(TRUE)
stopifnot(length(args) == 4L, args[[3L]] %in% c("pin", "naming"),
          args[[4L]] %in% c("wide", "long"), packageVersion("gllvmTMB") == "0.9.3")
expected <- Sys.getenv("GLLVM_NB2_R_LIBRARY")
stopifnot(nzchar(expected), identical(normalizePath(find.package("gllvmTMB")),
                                   normalizePath(file.path(expected, "gllvmTMB"))))
data <- read.csv(args[[1L]])
label <- if (args[[3L]] == "naming") "response" else "trait"
names(data)[2L] <- label
wide <- args[[4L]] == "wide"
labels <- letters[1:5]
dir.create(args[[2L]], recursive = TRUE, showWarnings = FALSE)

for (scenario in c("complete", "include", "drop", "skipped", "rank-zero")) {
    counts <- data
    if (scenario %in% c("include", "drop")) {
        counts$value[c(2L, 9L)] <- NA
        counts$value[counts$unit == 23L] <- NA
    }
    rank_two <- scenario != "rank-zero"
    use_se <- scenario != "skipped"
    policy <- if (scenario == "drop") "drop" else "include"
    if (wide) {
        table <- reshape(counts, idvar = "unit", timevar = label, direction = "wide")
        names(table) <- sub("^value\\.", "", names(table))
        lhs <- if (args[[3L]] == "naming") "responses(a,b,c,d,e)" else "traits(a,b,c,d,e)"
        rhs <- if (rank_two) "1 + latent(1 | unit, d = 2, unique = FALSE)" else "1"
    } else {
        table <- counts
        lhs <- "value"
        rhs <- if (rank_two) paste0("0 + ", label, " + latent(0 + ", label, " | unit, d = 2, unique = FALSE)") else
            paste("0 +", label)
    }
    control <- gllvmTMBcontrol(se = use_se)
    fit_args <- list(formula = as.formula(paste(lhs, "~", rhs)), data = table, unit = "unit",
        family = nbinom2(), missing = miss_control(response = policy), control = control,
        engine = "tmb", REML = FALSE)
    if (!wide) fit_args[[label]] <- label
    fit <- do.call(gllvmTMB, fit_args)
    report <- suppressMessages(summary(fit))
    header <- report$header
    stopifnot(identical(fit$convergence_status, "converged"),
              header$convergence == 0L, header$engine == "Laplace", header$estimator == "ML",
              header$use$rr_B == rank_two, header$logLik == as.numeric(logLik(fit)),
              report$se_status$available == use_se,
              if (use_se) isTRUE(fit$sd_report$pdHess) else is.null(fit$sd_report),
              identical(levels(fit$data[[fit$trait_col]]), labels),
              is.null(report$Sigma_W), is.null(report$communality_W), is.null(report$ICC_site),
              all(report$fixef$status == "estimated"),
              nobs(fit) == sum(!is.na(counts$value)))
    size <- fit$report$phi_nbinom2
    stopifnot(length(size) == length(labels), all(is.finite(size)), all(size > 0))
    emit <- function(x, name) {
        full_digits <- lapply(x, function(col) if (is.double(col)) sprintf("%.17g", col) else col)
        write.table(as.data.frame(full_digits, check.names = FALSE),
            file.path(args[[2L]], paste0(scenario, "-", name, ".tsv")),
            sep = "\t", quote = FALSE, row.names = FALSE)
    }
    emit(data.frame(n_traits = header$n_traits, n_sites = header$n_sites, nobs = nobs(fit),
        logLik = header$logLik, se = report$se_status$available), "header")
    emit(report$fixef, "fixed")
    emit(data.frame(response = labels, size = unname(size)), "size")
    if (rank_two) {
        covariance <- report$Sigma_B$Sigma_B
        correlation <- report$Sigma_B$R_B
        stopifnot(identical(dimnames(covariance), list(labels, labels)),
                  identical(dimnames(correlation), list(labels, labels)),
                  isTRUE(all.equal(correlation, cov2cor(covariance))),
                  isTRUE(all.equal(unname(diag(covariance)) /
                      (unname(diag(covariance)) + trigamma(size)),
                      unname(report$communality_B), tolerance = 1e-14)))
        emit(data.frame(row = rep(labels, times = length(labels)), col = rep(labels, each = length(labels)),
            covariance = as.vector(covariance), correlation = as.vector(correlation)), "covariance")
        emit(data.frame(response = labels, share = unname(report$communality_B)), "communality")
    } else {
        stopifnot(is.null(report$Sigma_B), is.null(report$communality_B))
    }
    if (anyNA(counts$value)) {
        stopifnot(report$missing$response == policy)
        keys <- c("n_total", "n_model_rows", "n_observed", "n_missing_response", "n_dropped")
        emit(as.data.frame(report$missing$counts[keys]), "missing")
    } else {
        stopifnot(is.null(report$missing))
    }
    cat(scenario, "passed\n")
}
