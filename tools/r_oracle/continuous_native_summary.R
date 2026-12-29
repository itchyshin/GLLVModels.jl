# Use docs/src/assets/beta-proportions.csv and the exact Gamma TSV from bridge_gamma.R.
library(gllvmTMB)
args <- commandArgs(TRUE)
stopifnot(length(args) == 5L, args[[4L]] %in% c("pin", "naming"),
          args[[5L]] %in% c("wide", "long"), packageVersion("gllvmTMB") == "0.9.3")
expected <- Sys.getenv("GLLVM_CONTINUOUS_R_LIBRARY")
stopifnot(nzchar(expected), identical(normalizePath(find.package("gllvmTMB")),
                                   normalizePath(file.path(expected, "gllvmTMB"))))
selector <- if (args[[4L]] == "naming") "response" else "trait"
marker <- if (args[[4L]] == "naming") "responses" else "traits"
wide <- args[[5L]] == "wide"
dir.create(args[[3L]], recursive = TRUE, showWarnings = FALSE)
emit <- function(x, family, scenario, name) {
    full_digits <- lapply(x, function(col) if (is.double(col)) sprintf("%.17g", col) else col)
    write.table(as.data.frame(full_digits, check.names = FALSE),
        file.path(args[[3L]], paste(family, scenario, paste0(name, ".tsv"), sep = "-")),
        sep = "\t", quote = FALSE, row.names = FALSE)
}

for (kind in c("beta", "gamma")) {
    if (kind == "beta") {
        labels <- letters[1:5]
        data <- read.csv(args[[1L]])
        family <- Beta()
    } else {
        labels <- paste0("r", 1:4)
        original <- read.delim(args[[2L]], header = FALSE, col.names = c("unit", labels))
        data <- data.frame(unit = rep(original$unit, each = length(labels)),
                           response = rep(labels, nrow(original)), value = as.vector(t(original[, labels])))
        family <- Gamma(link = "log")
    }
    names(data)[2L] <- selector
    for (scenario in c("complete", "include", "drop", "skipped", "rank-zero")) {
        counts <- data
        rank_one <- scenario != "rank-zero"
        use_se <- scenario != "skipped"
        policy <- if (scenario == "drop") "drop" else "include"
        if (scenario %in% c("include", "drop")) {
            counts$value[c(2L, 9L)] <- NA
            counts$value[match(counts$unit, unique(counts$unit)) == 9L] <- NA
        }
        if (wide) {
            table <- reshape(counts, idvar = "unit", timevar = selector, direction = "wide")
            names(table) <- sub("^value\\.", "", names(table))
            lhs <- paste0(marker, "(", paste(labels, collapse = ","), ")")
            rhs <- if (rank_one) "1 + latent(1 | unit, d = 1, unique = FALSE)" else "1"
        } else {
            table <- counts
            lhs <- "value"
            rhs <- if (rank_one) paste0("0 + ", selector, " + latent(0 + ", selector, " | unit, d = 1, unique = FALSE)") else
                paste("0 +", selector)
        }
        control <- gllvmTMBcontrol(se = use_se)
        fit_args <- list(formula = as.formula(paste(lhs, "~", rhs)), data = table, unit = "unit",
            family = family, missing = miss_control(response = policy), control = control,
            engine = "tmb", REML = FALSE)
        if (!wide) fit_args[[selector]] <- selector
        fit <- do.call(gllvmTMB, fit_args)
        report <- suppressMessages(summary(fit))
        header <- report$header
        stopifnot(identical(fit$convergence_status, "converged"),
                  header$convergence == 0L, header$engine == "Laplace", header$estimator == "ML",
                  header$use$rr_B == rank_one, header$logLik == as.numeric(logLik(fit)),
                  report$se_status$available == use_se,
                  if (use_se) isTRUE(fit$sd_report$pdHess) else is.null(fit$sd_report),
                  identical(levels(fit$data[[fit$trait_col]]), labels),
                  is.null(report$Sigma_W), is.null(report$communality_W),
                  all(report$fixef$status == "estimated"), nobs(fit) == sum(!is.na(counts$value)))
        dispersion <- fit$report[[if (kind == "beta") "phi_beta" else "phi_gamma"]]
        stopifnot(length(dispersion) == length(labels), all(is.finite(dispersion)), all(dispersion > 0))
        emit(data.frame(n_traits = header$n_traits, n_sites = header$n_sites, nobs = nobs(fit),
            logLik = header$logLik, se = report$se_status$available), kind, scenario, "header")
        emit(report$fixef, kind, scenario, "fixed")
        emit(data.frame(response = labels, dispersion = unname(dispersion)), kind, scenario, "dispersion")
        if (rank_one) {
            covariance <- report$Sigma_B$Sigma_B
            correlation <- report$Sigma_B$R_B
            stopifnot(identical(dimnames(covariance), list(labels, labels)),
                      identical(dimnames(correlation), list(labels, labels)),
                      isTRUE(all.equal(correlation, cov2cor(covariance))))
            if (kind == "beta") {
                probability <- plogis(fit$report$eta)
                mu <- vapply(labels, function(label) mean(probability[fit$data[[fit$trait_col]] == label]), 0.0)
                mu <- pmin(pmax(mu, 1e-6), 1 - 1e-6)
                residual <- trigamma(mu * dispersion) + trigamma((1 - mu) * dispersion)
            } else {
                residual <- trigamma(dispersion)
            }
            stopifnot(isTRUE(all.equal(unname(diag(covariance) / (diag(covariance) + residual)),
                                       unname(report$communality_B), tolerance = 1e-14)))
            emit(data.frame(row = rep(labels, times = length(labels)), col = rep(labels, each = length(labels)),
                covariance = as.vector(covariance), correlation = as.vector(correlation)), kind, scenario, "covariance")
            emit(data.frame(response = labels, share = unname(report$communality_B)), kind, scenario, "communality")
        } else {
            stopifnot(is.null(report$Sigma_B), is.null(report$communality_B))
        }
        if (anyNA(counts$value)) {
            stopifnot(report$missing$response == policy)
            keys <- c("n_total", "n_model_rows", "n_observed", "n_missing_response", "n_dropped")
            emit(as.data.frame(report$missing$counts[keys]), kind, scenario, "missing")
        } else {
            stopifnot(is.null(report$missing))
        }
        cat(kind, scenario, "passed\n")
    }
}
