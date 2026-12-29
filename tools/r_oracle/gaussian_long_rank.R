library(gllvmTMB)

args <- commandArgs(TRUE)
style <- args[[1L]]
output <- args[[2L]]
stopifnot(packageVersion("gllvmTMB") == "0.9.3", style %in% c("pin","naming"))
for (input in args[-c(1L, 2L)]) {
    wide <- read.csv(input)
    long <- data.frame(unit = rep(wide$id, 4), response = rep(letters[1:4], each = nrow(wide)),
                       value = unlist(wide[letters[1:4]], use.names = FALSE))
    # Reverse physical rows but retain the original keys and response levels.
    long <- long[rev(seq_len(nrow(long))), ]
    formula <- value ~ 0 + response + latent(0 + response | unit, d = 1, unique = FALSE)
    records <- lapply(c("bic_sites", "bic", "aicc"), function(criterion) {
        opts <- list(formula = formula, data = long, unit = "unit",
                     d_max = 2L, criterion = criterion)
        opts[[if (style == "pin") "trait" else "response"]] <- "response"
        selection <- do.call(select_lv, opts)
        d <- selection$table
        stopifnot(all(d$converged), length(selection$selected_d) == 1L)
        site_bic <- -2 * d$logLik + d$npar * log(nrow(wide))
        if (criterion == "bic_sites") stopifnot(identical(site_bic, d$bic_sites))
        data.frame(criterion, rank=d$d, nparams=d$npar, loglik=d$logLik,
                   aic=d$aic, bic=d$bic, bic_sites=site_bic, aicc=d$aicc,
                   selected=d$d == selection$selected_d)
    })
    write.csv(do.call(rbind, records), file.path(output, basename(input)), row.names=FALSE)
}
