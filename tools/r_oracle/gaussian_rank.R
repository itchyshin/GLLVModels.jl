# Check each candidate rank and the selected fit on complete wide data.
library(gllvmTMB)
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
args <- commandArgs(TRUE)
data <- read.csv(args[[1L]])
traits <- names(data)[-1L]
long <- data.frame(id = rep(data$id, times = length(traits)), stack(data[traits]))
names(long)[2:3] <- c("value", "trait")
formula <- value ~ 0 + trait + latent(0 + trait | id, d = 1, unique = FALSE)
default <- select_lv(formula, long, d_max = 2, trait = "trait", unit = "id")
by_unit <- select_lv(formula, long, d_max = 2, trait = "trait", unit = "id", criterion = "bic_sites")
by_aicc <- select_lv(formula, long, d_max = 2, trait = "trait", unit = "id", criterion = "aicc")
stopifnot(identical(default$criterion, "bic"), identical(by_unit$criterion, "bic_sites"),
          identical(default$table$d, 1:2), identical(by_unit$table$d, 1:2),
          all(default$table$converged), all(by_unit$table$converged),
          isTRUE(all.equal(default$table$logLik, by_unit$table$logLik, tolerance = 1e-7)),
          inherits(tryCatch(select_lv(formula, long, d_max = 5, trait = "trait", unit = "id"),
                            error = identity), "gllvmTMB_select_lv_dmax_too_large"))
write.csv(data.frame(rank = default$table$d, npar = default$table$npar,
                     loglik = default$table$logLik, aic = default$table$aic, bic = default$table$bic,
                     bic_sites = by_unit$table$bic_sites, aicc = default$table$aicc,
                     selected_cells = default$table$d == default$selected_d,
                     selected_units = by_unit$table$d == by_unit$selected_d,
                     selected_aicc = by_aicc$table$d == by_aicc$selected_d),
          args[[2L]], row.names = FALSE)
