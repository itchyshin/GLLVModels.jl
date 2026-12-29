library(gllvmTMB)
args <- commandArgs(TRUE)
wide <- read.csv(args[1L])
out <- args[2L]
stopifnot(packageVersion("gllvmTMB") == "0.9.3")
wide <- wide[rev(seq_len(nrow(wide))), ]
wide[wide$id == 4L, c("a", "b", "c")] <- NA_real_
wide[wide$id == 7L, "b"] <- NA_real_
wide$id <- factor(wide$id, levels = c(seq(2L, nrow(wide), by = 2L), seq(1L, nrow(wide), by = 2L)))
long <- data.frame(id=rep(wide$id, each=3L),
                   response=rep(c("a", "b", "c"), nrow(wide)),
                   y=as.vector(t(as.matrix(wide[c("a", "b", "c")]))))
long <- long[rev(seq_len(nrow(long))), ]
new <- "responses" %in% getNamespaceExports("gllvmTMB")
helper <- if (new) "responses" else "traits"
selector <- if (new) "response" else "trait"
seed <- 173L
nsim <- 5L
for (layout in c("wide", "long")) for (policy in c("include", "drop")) for (rank in 0:1) {
    rhs <- if (layout == "long") "0 + response" else "1"
    if (rank == 1L) {
        latent <- if (layout == "long") "0 + response" else "1"
        rhs <- paste0(rhs, " + latent(", latent, " | id, d = 1, unique = FALSE)")
    }
    lhs <- if (layout == "long") "y" else paste0(helper, "(a,b,c)")
    settings <- list(formula=as.formula(paste(lhs,"~",rhs)), unit="id",
                     missing=miss_control(response=policy))
    settings$data <- if (layout == "long") long else wide
    if (layout == "long") settings[[selector]] <- "response"
    fit <- do.call(gllvmTMB, settings)
    stopifnot(nobs(fit) == 176L, fit$convergence_status == "converged")
    conditional <- predict(fit)$est
    fixed <- predict(fit, re_form=~0)$est
    measured <- fit$tmb_data$is_y_observed == 1L
    sigma <- fit$report$sigma_eps[1L]
    sites <- fit$tmb_data$site_id + 1L
    ids <- fit$tmb_data$trait_id + 1L
    loading <- if (rank) as.numeric(fit$report$Lambda_B) else rep(0, 3)
    nsites <- fit$tmb_data$n_sites
    prefix <- paste(layout, policy, rank, sep="-")
    set.seed(31L)
    before <- .Random.seed
    for (condition in c(TRUE, FALSE)) {
        simulated <- simulate(fit, nsim=nsim, seed=seed, condition_on_RE=condition)
        stopifnot(identical(before,.Random.seed))
        set.seed(seed)
        expected <- replicate(nsim, {
            eta <- if (condition) conditional else fixed
            if (!condition && rank) eta <- eta + loading[ids] * rnorm(nsites)[sites]
            result <- eta + sigma * rnorm(length(eta))
            result[!measured] <- NA_real_
            result
        })
        stopifnot(identical(is.na(expected), is.na(simulated)),
                  max(abs(expected-simulated), na.rm=TRUE) < 1e-12)
        .Random.seed <- before
        key <- if (condition) "conditional" else "marginal"
        file <- function(ext) file.path(out,paste(prefix,key,ext,sep="."))
        write.table(simulated, file("tsv"),sep="\t",quote=FALSE,col.names=FALSE,row.names=FALSE)
        r <- diagnostic_table(residuals(fit,type="simulation_rank", nsim=nsim,
                      condition_on_RE=condition, seed=seed, trait=c("a","c")))
        stopifnot(identical(before,.Random.seed))
        write.table(r,file("rank"),sep="\t",quote=FALSE,row.names=FALSE)
    }
    grid <- data.frame(id=c(7L, 999L, 7L, NA_integer_), response=c("b", "a", "b", "c"))
    names(grid)[2L] <- fit$trait_col
    m <- suppressMessages(predict(fit, newdata=grid))$est
    fresh <- suppressMessages(simulate(fit, newdata=grid, nsim=nsim, seed=seed))
    fresh_conditional <- suppressMessages(simulate(fit, newdata=grid, nsim=nsim, seed=seed,
                                                  condition_on_RE=TRUE))
    set.seed(seed)
    stopifnot(identical(fresh, fresh_conditional),
              max(abs(fresh - (m + sigma * matrix(rnorm(4L * nsim), 4L)))) < 1e-12)
    write.table(fresh, file.path(out,paste0(prefix,".fresh")),sep="\t",quote=FALSE,
                col.names=FALSE,row.names=FALSE)
    write.table(data.frame(unit=fit$data$id,response=fit$data[[fit$trait_col]],
                           measured,conditional,fixed, sigma, site=sites,
                           loading=loading[ids]),
        file.path(out,paste0(prefix,".rows")),sep="\t",quote=FALSE,row.names=FALSE)
    cat(prefix, "nobs", nobs(fit), "rows", length(measured), "sites", nsites, "\n")
}
