library(gllvmTMB)
args <- commandArgs(TRUE)
style <- args[[1L]]
fixture <- args[[2L]]
out <- args[[3L]]
stopifnot(packageVersion("gllvmTMB") == "0.9.3",
          identical("responses" %in% getNamespaceExports("gllvmTMB"), style == "naming"))
selector <- if (style == "pin") "trait" else "response"
wide <- read.csv(file.path(fixture,"wide.csv"))
long <- read.csv(file.path(fixture,"long.csv"))
wide_formula <- if (style == "pin") {
    traits(c,b,a) ~ 1 + latent(1 | unit, d=1, unique=FALSE)
} else {
    responses(c,b,a) ~ 1 + latent(1 | unit, d=1, unique=FALSE)
}
long_formula <- count ~ 0 + response + latent(0 + response | unit, d=1, unique=FALSE)
save <- function(tab, name) {
    write.table(tab,file.path(out,paste0(name,".tsv")),sep="\t",quote=FALSE,row.names=FALSE,na="NA")
}
for (layout in c("wide", "long")) {
    data <- if (layout == "wide") wide else long
    formula <- if (layout == "wide") wide_formula else long_formula
    for (policy in c("include", "drop")) {
        key <- paste(layout,policy,sep="-")
        spec <- list(formula=formula,data=data,unit="unit",family=poisson(),
                     missing=miss_control(response=policy))
        if (layout == "long") spec[[selector]] <- "response"
        fit <- do.call(gllvmTMB,spec)
        stopifnot(nobs(fit)==355L, identical(fit$convergence_status,"converged"))
        nsim <- 13L
        seed <- 4371L
        check <- function(...) predictive_check(fit, nsim=nsim, seed=seed, ...)
        exact <- check(type="rq_qq",trait="c")
        save(diagnostic_table(exact),paste0(key,"-qq-exact"))
        points <- check(type="rq_qq",residual_type="simulation_rank",trait="c")
        save(diagnostic_table(points),paste0(key,"-qq"))
        for (stat in c("mean","median","zero_fraction")) {
            plot <- check(type="stat_grouped",stat=stat)
            rows <- diagnostic_table(plot)
            save(rows,paste0(key,"-",stat))
        }
        root <- check(type="rootogram",max_count=6L,trait=c("a","c"))
        root_rows <- diagnostic_table(root)
        save(root_rows,paste0(key,"-root"))
        stopifnot(sum(root_rows$observed) == sum(fit$tmb_data$is_y_observed == 1L &
                                                   fit$data[[fit$trait_col]] %in% c("a","c")))
        density <- check(type="dens_overlay",trait="b")
        density_rows <- diagnostic_table(density)
        save(density_rows,paste0(key,"-density"))
        if (layout == "wide" && policy == "include") {
            for (i in seq_along(density$layers)) {
                layer <- ggplot2::layer_data(density,i)
                save(layer[c("x","y")],paste0("density-layer-",i))
            }
            ggplot2::ggsave(file.path(out,"poisson-density.png"),density,width=6.2,height=3.7,dpi=96)
            save(data.frame(unit=levels(fit$data[[fit$unit_col]])), "marginal-unit-levels")
            save(data.frame(loading=as.numeric(fit$report$Lambda_B)), "marginal-loadings")
            marginal <- check(type="stat_grouped",group="family",stat="mean",condition_on_RE=FALSE)
            save(diagnostic_table(marginal),paste0(key,"-marginal-family"))
        }
    }
}
weighted <- gllvmTMB(wide_formula,wide,unit="unit",family=poisson(),
                     weights=ifelse(wide$unit %% 5L == 0L,0,0.5+wide$unit %% 4L / 4),
                     missing=miss_control(response="include"))
stopifnot(nobs(weighted)==355L,isTRUE(weighted$likelihood_weights$active))
for (kind in c("rq_qq","rootogram","stat_grouped","dens_overlay")) {
    result <- predictive_check(weighted,type=kind,nsim=5L,seed=4371L,max_count=6L)
    save(diagnostic_table(result),paste0("weighted-",kind))
}
cat(style,"four masked Poisson fits paired across plain and zero-weight diagnostics\n")
