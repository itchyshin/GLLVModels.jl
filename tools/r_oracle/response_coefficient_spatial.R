library(gllvmTMB)
stopifnot(as.character(packageVersion("gllvmTMB")) == "0.9.3")
args <- commandArgs(TRUE)
out <- args[[1L]]
source(file.path(args[[2L]], "tests/testthat/helper-column-coef-spatial.R"))
fx <- .make_spatial_coef_fixture(seed = 13320L, n_unit = 18L)
column_mesh <- fx$mesh
write <- function(x, name) {
  write.csv(x, file.path(out, paste0("spatial-coef-", name, ".csv")), row.names = FALSE)
}
save_mesh <- function(mesh, locations, name) {
  write(locations, paste0(name, "-locations"))
  write(mesh$mesh$loc[, 1:2, drop = FALSE], paste0(name, "-nodes"))
  write(mesh$mesh$graph$tv, paste0(name, "-triangles"))
  write(as.matrix(mesh$A_st), paste0(name, "-projector"))
}
save_fit <- function(fit, mesh, name) {
  stopifnot(fit$opt$convergence == 0L)
  sigma <- extract_Sigma(fit, level = "column_coef")
  source <- sigma$source
  target <- .spatial_coef_projected_correlation(mesh, source$kappa, source$labels)
  stopifnot(max(abs(target - sigma$K_rho)) < 1e-8)
  write(sigma$K_rho, paste0(name, "-source"))
  write(sigma$Sigma, paste0(name, "-coefficient"))
  write(source$coordinates, paste0(name, "-coordinates"))
  write(data.frame(loglik = as.numeric(logLik(fit)), sigma = fit$report$sigma_eps[[1L]],
                   kappa = source$kappa, range = source$practical_range,
                   rho = sigma$rho, status = sigma$rho_status, part = sigma$part,
                   nobs = nobs(fit), dof = attr(logLik(fit), "df")), paste0(name, "-summary"))
  write(predict(fit), paste0(name, "-predictions"))
}
save_mesh(column_mesh, fx$locations, "long")
write(fx$data, "long-rows")
form <- value ~ 1 + spatial_coef(1 + moisture | trait, mesh = column_mesh)
forms <- list(
  full = form,
  diagonal = value ~ 1 + spatial_coef(1 + moisture || trait, mesh = column_mesh),
  slope = value ~ 0 + trait + spatial_coef(0 + moisture + z | trait, mesh = column_mesh)
)
for (key in names(forms)) {
  fit <- .fit_spatial_coef(fx, forms[[key]])
  save_fit(fit, column_mesh, key)
}
incomplete <- fx$data
incomplete$value[c(9L, 54L)] <- NA_real_
fit <- gllvmTMB(form, incomplete, unit = "unit", trait = "trait",
                control = gllvmTMBcontrol(se = FALSE), silent = TRUE,
                missing = miss_control(response = "include"))
write(incomplete, "missing-rows")
save_fit(fit, column_mesh, "missing")

wide <- .make_spatial_coef_wide_fixture()
# Both pathway groups contain distinct response slopes after fitting a pathway mean.
slope_deviation <- c(-0.42, 0.00, 0.42, -0.22, 0.42, -0.20)
for (j in seq_along(slope_deviation)) {
  label <- wide$locations$trait[[j]]
  wide$wide[[label]] <- wide$wide[[label]] + slope_deviation[[j]] * wide$wide$moisture
}
column_mesh <- wide$mesh
wide_form <- as.formula(paste0("traits(", paste(wide$locations$trait, collapse = ", "),
    ") ~ 0 + pathway + moisture:pathway + spatial_coef(1 + moisture || trait, mesh = column_mesh)"))
fit <- gllvmTMB(wide_form, wide$wide, unit = "unit", column_data = wide$column_data,
                control = gllvmTMBcontrol(se = FALSE), silent = TRUE)
save_mesh(column_mesh, wide$locations, "wide")
write(wide$wide, "wide-rows")
save_fit(fit, column_mesh, "wide")

bad <- tryCatch(
  .fit_spatial_coef(fx, value ~ 1 + spatial_coef(1 + moisture | trait, mesh = column_mesh, rho = 0.5)),
  error = identity
)
stopifnot(inherits(bad, "error"), grepl("currently accepts only", conditionMessage(bad), fixed = TRUE))
