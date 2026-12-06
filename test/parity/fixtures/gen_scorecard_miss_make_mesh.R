#!/usr/bin/env Rscript
# refs #1649 — oracle for scorecard row miss_make_mesh (make_mesh / get_crs / add_utm_columns).
#
# PROVENANCE: gllvmTMB R/crs.R + R/mesh.R sourced from a pinned git checkout (not GPL code in repo).
# Run:
#   export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
#   export R_LIBS_USER=~/R/library
#   Rscript test/parity/fixtures/gen_scorecard_miss_make_mesh.R > test/parity/fixtures/scorecard_miss_make_mesh.json

suppressPackageStartupMessages({
  library(sf)
  library(fmesher)
  library(Matrix)
  library(cli)
  library(jsonlite)
})

pkg_root <- Sys.getenv("GLLVM_PARITY_GLLVMTMB_ROOT", "/agent/repos/gllvmTMB")
source(file.path(pkg_root, "R/crs.R"))
source(file.path(pkg_root, "R/mesh.R"))

set.seed(701L)
ds <- expand.grid(
  site = factor(paste0("s", 1:4)),
  trait = factor(paste0("t", 1:3))
)
ds$species <- ds$site
ds$x <- rep(c(0, 1, 0, 1), 3)
ds$y <- rep(c(0, 0, 1, 1), 3)
mesh_obj <- make_mesh(ds, c("x", "y"), cutoff = 0.25)

ll_dat <- data.frame(longitude = c(-130, -131.4), latitude = c(52.1, 53.4))
epsg <- get_crs(ll_dat, c("longitude", "latitude"))
ll_utm <- add_utm_columns(ll_dat, c("longitude", "latitude"), units = "km")

A_row_sums <- as.numeric(Matrix::rowSums(mesh_obj$A_st))

out <- list(
  provenance = list(
    generator = "test/parity/fixtures/gen_scorecard_miss_make_mesh.R",
    gllvmtmb_root = pkg_root,
    gllvmtmb_sha = substr(system(sprintf("git -C %s rev-parse HEAD", shQuote(pkg_root)), intern = TRUE), 1, 7),
    r_version = R.version.string,
    note = "mesh vertex positions may differ by algorithm; n_vertices, loc_xy, A_st row sums, CRS, and UTM km columns are pinned."
  ),
  spatial_cutoff = list(
    xy_cols = c("x", "y"),
    cutoff = 0.25,
    n_vertices = as.integer(mesh_obj$mesh$n),
    loc_xy = as.list(as.data.frame(mesh_obj$loc_xy)),
    A_row_sums = A_row_sums
  ),
  get_crs = list(
    ll_names = c("longitude", "latitude"),
    epsg = as.numeric(epsg)
  ),
  add_utm_columns = list(
    ll_names = c("longitude", "latitude"),
    units = "km",
    epsg = as.numeric(epsg),
    longitude = ll_dat$longitude,
    latitude = ll_dat$latitude,
    X = ll_utm$X,
    Y = ll_utm$Y
  )
)

cat(toJSON(out, auto_unbox = TRUE, digits = 16, pretty = TRUE))