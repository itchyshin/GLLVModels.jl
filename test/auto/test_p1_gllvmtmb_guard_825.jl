using Test
using TOML

@testset "P1 R fixture generator commit guard (#825)" begin
    fixtures_dir = normpath(joinpath(@__DIR__, "..", "fixtures"))
    pins_file = normpath(joinpath(@__DIR__, "..", "..", "tools", "core070_oracle_pins.toml"))
    guard_file = joinpath(fixtures_dir, "p1_gllvmtmb_guard.R")

    pins = TOML.parsefile(pins_file)
    p1 = pins["P1"]
    expected_ver = p1["version"]
    expected_sha = p1["reference_commit"]

    @test isfile(guard_file)
    guard_src = read(guard_file, String)
    @test occursin("P1_GLLVMTMB_VERSION <- \"$expected_ver\"", guard_src)
    @test occursin("P1_GLLVMTMB_COMMIT <- \"$expected_sha\"", guard_src)
    @test occursin("p1_assert_gllvmtmb <- function(", guard_src)
    @test occursin("packageVersion(\"gllvmTMB\")", guard_src)
    @test occursin("system.file(package = \"gllvmTMB\")", guard_src)
    @test occursin("\"GLLVMTMB_COMMIT\"", guard_src)
    @test occursin("\"GLLVMTMB_P1_COMMIT\"", guard_src)
    @test occursin("invisible(commit)", guard_src)

    expected_generators = [
        "gen_select_lv_p1.R",
        "gen_namespace_numeric_p1.R",
        "gen_namespace_numeric_p1_b.R",
        "gen_postfit_twins_p1.R",
        "gen_mc_simulate_p1.R",
        "gen_variance_decomp_p1.R",
        "gen_animal_scalar_p1.R",
        "gen_cross_lineage_p1.R",
        "gen_namespace_gaussian_w1_p1.R",
        "gen_confint_inspect_p1.R",
        "gen_predict_missing_p1.R",
        "gen_diagnostics_p1.R",
        "gen_data_twins_p1.R",
        "gen_predict_offset_twin_p1.R",
        "gen_off_predict_twin_p1.R",
        "gen_data_twins_2_p1.R",
        "gen_off_all_count_twin_p1.R",
        "gen_off_mixed_twin_p1.R",
        "gen_weights_twins_p1.R",
        "gen_cov_ord_latent_p1.R",
        "gen_cov_phylo_twins_p1.R",
        joinpath("aghq_p1", "gen_aghq_p1.R"),
        joinpath("temporal_p1", "generate_temporal_p1.R"),
        joinpath("temporal_p1", "generate_temporal_p1_slice2.R"),
    ]

    old_guard_line = "stopifnot(as.character(packageVersion(\"gllvmTMB\")) == \"0.7.1\")"

    for rel in expected_generators
        path = joinpath(fixtures_dir, rel)
        @test isfile(path)
        src = read(path, String)
        @test !occursin(old_guard_line, src)
        @test occursin("p1_gllvmtmb_guard.R", src)
        @test occursin("p1_commit <- p1_assert_gllvmtmb()", src)
        @test !occursin("gllvmtmb_commit = \\\"$expected_sha\\\"", src)
        @test !occursin("tstr(\"$expected_sha\")", src)
    end

    # Across test/fixtures, only gen_bridge_readback_p1.R (which checks build$reference_commit
    # and is sha256-pinned in bridge_readback.json) retains the bare packageVersion stopifnot.
    remaining_bare = String[]
    for (root, _, files) in walkdir(fixtures_dir)
        for f in files
            endswith(f, ".R") || continue
            full = joinpath(root, f)
            if occursin(old_guard_line, read(full, String))
                push!(remaining_bare, relpath(full, fixtures_dir))
            end
        end
    end
    @test remaining_bare == ["gen_bridge_readback_p1.R"]

    rscript = Sys.which("Rscript")
    if rscript !== nothing && success(`$rscript --vanilla -e "1+1"`)
        mktempdir() do tmp
            check_r = joinpath(tmp, "check_p1_guard.R")
            write(check_r, raw"""
args <- commandArgs(trailingOnly = TRUE)
fixtures_dir <- args[[1L]]
guard_file <- args[[2L]]
gen_files <- args[-c(1L, 2L)]

parse(file = guard_file)
for (gf in gen_files) {
  parse(file = file.path(fixtures_dir, gf))
}

source(guard_file)

expect_err <- function(expr, substr_pat) {
  ok <- tryCatch({
    force(expr)
    FALSE
  }, error = function(e) {
    if (!grepl(substr_pat, conditionMessage(e), fixed = TRUE)) {
      stop(sprintf("Expected '%s' in error '%s'", substr_pat, conditionMessage(e)))
    }
    TRUE
  })
  if (!ok) stop(sprintf("Expected error containing '%s', call succeeded", substr_pat))
}

td <- tempfile("p1_guard_pkg_")
dir.create(td, recursive = TRUE)
on.exit(unlink(td, recursive = TRUE), add = TRUE)
marker <- file.path(td, "GLLVMTMB_COMMIT")

Sys.unsetenv("GLLVMTMB_P1_COMMIT")
expect_err(p1_assert_gllvmtmb(pkg_dir = td, installed_version = "0.7.1"), "GLLVMTMB_COMMIT")
expect_err(p1_assert_gllvmtmb(pkg_dir = td, installed_version = "0.7.1"), "GLLVMTMB_P1_COMMIT")
expect_err(p1_assert_gllvmtmb(pkg_dir = td, installed_version = "0.7.1"), "rev-parse HEAD")

Sys.setenv(GLLVMTMB_P1_COMMIT = P1_GLLVMTMB_COMMIT)
r_env <- withVisible(p1_assert_gllvmtmb(pkg_dir = td, installed_version = "0.7.1"))
stopifnot(identical(r_env$value, P1_GLLVMTMB_COMMIT), identical(r_env$visible, FALSE))

Sys.setenv(GLLVMTMB_P1_COMMIT = "0000000000000000000000000000000000000000")
expect_err(p1_assert_gllvmtmb(pkg_dir = td, installed_version = "0.7.1"), "commit mismatch")

writeLines(paste0("  ", P1_GLLVMTMB_COMMIT, "  "), marker)
r_m <- withVisible(p1_assert_gllvmtmb(pkg_dir = td, installed_version = "0.7.1"))
stopifnot(identical(r_m$value, P1_GLLVMTMB_COMMIT), identical(r_m$visible, FALSE))

Sys.setenv(GLLVMTMB_P1_COMMIT = P1_GLLVMTMB_COMMIT)
writeLines("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", marker)
expect_err(p1_assert_gllvmtmb(pkg_dir = td, installed_version = "0.7.1"), "commit mismatch")

writeLines(c(P1_GLLVMTMB_COMMIT, P1_GLLVMTMB_COMMIT), marker)
expect_err(p1_assert_gllvmtmb(pkg_dir = td, installed_version = "0.7.1"), "non-empty lines")

writeLines(P1_GLLVMTMB_COMMIT, marker)
expect_err(p1_assert_gllvmtmb(pkg_dir = td, installed_version = "0.7.0"), "packageVersion")
expect_err(p1_assert_gllvmtmb(pkg_dir = "", installed_version = "0.7.1"), "not installed")
""")
            cmd = `$rscript --vanilla $check_r $fixtures_dir $guard_file $expected_generators`
            @test (run(cmd); true)
        end
    end
end
