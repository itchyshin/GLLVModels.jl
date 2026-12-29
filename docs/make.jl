using Documenter
using DocumenterVitepress
using GLLVModels

# Documenter validates local image links before DocumenterVitepress moves the
# generated source tree into `build/.documenter`. Seed its normal build asset
# path so that validation sees the same static images VitePress later serves.
let source_assets = joinpath(@__DIR__, "src", "assets"),
    build_assets = joinpath(@__DIR__, "build", "assets")
    mkpath(build_assets)
    for asset in readdir(source_assets; join = true)
        cp(asset, joinpath(build_assets, basename(asset)); force = true)
    end
end

makedocs(;
    root = @__DIR__,
    remotes = "--local" in ARGS ? nothing : Dict(),
    sitename = "GLLVModels.jl",
    authors  = "Shinichi Nakagawa",
    modules  = [GLLVModels],
    format   = MarkdownVitepress(
        repo      = "github.com/itchyshin/GLLVModels.jl",
        devbranch = "main",
        devurl    = "dev",
    ),
    pages    = [
        "Start here" => [
            "What is a GLLVM?" => "index.md",
            "Fit your first model" => "quickstart.md",
            "Coming from R?" => "choose-r-julia-bridge.md",
            "Compare the R and Julia workflows" => "gllvmtmb-parity.md",
            "Common pitfalls" => "pitfalls.md",
        ],
        "Choose a scientific question" => [
            "First phylogenetic Gaussian model" => "vignettes/phylogenetic-gllvm.md",
            "First community abundance model" => "vignettes/community-abundance.md",
            "Morphometrics" => "morphometrics.md",
            "Unit and cluster effects" => "grouped-models.md",
        ],
        "Understand your results" => [
            "Working with a fit" => "working-with-a-fit.md",
            "Priors and penalties" => "priors.md",
            "Covariance & Correlation" => "covariance-correlation.md",
            "Confidence intervals" => "confidence-intervals.md",
            "Worked example: bootstrap_Sigma_r" => "bootstrap-sigma-r-example.md",
            "Worked example: bootstrap_Sigma_r, phylogenetic tier" => "bootstrap-sigma-r-phy-example.md",
            "Diagnostics and model comparison" => "diagnostics.md",
            "Choose latent ranks" => "rank-selection.md",
            "Formula keyword grid" => "api-keyword-grid.md",
        ],
        "Tested models and limits" => [
            "What can I fit today?" => "what-can-i-fit-today.md",
            "Response families" => "response-families.md",
        ],
        "Function reference" => [
            "General-model interface tour" => "tutorial.md",
            "API reference" => "api.md",
            "Post-fit extractors" => "postfit-extractors.md",
            "Post-fit tables and prediction" => "postfit-tables.md",
            "Temporal covariance source" => "temporal.md",
            "SE and profile machinery" => "se-profile-machinery.md",
        ],
    ],
    warnonly = false,
)

# VitePress keeps the tutorial's fixture links as written. Copy the fixtures
# to those paths in each rendered site before a local preview or deployment.
let build = joinpath(@__DIR__, "build"), source_assets = joinpath(@__DIR__, "src", "assets"),
    local_build = "--local" in ARGS
    sites = filter(path -> isdir(path) && isfile(joinpath(path, "index.html")),
                   readdir(build; join=true))
    local_build && isempty(sites) && error("No rendered local documentation site found")
    tutorial_fixtures = filter(readdir(source_assets)) do name
        name in ("gaussian-unit-effect-sd.csv", "exact-kernel-pair.csv", "replicated-gaussian.csv",
                 "gaussian-model-comparison.csv", "ordinal-latent-measurements.csv",
                 "gaussian-latent-predictor.csv", "poisson-latent-predictor.csv", "nb2-latent-predictor.csv",
                 "va-summary-gaussian.csv", "beta-proportions.csv", "grouped-gaussian.csv",
                 "phylo-indep-responses.csv", "phylo-indep-covariance.csv", "phylo-intercept-tree.newick",
                 "phylo-random-slope.csv", "phylo-random-slope.newick") ||
            name in ("temporal-ar1-latent.tsv", "temporal-ou-dependent.tsv", "tab-cover.tsv", "zitab-cover.tsv", "phylo-signal-profile.csv",
                     "ridge-path-gaussian.csv", "two-psi-gaussian.csv") ||
            name in ("spatial-panel.csv", "spatial-nodes.csv", "spatial-triangles.csv") ||
            occursin(r"^(structured-rank|rank-crossed|animal-fixed-a|animal-replicated)-.*\.(csv|txt)$", name)
    end
    for site in sites
        assets = mkpath(joinpath(site, "assets"))
        for fixture in tutorial_fixtures
            cp(joinpath(source_assets, fixture), joinpath(assets, fixture); force=true)
        end
        # A standalone preview also needs the version picker index.
        if local_build
            write(joinpath(site, "versions.js"), "var DOC_VERSIONS = [\"dev\"];\n")
        end
    end
end

# CI builds with GLLVM_DOCS_DEPLOY=false, audits the generated reader surface,
# then runs docs/deploy.jl. Keeping deployment separate prevents an unchecked
# rendered page (including expanded public docstrings) from reaching gh-pages.
if !("--local" in ARGS) && get(ENV, "GLLVM_DOCS_DEPLOY", "true") == "true"
    include("deploy.jl")
end # --local builds never call deploydocs
