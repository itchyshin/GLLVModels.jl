"""Replay the published Poisson quadrature fitting and simulation examples."""

import argparse
import csv
from decimal import Decimal
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
R_SETUP = """
library(gllvmTMB)
wide <- read.csv("counts.csv")
labels <- c("t1", "t2", "t3")
ids <- wide$unit
wide$unit <- factor(ids, levels = ids[order(paste0("unit", ids))])
long <- data.frame(unit = rep(wide$unit, each = 3L),
                   response = rep(labels, times = nrow(wide)),
                   value = as.vector(t(as.matrix(wide[labels]))))
long$value[8] <- NA
long$value[16] <- NA
long$value[long$unit == tail(ids, 1)] <- NA
"""
JULIA_SETUP = """
using DelimitedFiles, GLLVModels
@assert Sys.which("R") === nothing && Sys.which("Rscript") === nothing
data = readdlm("counts.csv", ',', Int; skipstart = 1)
ids = data[:, 4]
wide = (; unit = ids, t1 = data[:, 1], t2 = data[:, 2], t3 = data[:, 3])
values = Vector{Union{Missing,Int}}(vec(permutedims(data[:, 1:3])))
values[8] = values[16] = missing
values[end-2:end] .= missing
long = (; unit = repeat(ids; inner = 3),
        response = repeat(["t1", "t2", "t3"]; outer = length(ids)), value = values)
"""
R_REPORT = """
stopifnot(isTRUE(fit$aghq$used), isTRUE(fit$aghq$converged),
          nobs(fit) == measured, identical(dim(marginal), c(length(long$value), 3L)),
          identical(dim(conditional), dim(marginal)),
          sum(is.na(marginal)) == 3L * (length(long$value) - measured),
          identical(is.na(marginal), is.na(conditional)))
ordination <- extract_ordination(fit)
writeLines(as.character(ordination$row_id), paste0(layout, "-levels.txt"))
writeLines(as.character(sign(ordination$loadings["t1", 1])), paste0(layout, "-sign.txt"))
for (type in c("marginal", "conditional")) {
    write.table(get(type), paste0(layout, "-", type, ".tsv"), sep = "\t",
                row.names = FALSE, col.names = FALSE, quote = FALSE)
}
"""
JULIA_REPORT = """
@assert fit.integration.actual === :aghq && fit.converged
@assert nobs(fit) == measured
@assert size(grid) == (3, length(ids), 3)
@assert size(marginal) == size(conditional) == (length(values), 3)
@assert isequal(reshape(grid, size(marginal)), marginal)
@assert count(ismissing, marginal) == 3 * (length(values) - measured)
@assert ismissing.(conditional) == ismissing.(marginal)
level_order = readlines(joinpath("..", "pin", layout * "-levels.txt"))
reference_sign = parse(Int, only(readlines(joinpath("..", "pin", layout * "-sign.txt"))))
aligned = simulate(fit; nsim = 3, seed = 384, unit_names = string.(ids),
                   level_order, loading_signs = [sign(fit.Λ[1, 1]) * reference_sign])
for (type, draws) in (("marginal", marginal), ("conditional", conditional),
                      ("aligned-marginal", aligned))
    writedlm(layout * "-" * type * ".tsv", ifelse.(ismissing.(draws), "NA", draws), '\t')
end
"""


def guide_block(page, heading, language, *, before=None):
    text = (ROOT / "docs/src" / page).read_text()
    section = text.split(heading + "\n", 1)[1].split("\n## ", 1)[0]
    if before is not None:
        section = section.split(before, 1)[0]
    blocks = re.findall(rf"^```{language}\n(.*?)^```$", section, re.M | re.S)
    if len(blocks) != 1:
        raise ValueError(f"Expected one {language} code block at {heading}, found {len(blocks)}")
    return blocks[0]


def run(out, language, command, env, *, legacy=False):
    fit = guide_block("postfit-extractors.md",
                      "## [Poisson quadrature unit scores](@id poisson-quadrature-unit-scores)",
                      language, before="Use either fitted model as")
    simulation = guide_block("postfit-tables.md", "## Poisson quadrature training simulation",
                             language)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "test/fixtures/poisson_aghq_diagnostics.csv", out / "counts.csv")
    if language == "r":
        if legacy:
            fit = fit.replace("responses(t1, t2, t3)", "traits(t1, t2, t3)")
            fit = fit.replace('response = "response"', 'trait = "response"')
        setup, report, suffix = R_SETUP, R_REPORT, "R"
        loop = ('for (layout in c("wide", "long")) {\n'
                'fit <- if (layout == "wide") wide_fit else long_fit\n'
                'measured <- if (layout == "wide") length(long$value) else sum(!is.na(long$value))\n')
        end = "\n}\n"
    else:
        setup, report, suffix = JULIA_SETUP, JULIA_REPORT, "jl"
        loop = ('for (layout, fit) in (("wide", wide_fit), ("long", long_fit))\n'
                'measured = layout == "wide" ? length(values) : count(!ismissing, values)\n')
        end = "\nend\n"
    script = out / f"guide.{suffix}"
    script.write_text(setup + fit + loop + simulation + report + end)
    with (out / "run.log").open("w") as log:
        subprocess.run([*command, script], cwd=out, env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)


def draws(path):
    with path.open() as source:
        return [[None if value == "NA" else Decimal(value) for value in row]
                for row in csv.reader(source, delimiter="\t")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--julia-project", type=Path, required=True)
    parser.add_argument("--rscript", required=True)
    parser.add_argument("--r-library", type=Path, required=True)
    parser.add_argument("--oracle-r-lib", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    rscript = [args.rscript, "--vanilla"]
    for name, lib in (("candidate", args.r_library), ("pin", args.oracle_r_lib)):
        library = str(lib.resolve())
        run(out / name, "r", rscript,
            os.environ | {"R_LIBS": library, "R_LIBS_USER": library}, legacy=name == "pin")
    julia = shutil.which("julia")
    if julia is None:
        raise RuntimeError("Julia is not on PATH.")
    with TemporaryDirectory(prefix="gllvm-poisson-guide-path-") as path:
        env = os.environ | {"PATH": path}
        env.pop("R_HOME", None)
        run(out / "julia", "julia", [julia, "--startup-file=no",
            f"--project={args.julia_project.resolve()}"], env)
    compare_outputs(out)


def compare_outputs(out):
    def missing_positions(matrix):
        return [[value is None for value in row] for row in matrix]

    for layout in ("wide", "long"):
        for name in ("levels", "sign"):
            filename = f"{layout}-{name}.txt"
            assert (out / "candidate" / filename).read_bytes() == (out / "pin" / filename).read_bytes()
        for condition in ("marginal", "conditional"):
            dataset = f"{layout}-{condition}.tsv"
            expected = draws(out / "pin" / dataset)
            assert draws(out / "candidate" / dataset) == expected, ("candidate", dataset)
            actual = draws(out / "julia" / dataset)
            assert missing_positions(actual) == missing_positions(expected), dataset
            if condition == "marginal":
                actual = draws(out / "julia" / f"{layout}-aligned-marginal.tsv")
            assert actual == expected, ("julia", dataset)
            masked = sum(value is None for row in expected for value in row)
            print(f"{layout} {condition}: {len(expected) * 3 - masked} matched counts and {masked} masks")


if __name__ == "__main__":
    main()
