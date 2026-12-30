"""Execute and compare the shared-slope guide from both table layouts."""

import argparse
import csv
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
TITLE = "Fit a Gaussian model with no latent term"
R_SETUP = """data <- read.csv("matched-gaussian.csv")
"""
R_REPORT = """
models <- list(long = fit, wide = fit_wide)
results <- do.call(rbind, lapply(names(models), function(layout) {
  f <- models[[layout]]
  estimates <- as.numeric(coef(f))
  stopifnot(length(estimates) == 4L, nobs(f) == sum(!is.na(long$value)))
  data.frame(layout = layout, loglik = as.numeric(logLik(f)),
             measured = nobs(f), df = df.residual(f),
             a = estimates[1], b = estimates[2], c = estimates[3], slope = estimates[4])
}))
write.csv(results, "r-results.csv", row.names = FALSE)
"""
JULIA_SETUP = """using DelimitedFiles
@assert Sys.which("R") === nothing && Sys.which("Rscript") === nothing
rows = readdlm("matched-gaussian.csv", ',', Float64; skipstart = 1)
data = (id = Int.(rows[:, 1]), a = rows[:, 2], b = rows[:, 3], c = rows[:, 4])
"""
JULIA_REPORT = """
@assert count(!ismissing, Y_wide) == count(!ismissing, long.value)
@assert isequal(vec(permutedims(Y_wide)), long.value)
@assert fit.model.K == fit_wide.model.K == 0
@assert abs(fit.pars.σ_eps - fit_wide.pars.σ_eps) < 1e-10
@assert maximum(abs, coef(fit) - fixed_wide) < 1e-10
for f in (fit, fit_wide)
    @assert nobs(f, Y_wide) == count(!ismissing, Y_wide)
end
@assert maximum(abs, predict(fit, Y_wide) -
    (fixed_wide[1:3] .+ fixed_wide[4] .* wide.x')) < 1e-10
open("julia-results.csv", "w") do io
    println(io, "layout,loglik,measured,df,a,b,c,slope")
    for (layout, f) in (("long", fit), ("wide", fit_wide))
        println(io, join((layout, loglikelihood(f), nobs(f, Y_wide),
                          dof_residual(f, Y_wide), coef(f)...), ","))
    end
end
"""


def run(language, section, setup, report, command, out, env, *, legacy_r=False):
    blocks = re.findall(rf"^\`\`\`{language}\n(.*?)^\`\`\`$", section, re.M | re.S)
    if len(blocks) != 2:
        raise ValueError(f"Expected a long and a wide {language} block, found {len(blocks)}")
    suffix = "R" if language == "r" else "jl"
    script = out / f"guide.{suffix}"
    code = "\n".join(blocks)
    if legacy_r:
        code = code.replace("responses(a, b, c)", "traits(a, b, c)")
        code = code.replace('response = "response",', 'trait = "response",')
    script.write_text(setup + code + report)
    result = subprocess.run([*command, script], cwd=out, env=env, text=True, capture_output=True)
    (out / f"{language}.log").write_text(result.stdout + result.stderr)
    result.check_returncode()
    with (out / f"{language}-results.csv").open() as rows:
        return {row["layout"]: row for row in csv.DictReader(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--julia-project", type=Path, required=True)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--oracle-r-lib", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    guide = (ROOT / "docs/src/gllvmtmb-parity.md").read_text()
    section = guide.split(f"### {TITLE}\n", 1)[1].split("\n### ", 1)[0]
    with (out / "matched-gaussian.csv").open("w") as fixture:
        subprocess.run([sys.executable, ROOT / "tools/r_oracle/matched_gaussian.py"],
                       stdout=fixture, check=True)
    julia = shutil.which("julia")
    if julia is None:
        raise RuntimeError("Julia is not on PATH.")
    r = run("r", section, R_SETUP, R_REPORT, [args.rscript, "--vanilla"], out, os.environ)
    if args.oracle_r_lib:
        pin = out / "pin"
        pin.mkdir(exist_ok=True)
        shutil.copyfile(out / "matched-gaussian.csv", pin / "matched-gaussian.csv")
        library = str(args.oracle_r_lib.resolve())
        pinned = run("r", section, R_SETUP, R_REPORT, [args.rscript, "--vanilla"], pin,
                     os.environ | {"R_LIBS": library, "R_LIBS_USER": library}, legacy_r=True)
        assert pinned == r
    with TemporaryDirectory(prefix="gllvm-shared-slope-path-") as path:
        env = os.environ | {"PATH": path}
        env.pop("R_HOME", None)
        j = run("julia", section, JULIA_SETUP, JULIA_REPORT,
                [julia, "--startup-file=no", f"--project={args.julia_project.resolve()}"], out, env)
    assert r.keys() == j.keys() == {"wide", "long"}
    for field in ("df", "measured"):
        assert len({int(results[layout][field]) for results in (r, j) for layout in results}) == 1
    for field in ("loglik", "a", "b", "c", "slope"):
        values = [float(results[layout][field]) for results in (r, j) for layout in results]
        gap = max(values) - min(values)
        assert gap < (1e-6 if field == "loglik" else 1e-4), (field, values)
        print(f"{field}: largest difference {gap:.7g}")
    source = out / "shared-slope-guide.md"
    source.write_text(f"# {TITLE}\n{section}")
    subprocess.run(["quarto", "pandoc", "-s", "--metadata", f"title={TITLE}",
                    source, "-o", out / "shared-slope-guide.html"], check=True)


if __name__ == "__main__":
    main()
