"""Replay the paired zero-inflated count guide against the pinned training reports."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "docs/src/gllvmtmb-parity.md"
RECEIPT_FILES = {
    "counts.tsv",
    *(f"{prefix}-{index}.{suffix}" for index in range(1, 7)
      for prefix, suffix in (("frame", "tsv"), ("design", "tsv"), ("columns", "txt"))),
}

R_SETUP = r'''
args <- commandArgs(TRUE)
suppressPackageStartupMessages(library(gllvmTMB, lib.loc = args[[3L]]))
cat("Loaded candidate from ", find.package("gllvmTMB"), "\n", sep = "")
read_wide <- function(name) {
  d <- read.csv(file.path(args[[1L]],paste0(name,"_p1_data.csv")))
  n <- max(d$site)
  wide <- data.frame(unit=seq_len(n),setNames(as.data.frame(matrix(d$y,nrow=n)),letters[1:3]))
  if ("trials" %in% names(d)) wide[c("af","bf","cf")] <- as.data.frame(matrix(d$trials-d$y,nrow=n))
  wide
}
poisson_data <- read_wide("zi_poisson")
nb_data <- read_wide("zi_nbinom2")
binomial_data <- read_wide("zi_binomial")
'''

R_CHECKS = r'''
for (i in seq_along(fits)) {
    fit <- fits[[i]]
    for (quiet in c(FALSE, TRUE)) {
        empty <- extract_cutpoints(fit, quiet = quiet)
        stopifnot(nrow(empty) == 0L,
                  identical(names(empty), c("trait", "cutpoint_index", "cutpoint_label",
                                            "tau_estimate", "tau_se")),
                  identical(unname(vapply(empty, typeof, "")),
                            c("character", "integer", "character", "double", "double")))
    }
    D <- model.matrix(fit)
    response <- as.character(fit$data[[fit$trait_col]])
    unit <- as.character(fit$data[[fit$unit_col]])
    keys <- data.frame(unit, response)
    stopifnot(!anyDuplicated(keys), nrow(D)==nobs(fit),
              all(D==outer(match(response,c("a","b","c")),1:3,"==")),
              df.residual(fit)==nobs(fit)-attr(logLik(fit),"df"))
    M <- model.frame(fit)
    counts_frame <- model.response(M)
    stopifnot(nrow(M)==length(unit), all(M[[2]]==response))
    if (i %in% c(3, 6)) {
        stopifnot(is.matrix(counts_frame), ncol(counts_frame)==2L)
        frame <- data.frame(keys, value=counts_frame[,1], failures=counts_frame[,2])
    } else {
        frame <- data.frame(keys, value=counts_frame)
    }
    stopifnot(identical(attr(terms(fit),"term.labels"), names(M)[2]))
    write.table(frame,file.path(args[2],paste0("frame-",i,".tsv")),sep="\t",
                row.names=FALSE,quote=FALSE)
    writeLines(names(M), file.path(args[2],paste0("columns-",i,".txt")))
    write.table(cbind(keys,D),file.path(args[2],paste0("design-",i,".tsv")),sep="\t",
                row.names=FALSE,quote=FALSE)
}
write.table(counts,file.path(args[2],"counts.tsv"),sep="\t",row.names=FALSE,quote=FALSE)
binomial_long$value[2] <- binomial_long$failures[2] <- 0
zero <- tryCatch(gllvmTMB(
  cbind(value, failures) ~ 0 + response + latent(0 + response | unit,d=1,unique=FALSE),
  binomial_long,response="response",unit="unit",family=zi_binomial(link="logit"),
  control=gllvmTMBcontrol(se=FALSE)
),error=conditionMessage)
stopifnot(is.character(zero),grepl("zero trials are not allowed",zero,fixed=TRUE))
cat("Six designs and residual counts checked. Zero-trial refusal checked.\n")
'''

JULIA_SETUP = r'''
@assert Sys.which("R") === nothing && Sys.which("Rscript") === nothing
using DelimitedFiles, Test
function read_wide(name)
    d=readdlm(joinpath(ARGS[1],name*"_p1_data.csv"),',',Int;skipstart=1)
    n=maximum(d[:,1])
    Y=zeros(Int,3,n)
    for row in eachrow(d)
        id,response,value=row[1:3]
        Y[response,id]=value
    end
    a,b,c=eachrow(Y)
    if size(d,2)==4
        F=zeros(Int,3,n)
        for row in eachrow(d)
            id,response,value,total=row
            F[response,id]=total-value
        end
        af,bf,cf=eachrow(F)
        return (;unit=collect(1:n),a,b,c,af,bf,cf)
    end
    return (;unit=collect(1:n),a,b,c)
end
poisson_data=read_wide("zi_poisson")
nb_data=read_wide("zi_nbinom2")
binomial_data=read_wide("zi_binomial")
using LinearAlgebra
'''

JULIA_CHECKS = """
include(joinpath(pwd(), "tools/r_oracle/zi_training_frame.jl"))
include(joinpath(pwd(), "tools/r_oracle/zi_training_design.jl"))
"""


def sections():
    source = GUIDE.read_text()
    result = []
    for anchor in ("fit-wide-zero-inflated", "zi-training-design"):
        section = re.search(
            rf"^### \[[^\n]+\]\(@id {anchor}\)\n.*?(?=^### |\Z)",
            source, re.M | re.S,
        )
        if section is None:
            raise ValueError(f"Missing tutorial section {anchor}")
        result.append(section[0])
    return result


def guide_blocks(language, source_sections):
    blocks = []
    for section in source_sections:
        matches = re.findall(rf"^```{language}\n(.*?)^```$", section, re.M | re.S)
        if len(matches) != (2 if section is source_sections[0] else 1):
            raise ValueError(f"Unexpected set of {language} blocks in {section.splitlines()[0]}")
        blocks.extend(matches)
    return "\n".join(blocks)


def run_logged(command, log, env=None):
    with log.open("w") as stream:
        subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                       env=env, check=True)


def verify_reference(reference, actual):
    if {file.name for file in actual.iterdir()} != RECEIPT_FILES:
        raise ValueError(f"Unexpected outputs in {actual}")
    for filename in sorted(RECEIPT_FILES):
        if (actual / filename).read_bytes() != (reference / filename).read_bytes():
            raise ValueError(f"R candidate report differs from pinned reference: {filename}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rscript", type=Path, required=True)
    parser.add_argument("--r-library", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--julia-project", type=Path, required=True)
    args = parser.parse_args()
    julia = shutil.which("julia")
    if julia is None:
        parser.error("Julia is not on PATH.")

    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    actual = output / "candidate"
    actual.mkdir()
    source_sections = sections()
    r_script = output / "guide.R"
    jl_script = output / "guide.jl"
    r_script.write_text(R_SETUP + guide_blocks("r", source_sections) + R_CHECKS)
    jl_script.write_text(JULIA_SETUP + guide_blocks("julia", source_sections) + JULIA_CHECKS)

    fixtures = ROOT / "test/fixtures"
    candidate_library = args.r_library.resolve()
    run_logged([args.rscript.resolve(), "--vanilla", r_script, fixtures, actual, candidate_library],
               output / "r.log")
    verify_reference(args.reference.resolve(), actual)
    with TemporaryDirectory(prefix="gllvm-zi-julia-path-") as empty_path:
        env = os.environ | {"PATH": empty_path}
        env.pop("R_HOME", None)
        run_logged([julia, "--startup-file=no", f"--project={args.julia_project.resolve()}",
                    jl_script, fixtures, actual], output / "julia.log", env)

    markdown = output / "guide.md"
    markdown.write_text(re.sub(r"^### \[([^\]]+)\]\(@id ([^)]+)\)$",
                               r"### \1 {#\2}", "\n".join(source_sections), flags=re.M))
    run_logged(["quarto", "pandoc", "--standalone", "--from", "markdown", "--to", "html",
                "--metadata", "pagetitle=Zero-inflated training reports",
                markdown, "--output", output / "guide.html"], output / "render.log")
    print(f"Matched {len(RECEIPT_FILES)} pinned reports and verified both Julia training checks.")
    print(output / "guide.html")


if __name__ == "__main__":
    main()
