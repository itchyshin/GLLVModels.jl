"""Execute the paired Gaussian tutorial code blocks and render HTML copies."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
TUTORIALS = ROOT / "docs/design/r-julia-api"


def write_fixtures(output_dir):
    for name in ("matched_gaussian", "matched_vp"):
        destination = output_dir / f"{name.replace('_', '-')}.csv"
        with destination.open("w") as csv:
            subprocess.run(
                [sys.executable, str(ROOT / f"tools/r_oracle/{name}.py")],
                cwd=ROOT, stdout=csv, check=True,
            )


def run_tutorial(language, suffix, command, output_dir):
    markdown = (TUTORIALS / f"gaussian-{language}.md").read_text()
    blocks = re.findall(rf"^```{language}\n(.*?)^```$", markdown, re.M | re.S)
    if not blocks:
        raise ValueError(f"No {language} blocks found")
    source = "\n\n".join(blocks)
    for fixture in ("matched-gaussian.csv", "matched-vp.csv"):
        literal = json.dumps(str(output_dir / fixture), ensure_ascii=False)
        if language == "julia":
            literal = literal.replace("$", r"\$")
        source = source.replace(f'"{fixture}"', literal)
    script = output_dir / f"gaussian-{language}.{suffix}"
    script.write_text(source)
    result = subprocess.run([*command, str(script)], cwd=ROOT, text=True, capture_output=True)
    (output_dir / f"gaussian-{language}.log").write_text(result.stdout + result.stderr)
    result.check_returncode()
    rendered = output_dir / f"gaussian-{language}.md"
    rendered.write_text(f"{markdown}\n## Output\n\n```text\n{result.stdout.strip()}\n```\n")
    html = output_dir / f"gaussian-{language}.html"
    subprocess.run(
        ["quarto", "pandoc", "--standalone", "--from", "markdown", "--to", "html",
         "--metadata", f"pagetitle=Gaussian intervals and variance shares in {language.title()}",
         str(rendered), "--output", str(html)],
        cwd=ROOT, check=True,
    )
    return html


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--julia-project", type=Path, required=True)
    parser.add_argument("--rscript", default="Rscript")
    args = parser.parse_args()
    output_dir = args.out.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_fixtures(output_dir)
    print(run_tutorial("r", "R", [args.rscript, "--vanilla"], output_dir))
    print(run_tutorial(
        "julia", "jl", ["julia", "--startup-file=no", f"--project={args.julia_project.resolve()}"],
        output_dir,
    ))


if __name__ == "__main__":
    main()
