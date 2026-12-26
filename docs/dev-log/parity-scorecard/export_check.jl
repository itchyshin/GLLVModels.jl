# export_check.jl <rows.tsv> <outdir> -- Julia export check for rows of kind export_check_jl.
# For each such row, julia_call lists the Julia names the row covers (separated by " / ").
# Writes <outdir>/<row_id>.J.tsv with, per name: 1 if exported by GLLVModels, 0.5 if defined but not
# exported, 0 if absent; plus #txt.jl.<name> labels. No model is fitted and no value is compared.
using GLLVModels
const ROWSF, OUTDIR = ARGS[1], ARGS[2]
mkpath(OUTDIR)
ex = Set(names(GLLVModels))
al = Set(names(GLLVModels; all = true))
lines = readlines(ROWSF)
hdr = split(lines[1], '\t')
col(n) = findfirst(==(n), hdr)
for l in lines[2:end]
    f = split(l, '\t'; keepempty = true)
    f[col("kind")] == "export_check_jl" || continue
    rid = f[col("row_id")]
    nms = [strip(s) for s in split(f[col("julia_call")], "/") if !isempty(strip(s))]
    out = String["#check\texport_check_jl", "#julia_version\t$(VERSION)"]
    for n in nms
        s = Symbol(n)
        v, lab = s in ex ? (1.0, "exported") : s in al ? (0.5, "defined_not_exported") : (0.0, "absent")
        push!(out, "jl.$n\t$v")
        push!(out, "#txt.jl.$n\t$lab")
    end
    write(joinpath(OUTDIR, "$rid.J.tsv"), join(out, "\n") * "\n")
end
