# jl_driver.jl <row_id> <datadir> <outdir> -- run ONE row on the Julia side (GLLVModels.jl), write <outdir>/<row_id>.J.tsv
using GLLVModels, LinearAlgebra, Random, Distributions, Statistics
const ROWID, DATADIR, OUTDIR = ARGS[1], ARGS[2], ARGS[3]
mkpath(OUTDIR)
include(joinpath(@__DIR__, "rows_jl.jl"))
t0 = time()
lines = String[]
try
    haskey(JROW, ROWID) || error("NO_JULIA_ROW_DEFINED")
    v = JROW[ROWID](DATADIR)
    for (k, x) in v
        k == ".rule" && (push!(lines, "#rule\t$x"); continue)
        k == ".note" && (push!(lines, "#note\t$x"); continue)
        if x isa Number
            push!(lines, "$k\t$(Float64(x))")
        elseif x isa AbstractArray{<:Number}
            for (i, xi) in enumerate(vec(x)); push!(lines, "$k.$i\t$(Float64(xi))"); end
        else
            push!(lines, "#txt.$k\t$(replace(string(x), r"[\t\n\r]+" => " "))")
        end
    end
catch e
    msg = replace(first(sprint(showerror, e), 400), r"[\t\n\r]+" => " ")
    push!(lines, "#error\t$msg")
end
pushfirst!(lines, "#runtime\t$(round(time() - t0; sigdigits = 4))")
write(joinpath(OUTDIR, "$ROWID.J.tsv"), join(lines, "\n") * "\n")
write(joinpath(OUTDIR, "$ROWID.J.done"), "done\n")
