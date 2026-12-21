# Writes julia_params.txt for phase 2 of gen_zinb_boundary_sc.R (refs #1649): Julia's
# fit_zi_gllvm optimum on zinb_boundary_sc_data.csv, theta in TMB order b(5),
# theta_rr_B(5), log_phi(5), logit_zi(5), then the nll. Provenance only; not a test.
# Run from test/fixtures/: julia --project=<repo root> gen_zinb_boundary_sc_julia.jl
using GLLVModels, Printf
lines = readlines("zinb_boundary_sc_data.csv")
rows = [split(l, ",") for l in lines[2:end] if !isempty(strip(l))]
Y = permutedims([parse(Int, r[j + 1]) for r in rows, j in 1:5])
f = fit_zi_gllvm(Y; family = zi_nbinom2(), K = 1)
θ = vcat(f.β, vec(f.Λ), log.(f.phi), f.logit_zi)
open("julia_params.txt", "w") do io
    println(io, "theta ", join((@sprintf("%.17g", x) for x in θ), " "))
    println(io, "nll ", @sprintf("%.17g", -f.loglik))
end
