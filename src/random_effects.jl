# Random-effects foundation for GLLVModels.jl — grouping-factor coding.
#
# A random-effects (RE) block is a latent block on a grouping factor, integrated out
# by the SAME marginal engines as the ordination latent variables. The per-level
# coefficients/BLUPs are integrated out (exactly like the LV scores z); only the
# variance components enter the packed θ. This file holds the grouping-coder shared by
# the RE fitters (`fit_random_effects.jl`).

# Map an arbitrary grouping column (any element type) to integer codes 1:L, returning
# (codes, levels) where levels[codes[i]] == values[i]. Stable order of first
# appearance, so the coding is deterministic and reproducible.
#
# A `missing`, `NaN` or `nothing` label is refused. `Dict` keys compare with `isequal`, so every such
# label used to become ONE extra level: the unlabelled observations were pooled into a single
# group and the fit returned `converged = true` on a model nobody asked for.
function _code_grouping(values::AbstractVector)
    _unlabelled(v) = ismissing(v) || v === nothing || (v isa AbstractFloat && isnan(v))
    k = findfirst(_unlabelled, values)
    k === nothing || throw(ArgumentError(
        "grouping labels must not be missing, NaN or nothing: $(count(_unlabelled, values)) of " *
        "$(length(values)) label(s) are, first at position $k. An observation without a " *
        "label belongs to no group; drop those observations or give them a label."))
    levels = Vector{eltype(values)}()
    index = Dict{eltype(values), Int}()
    codes = Vector{Int}(undef, length(values))
    @inbounds for (i, v) in enumerate(values)
        c = get(index, v, 0)
        if c == 0
            push!(levels, v)
            c = length(levels)
            index[v] = c
        end
        codes[i] = c
    end
    return codes, levels
end
