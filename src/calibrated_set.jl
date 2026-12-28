include("calibrated_gaussian_engine.jl")
include("calibrated_targets.jl")
using Random, LinearAlgebra

_calibrated_empty() = zeros(Float64, 0, 2)

function _calibrated_check_grid(grid)
    grid isa AbstractVector && length(grid) >= 2 &&
        all(x -> x isa Real && isfinite(x), grid) &&
        first(grid) == 0 && last(grid) == 1 && all(>(0), diff(grid)) ||
        throw(ArgumentError("Supply an increasing finite grid including 0 and 1"))
end

function _calibrated_components(grid, keep)
    _calibrated_check_grid(grid)
    length(grid)==length(keep) && all(x -> x===true || x===false || ismissing(x),keep) ||
        throw(ArgumentError("Supply one logical decision per candidate"))
    edges = vcat(0.,grid[1:end-1] .+ diff(grid)./2,1.)
    retained = findall(==(true),coalesce.(keep,false))
    components = if isempty(retained)
        _calibrated_empty()
    else
        jumps = diff(retained) .> 1
        hcat(edges[retained[vcat(true,jumps)]],edges[retained[vcat(jumps,true)] .+ 1])
    end
    status = any(ismissing,keep) ? :partial_set : isempty(retained) ? :empty_set :
             all(keep) ? :full_range : :resolved_set
    (;status,components)
end

"""
    calibrated_confset(Y, X, K, noise, trait; ranks, grid=nothing, level=.95,
                       nsim=399, seed=1, draws=nothing, target=:communality,
                       other_trait=nothing)

Experimental bootstrap likelihood-ratio inversion in a complete Gaussian model
with known kernel `K`, known nonnegative observation variances and supplied ranks.
If `P` is the structured trait covariance and `Q` is the independent covariance
including observation noise, `:variance` targets `P[j,j]`. Supply a finite
variance grid beginning at zero. Its upper tail remains untested.
`:repeatability` targets `P[j,j]/(P[j,j]+Q[j,j])` per unit kernel diagonal.
A zero denominator is undefined and positive known noise rules out one.
`:correlation` targets `P[j,k]/sqrt(P[j,j]*P[k,k])` with `k=other_trait`.
Either structured variance at zero leaves correlation undefined.
The default target is `:communality`. Fraction grids include 0 and 1, and
correlation grids include -1 and 1. For the three new targets, `draws` takes
one column-major response panel per candidate with `nsim` columns per panel.

Components are numerical approximations on the supplied grid. The decision
table reports unresolved candidates. Continuous interval coverage and coverage
after rank selection require separate validation.
"""
function calibrated_confset(Y, X, K, noise, trait::Integer; ranks,
                            grid=nothing, level=.95, nsim=399, seed=1,
                            draws=nothing,target=:communality,other_trait=nothing)
    target in (:communality,:variance,:repeatability,:correlation) || throw(ArgumentError("Unsupported calibrated target"))
    if isnothing(grid)
        target==:variance && throw(ArgumentError("Supply a finite variance grid beginning at zero"))
        grid=collect(range(target==:correlation ? -1. : 0.,1.;length=41))
    end
    if target!=:communality
        other=target==:correlation ? other_trait : trait
        return _calibrated_target(Y,X,K,noise,trait,other,target,grid,ranks,level,nsim,seed,draws)
    end
    _calibrated_check_grid(grid)
    fit = try
        GaussianQuartet.inference(Y,X,K,noise,trait,grid; B=nsim,level,seed,ranks,draws)
    catch e
        if e isa ArgumentError && startswith(e.msg,"Unqualified baseline: ")
            return (;status=:unresolved_fit,estimate=NaN,fitted_total=NaN,
                    components=_calibrated_empty(),tests=nothing,
                    fit_status=Symbol(replace(e.msg,"Unqualified baseline: "=>"",count=1)),
                    grid_resolution=maximum(diff(grid)),experimental=true)
        end
        rethrow()
    end
    total = fit.observed.free.W[size(X,2)+ranks[1]+1,trait] +
            sum(abs2,@view fit.observed.free.W[size(X,2)+1:size(X,2)+ranks[1],trait])
    status = _calibrated_fit_status(total,fit.fraction_status)
    result = if isnothing(status)
        keep = map(fit.tests) do t
            t.status == :retain ? true : t.status == :reject ? false : missing
        end
        _calibrated_components(grid,keep)
    else
        (;status,components=_calibrated_empty())
    end
    (;result...,estimate=isnothing(status) ? fit.estimate : NaN,
      fitted_total=total,tests=fit.tests,fit_status=fit.fraction_status,
      grid_resolution=maximum(diff(grid)),experimental=true)
end


function _calibrated_fit_status(total,status)
    !isfinite(total) || total<0 ? :unresolved_fit :
        total==0 ? :undefined_fraction : status!=:ok ? :unresolved_fit : nothing
end
