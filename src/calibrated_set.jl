include("calibrated_gaussian_engine.jl")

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
    calibrated_confset(Y, X, K, noise, trait; ranks, grid, level=.95, nsim=399, seed=1, draws=nothing)

Experimental confidence set for the fraction of structured variance shared
by one trait in a complete Gaussian model with known unit kernel `K`, known
positive observation variances and supplied latent ranks. The returned
components approximate test inversion on the given grid, including disconnected
components. A partial result exposes only the resolved components. Calibration
after rank selection and numerical coverage between grid points require their
own validation. Supply shared response panels through `draws` for parity checks.
"""
function calibrated_confset(Y, X, K, noise, trait::Integer; ranks,
                            grid=collect(range(0.,1.;length=41)), level=.95, nsim=399, seed=1,
                            draws=nothing)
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
