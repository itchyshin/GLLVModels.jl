using Test, JSON3
include(joinpath(@__DIR__,"..","tools","destination_b","compare_phylo_uncertainty.jl"))

@testset "Frozen marginal phylogenetic uncertainty" begin
    root=joinpath(@__DIR__,"..","docs","dev-log","core070")
    load(path)=JSON3.read(read(joinpath(root,path),String),Dict{String,Any})
    for kind in ("tree","pedigree")
        r=load("destination-b-uncertainty/$kind-r-attempt-01.json")
        p=load("destination-b-$kind/precision-reference.json")
        j=load(kind=="tree" ? "destination-b-tree/independent-attempt-02.json" :
            "destination-b-pedigree-fit/independent-attempt-02.json")
        result=compare_phylo_uncertainty(r,p,j)
        @test result["status"]=="pass" && result["qualified"]===false
        # Not verified in the 2027-01-02 Julia-only renewal: the frozen R DLL on disk.
        # Shown as Broken until a renewal supplies the DLL.
        if result["dll_verification"]["status"]=="verified"
            @test result["dll_verification"]["expected_dll_sha256"]==r["dll_sha256"]
        else
            @test result["dll_verification"]["waiver"]==_DB_DLL_WAIVER_TOKEN
            @test result["dll_verification"]["covered_source_sha256"]==Dict(_DB_DLL_WAIVER_SOURCES)
            @test_skip false # frozen DLL file not verified
        end
        for corrupt in (
            d -> d["uncertainty"]["covariance"][1][1] *= 2,
            d -> d["uncertainty"]["parameter_names"][1] = "wrong",
            d -> d["uncertainty"]["parameter_values"][1] += .1,
            d -> d["uncertainty"]["public_beta_vcov"][1][1] += .1,
            d -> d["uncertainty"]["pd_hessian"] = false,
            d -> d["fitted"]["convergence"] = 1,
            d -> d["data_sha256"] = "wrong")
            bad=deepcopy(r);corrupt(bad)
            @test_throws ArgumentError compare_phylo_uncertainty(bad,p,j)
        end
        for corrupt in (
            d -> d["interval_diagnostics"]["intervals"][1]["lower"] = Inf,
            d -> d["interval_diagnostics"]["intervals"][1]["upper"] += 1,
            d -> d["interval_diagnostics"]["intervals"][2]["name"] = "beta[1]",
            d -> d["initialization"]["r_fitted_coordinates_used"] = true)
            bad=deepcopy(j);corrupt(bad)
            @test_throws ArgumentError compare_phylo_uncertainty(r,p,bad)
        end
    end
end

@testset "Retained DLL waiver is explicit and bound to its sources" begin
    check(path;kw...)=_db_dll_verification(path,_DB_TREE_DLL_SHA,path;kw...)
    @test check(_DB_DLL_WAIVER_TOKEN)["status"]=="not_verified"
    # Any later change to a covered source restores the DLL requirement.
    covered=Dict(_DB_DLL_WAIVER_SOURCES)
    for name in keys(covered)
        changed=n -> n==name ? "changed" : covered[n]
        @test_throws ArgumentError check(_DB_DLL_WAIVER_TOKEN;source_hash=changed)
    end
    mktemp() do path,io
        write(io,"not the frozen DLL");close(io)
        @test_throws ArgumentError check(path)
        actual=bytes2hex(sha256(read(path)))
        @test _db_dll_verification(path,actual,path)["status"]=="verified"
        @test_throws ArgumentError _db_dll_verification(path,actual,path*"-other")
    end
end
