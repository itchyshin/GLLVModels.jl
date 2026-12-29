using GLLVModels, DelimitedFiles, Test
using Distributions: Binomial

out, rank_file, ridge_file, ridge_draft = ARGS
reference(tag) = read(joinpath(out, "$tag.txt"), String)
tokens(line) = split(strip(line))
normalized(text) = tokens(replace(text, "<NA>" => "NA"))

function table(file)
    data, names = readdlm(file, '\t', Any; header=true)
    return NamedTuple{Tuple(Symbol.(vec(names)))}(Tuple(collect.(eachcol(data))))
end

function compare_screen(screen, tag)
    rendered = sprint(show, MIME"text/plain"(), screen)
    expected = reference(tag)
    # R can put the evidence column on a second set of lines. Compare the
    # head and every printed field in each selected row independently.
    julia_lines = split(chomp(rendered), '\n')
    r_lines = split(chomp(expected), '\n')
    @test julia_lines[1:2] == r_lines[1:2]
    @test filter(l -> occursin("Fixed-design separation", l), julia_lines) ==
          filter(l -> occursin("Fixed-design separation", l), r_lines)
    rec = screen.recommendations
    show_rows = findall(s -> s in ("FAIL","WARN"), rec.status)
    @test filter(l -> occursin(r"Inspect|No pre-fit",l),julia_lines) ==
          filter(l -> occursin(r"Inspect|No pre-fit",l),r_lines)
    if !isempty(show_rows)
        @test occursin(r"Status\s+Action\s+Response\s+Evidence", rendered)
    end
    for i in Iterators.take(show_rows,5)
        expected_label = coalesce(rec.trait[i],"NA")
        @test any(l -> occursin(join([rec.status[i],rec.action[i],expected_label]," "),
                               join(normalized(l)," ")), r_lines)
        @test any(l -> occursin(join([rec.status[i],rec.action[i],expected_label]," "),
                               join(normalized(l)," ")), julia_lines)
        @test occursin(rec.evidence[i],expected)
        @test occursin(rec.evidence[i],rendered)
    end
    return rendered
end

function compare_rank(sel, tag)
    rendered = sprint((io,x) -> show(io,MIME"text/plain"(),x; rule=:gllvmtmb),sel)
    actual, ref = split(chomp(rendered), '\n'), split(chomp(reference(tag)), '\n')
    @test replace(first(actual), "GLLVModels" => "gllvmTMB") == first(ref)
    @test tokens.(actual[2:end]) == tokens.(ref[2:end])
    return rendered
end

@testset "Ordinary diagnostic text against pinned R" begin
    x = repeat([0,1],16)
    d = (; unit=eachindex(x), a=x, b=1 .- x, x)
    screen = GLLVModels.screen_gllvmTMB(:(responses(a,b) ~ 1 + x),d; unit=:unit,family=Binomial())
    compare_screen(screen,"screen-actionable")
    @test sprint(show,screen) == "gllvmTMB pre-fit response screen\n  FAIL 3 | PASS 4\n  Inspect 3 recommendations."

    clean = vec(collect(Iterators.product(1:5,0:1,0:1)))
    clean_data = (;unit=eachindex(clean),a=[v[2] for v in clean],b=[v[3] for v in clean])
    clean_screen = GLLVModels.screen_gllvmTMB(:(responses(a,b) ~ 1),clean_data; unit=:unit,
        family=Binomial(),control=screen_control(rare_warn_n=1,discordant_warn_n=1))
    compare_screen(clean_screen,"screen-ordinary")

    rec = (; trait=["response-$i" for i in 1:8], evidence=["controlled evidence $i" for i in 1:8],
           action=fill(first(screen.recommendations.action),8),
           status=["WARN","FAIL","FAIL","WARN","FAIL","WARN","PASS","WARN"])
    controlled = GLLVModels.GllvmTMBScreen(screen.summary, screen.traits, screen.pairs,
        screen.response_dependencies, screen.units, screen.design,
        (;severity=["warning","dependency_missing","warning"]), rec, screen.settings, screen.control)
    controlled_text = compare_screen(controlled,"screen-controlled")
    @test occursin("Inspect 7 recommendations",controlled_text)
    @test !occursin(r"controlled evidence [678]",controlled_text)

    rank = select_lv(:(responses(c,a,d,b) ~ 1 + latent(1 | unit,d=1,unique=false)),
                     table(rank_file); unit=:unit,d_max=2,criterion=:bic_sites,pd_hessian=true)
    @test rank.best_k == 2
    @test all(==(true),rank.pd_hessian)
    compare_rank(rank,"rank-sites")
    @test !occursin("saturated",sprint(show,MIME"text/plain"(),rank))
    @test_throws ArgumentError show(IOBuffer(),MIME"text/plain"(),rank;rule=:invented)

    failed = (K=4,status=:failed,loglik=NaN,message="controlled fit failure")
    controlled_rank = GLLVModels.LVSelection([1,2,3],[9,12,14],[-100,-100+1e-7,-101],
        [218.,224.,230.],[243.,257.,266.],[243.,257.,266.],[219.,225.,231.],
        [true,true,false],Union{Missing,Bool}[true,missing,false],1,nothing,[failed],:bic)
    compare_rank(controlled_rank,"rank-controlled")
end

# Keep the other lane's result type, fitter and report in a distinct
# namespace. The checked file is taken verbatim from its exact Git ref.
module RidgeDisplayDraft
using GLLVModels: fit_gaussian_gllvm, extract_communality
end
Base.include(RidgeDisplayDraft,ridge_draft)

function reference_ridge_rows(tag)
    lines = split(chomp(reference(tag)),'\n')
    firstrow = findfirst(l -> startswith(l,"Per-trait classification"),lines)
    return strip.(lines[firstrow+1:end])
end

number(v) = v == "NA" ? missing : Float64(v)
integer(v) = v == "NA" ? missing : Int(v)
message(v) = v == "NA" ? missing : String(v)
function ridge_paths(path)
    cols = table(path)
    return (Float64.(cols.tau), String.(cols.trait), number.(cols.max_loading),
            number.(cols.communality), number.(cols.logLik_at_map),
            integer.(cols.convergence), message.(cols.fit_error))
end

@testset "Read-only ridge display draft against pinned R" begin
    cols = ridge_paths(ridge_file)
    path = RidgeDisplayDraft.GllvmRidgePath(cols...)
    rendered = sprint(show,MIME"text/plain"(),path)
    start = findfirst("Per-trait classification",rendered)
    @test strip.(split(rendered[last(start)+1:end],'\n')[2:end]) == reference_ridge_rows("ridge-default")
    @test all(v -> v.verdict == "interior",RidgeDisplayDraft.ridge_path_verdict(path))
    tight = RidgeDisplayDraft.ridge_path_verdict(path;boundary_rel_thresh=.001)
    @test [v.trait for v in tight] == ["c","a","b"]
    @test all(v -> v.verdict == "penalty-determined",tight)
    @test all(l -> occursin("penalty-determined",l),reference_ridge_rows("ridge-tight"))
    first_tau2 = Set{String}()
    for i in eachindex(path.tau)
        if path.tau[i] == 2 && !(path.trait[i] in first_tau2)
            push!(first_tau2,path.trait[i])
            path.max_loading[i] = missing
        elseif isinf(path.tau[i])
            path.convergence[i] = 1
        end
    end
    for (tag, drop) in (("ridge-failed-infinite",false),("ridge-insufficient",true))
        if drop
            path.max_loading[path.tau .== .5] .= missing
        end
        rendered = sprint(show,MIME"text/plain"(),path)
        start = findfirst("Per-trait classification",rendered)
        @test strip.(split(rendered[last(start)+1:end],'\n')[2:end]) == reference_ridge_rows(tag)
        @test all(v -> v.inf_unconverged,RidgeDisplayDraft.ridge_path_verdict(path))
    end
end
