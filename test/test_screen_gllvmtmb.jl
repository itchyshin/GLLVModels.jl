using GLLVModels, Test, Distributions

# Numeric pin of screen_gllvmtmb against gllvmTMB::screen_gllvmTMB.
# The R generator and the cells it wrote live in
# test/parity/fixtures/miss_screen/. Comparator is the scorecard rule
# |a-b| <= 1e-6 + 1e-4*max(|a|,|b|).

const _SCREEN_FIX = joinpath(@__DIR__, "parity", "fixtures", "miss_screen")
const _SCREEN_ABS = 1e-6
const _SCREEN_REL = 1e-4

function _split_csv_line(line::AbstractString)
    fields = String[]
    buf = IOBuffer()
    in_quotes = false
    i = firstindex(line)
    n = lastindex(line)
    while i <= n
        c = line[i]
        if in_quotes
            if c == '"'
                j = nextind(line, i)
                if j <= n && line[j] == '"'
                    print(buf, '"')
                    i = j
                else
                    in_quotes = false
                end
            else
                print(buf, c)
            end
        else
            if c == '"'
                in_quotes = true
            elseif c == ','
                push!(fields, String(take!(buf)))
            else
                print(buf, c)
            end
        end
        i = nextind(line, i)
    end
    push!(fields, String(take!(buf)))
    return fields
end

function _read_screen_fixture(dir)
    schema_lines = readlines(joinpath(dir, "screen_columns.csv"))
    schema_acc = Dict{String,Vector{Tuple{Int,String}}}()
    for line in schema_lines[2:end]
        isempty(line) && continue
        tab, pos, col = _split_csv_line(line)
        push!(get!(() -> Tuple{Int,String}[], schema_acc, tab), (parse(Int, pos), col))
    end
    schema = Dict{String,Vector{String}}()
    for (tab, pairs) in schema_acc
        schema[tab] = [col for (_, col) in sort(pairs; by = first)]
    end

    cells = Dict{Tuple{String,String,Int,String},NamedTuple{(:kind, :value),Tuple{String,String}}}()
    nrows = Dict{Tuple{String,String},Int}()
    for line in readlines(joinpath(dir, "screen_cells.csv"))[2:end]
        isempty(line) && continue
        scenario, tab, row_s, col, kind, value = _split_csv_line(line)
        row = parse(Int, row_s)
        cells[(scenario, tab, row, col)] = (kind = kind, value = value)
        nrows[(scenario, tab)] = max(get(nrows, (scenario, tab), 0), row)
    end
    return schema, cells, nrows
end

mutable struct _ScreenDiffs
    max_abs::Float64
    max_rel::Float64
    abs_where::String
    rel_where::String
    n_number::Int
    n_string::Int
    n_missing::Int
end

_ScreenDiffs() = _ScreenDiffs(0.0, 0.0, "", "", 0, 0, 0)

function _note_number!(diffs, where, a, b)
    diffs.n_number += 1
    absdiff = abs(a - b)
    denom = max(abs(a), abs(b))
    reldiff = denom == 0 ? 0.0 : absdiff / denom
    if absdiff > diffs.max_abs
        diffs.max_abs = absdiff
        diffs.abs_where = where
    end
    if reldiff > diffs.max_rel
        diffs.max_rel = reldiff
        diffs.rel_where = where
    end
    return absdiff <= _SCREEN_ABS + _SCREEN_REL * denom
end

function _cycle(v, n)
    return [v[mod1(i, length(v))] for i in 1:n]
end

function _doc_Y()
    a = [ones(10); 0.0; 0.0]
    b = copy(a)
    c = repeat([0.0, 1.0], 6)
    return permutedims([a b c])
end

function _screen_cases()
    cases = Pair{String,Any}[]
    Ydoc = _doc_Y()
    push!(cases, "doc_example" => screen_gllvmtmb(
        Ydoc; trait_names = ["a", "b", "c"], unit = 1:12, latent_rank = 2))
    push!(cases, "doc_probit" => screen_gllvmtmb(
        Ydoc; trait_names = ["a", "b", "c"], unit = 1:12, latent_rank = 2,
        link = ProbitLink()))
    n = 20
    rare = [1.0; zeros(n - 1)]
    all_zero = zeros(n)
    base = repeat([0.0, 1.0], n ÷ 2)
    Ysparse = permutedims([rare all_zero base base 1 .- base])
    push!(cases, "sparse_dup" => screen_gllvmtmb(
        Ysparse;
        trait_names = ["rare", "all_zero", "base", "base_dup", "base_comp"],
        unit = 1:n, latent_rank = 2))
    n = 30
    A = _cycle([1.0, 0.0, 0.0], n)
    B = _cycle([0.0, 1.0, 0.0], n)
    C = _cycle([0.0, 0.0, 1.0], n)
    D = _cycle([0.0, 1.0], n)
    push!(cases, "one_hot" => screen_gllvmtmb(
        permutedims([A B C D]); trait_names = ["A", "B", "C", "D"],
        unit = 1:n, latent_rank = 2))
    push!(cases, "one_hot_constant" => screen_gllvmtmb(
        permutedims([A B C ones(n)]); trait_names = ["A", "B", "C", "D"],
        unit = 1:n, latent_rank = 2))
    push!(cases, "one_hot_dup" => screen_gllvmtmb(
        permutedims([A B C C]); trait_names = ["A", "B", "C", "D"],
        unit = 1:n, latent_rank = 2))
    n = 12
    x = repeat([0.0, 1.0], 6)
    a = copy(x)
    b = repeat([1.0, 0.0], 6)
    push!(cases, "design_risk" => screen_gllvmtmb(
        permutedims([a b]); trait_names = ["a", "b"], unit = 1:n,
        latent_rank = 2, intercept = false, X = [x x]))
    n = 1000
    x = repeat([0.0, 1.0]; inner = n ÷ 2)
    y = copy(x)
    y[[1:10; 501:510]] .= 1 .- y[[1:10; 501:510]]
    push!(cases, "strong_assoc" => screen_gllvmtmb(
        permutedims([x y]); trait_names = ["x", "y"], unit = 1:n))
    push!(cases, "long_rare" => screen_gllvmtmb(
        [1.0; zeros(19)], fill("indicator", 20); unit = 1:20))
    push!(cases, "long_balanced" => screen_gllvmtmb(
        repeat([0.0, 1.0], 10), fill("indicator", 20); unit = 1:20))
    push!(cases, "long_no_unit" => screen_gllvmtmb(
        [0.0, 1.0, 0.0, 1.0, 1.0], fill("indicator", 5)))
    yna = Union{Missing,Float64}[1.0, 0.0, missing, 0.0, 1.0]
    push!(cases, "long_na" => screen_gllvmtmb(
        yna, fill("indicator", 5); unit = 1:5))
    push!(cases, "weights" => screen_gllvmtmb(
        [1.0, 2.0, 3.0, 0.0], fill("indicator", 4);
        unit = 1:4, weights = [5.0, 5.0, 5.0, 4.0]))
    push!(cases, "malformed_binary" => screen_gllvmtmb(
        [0.0, 1.0, 2.0, 0.0, 1.0], fill("indicator", 5); unit = 1:5))
    push!(cases, "malformed_cbind" => screen_gllvmtmb(
        [1.0, 2.0, -1.0, 3.0], fill("indicator", 4);
        unit = 1:4, failure = [3.0, 2.0, 5.0, 0.0]))
    push!(cases, "unsupported_poisson" => screen_gllvmtmb(
        [0.0, 1.0, 0.0, 2.0, 3.0, 0.0], fill("count", 6);
        unit = 1:6, family = Poisson()))
    push!(cases, "unsupported_gaussian" => screen_gllvmtmb(
        [0.0, 1.0, 0.2], fill("y", 3); unit = 1:3, family = Normal()))
    cna = Vector{Union{Missing,Float64}}(repeat([0.0, 1.0], 6))
    cna[1] = missing
    a = [ones(10); 0.0; 0.0]
    Yna = Matrix{Union{Missing,Float64}}(undef, 3, 12)
    Yna[1, :] = a
    Yna[2, :] = a
    Yna[3, :] = cna
    push!(cases, "wide_na" => screen_gllvmtmb(
        Yna; trait_names = ["a", "b", "c"], unit = 1:12, latent_rank = 2))
    x = [0.0, 1, 0, 1, 0, 1, 0, 1]
    y = [0.0, 0, 1, 1, 0, 1, 1, 0]
    push!(cases, "affine_indep" => screen_gllvmtmb(
        permutedims([x y]); trait_names = ["x", "y"], unit = 1:8, latent_rank = 1))
    return cases
end

function _compare_case!(diffs, scenario, scr, schema, cells, nrows)
    for tab in sort!(collect(keys(schema)))
        nt = screen_table(scr, tab)
        cols = schema[tab]
        got_cols = [string(k) for k in keys(nt)]
        @test got_cols == cols
        n = length(getproperty(nt, Symbol(cols[1])))
        @test n == get(nrows, (scenario, tab), 0)
        for i in 1:n
            for col in cols
                where = "$scenario.$tab[$i].$col"
                expected = cells[(scenario, tab, i, col)]
                raw = getproperty(nt, Symbol(col))[i]
                if expected.kind == "number"
                    @test raw isa Real && raw !== missing
                    ok = _note_number!(diffs, where, parse(Float64, expected.value), Float64(raw))
                    @test ok
                elseif expected.kind == "missing"
                    diffs.n_missing += 1
                    @test raw === missing
                elseif expected.kind == "bool"
                    @test string(raw) == expected.value
                else
                    diffs.n_string += 1
                    @test String(raw) == expected.value
                end
            end
        end
    end
end

@testset "screen_gllvmtmb" begin
    schema, cells, nrows = _read_screen_fixture(_SCREEN_FIX)
    diffs = _ScreenDiffs()
    cases = _screen_cases()
    @testset "fixture $(first(case))" for case in cases
        _compare_case!(diffs, first(case), last(case), schema, cells, nrows)
    end
    println("MISS_SCREEN max_abs=$(diffs.max_abs) at $(diffs.abs_where)")
    println("MISS_SCREEN max_rel=$(diffs.max_rel) at $(diffs.rel_where)")
    println("MISS_SCREEN n_number=$(diffs.n_number) n_string=$(diffs.n_string) n_missing=$(diffs.n_missing)")

    @testset "headlines from the gllvmTMB screen tests" begin
        byname = Dict(first(c) => last(c) for c in cases)
        traits = screen_table(byname["doc_example"], "traits")
        @test traits.status == ["WARN", "WARN", "WARN"]
        @test traits.severity == ["strong", "strong", "moderate"]
        @test traits.minority_count == [2.0, 2.0, 6.0]
        sparse = screen_table(byname["sparse_dup"], "traits")
        @test sparse.status[indexin(["rare", "all_zero", "base"], sparse.trait)] ==
              ["WARN", "FAIL", "PASS"]
        pairs = screen_table(byname["sparse_dup"], "pairs")
        dup = findfirst(i -> pairs.trait_i[i] == "base" && pairs.trait_j[i] == "base_dup",
                         eachindex(pairs.status))
        comp = findfirst(i -> pairs.trait_i[i] == "base" && pairs.trait_j[i] == "base_comp",
                          eachindex(pairs.status))
        @test pairs.status[dup] == "FAIL" && pairs.severity[dup] == "duplicate"
        @test pairs.status[comp] == "FAIL" && pairs.severity[comp] == "complement"
        design = screen_table(byname["one_hot"], "design")
        aff = findfirst(==("response_affine_rank"), design.component)
        @test design.value[aff] == 4
        @test design.threshold[aff] == 5
        deps = screen_table(byname["one_hot"], "response_dependencies")
        hot = findall(==("one_hot_block"), deps.type)
        @test length(hot) == 1
        @test occursin("A", deps.traits[hot[1]])
        @test occursin("B", deps.traits[hot[1]])
        @test occursin("C", deps.traits[hot[1]])
        @test !occursin("D", deps.traits[hot[1]])
        risk = screen_table(byname["design_risk"], "design")
        @test risk.status[indexin(["fixed_effect_rank", "latent_rank_1"], risk.component)] ==
              ["FAIL", "WARN"]
        assoc = screen_table(byname["strong_assoc"], "pairs")
        @test assoc.status == ["WARN"]
        @test assoc.severity == ["strong_association"]
        @test assoc.discordant_n == [20]
        @test assoc.phi[1] > 0.95
        rare = screen_table(byname["long_rare"], "traits")
        @test rare.status == ["WARN"] && rare.severity == ["strong"]
        bad = screen_table(byname["malformed_binary"], "traits")
        @test bad.status == ["FAIL"] && bad.severity == ["invalid"] && bad.invalid_n == [1]
        cbind = screen_table(byname["malformed_cbind"], "traits")
        @test cbind.invalid_n == [1]
        pois = byname["unsupported_poisson"]
        @test screen_table(pois, "traits").status == ["NOT_CHECKED"]
        @test screen_table(pois, "recommendations").action == ["unsupported"]
        @test screen_table(pois, "settings").link == ["log"]
        @test screen_table(pois, "settings").family == ["poisson"]
        @test screen_table(byname["unsupported_gaussian"], "settings").link == ["identity"]
        @test screen_table(byname["doc_probit"], "settings").link == ["probit"]
    end

    @testset "api guards" begin
        @test screen_gllvmTMB === screen_gllvmtmb
        @test GLLVModels.screen_gllvmTMB === screen_gllvmtmb
        @test screen_control().screening_module == "binomial"
        @test screen_control().separation == "none"
        @test_throws ArgumentError screen_control(screening_module = "poisson")
        @test_throws ArgumentError screen_control(separation = "both")
        @test_throws ArgumentError screen_control(prevalence_warn = (0.9, 0.1))
        @test_throws ArgumentError screen_control(rare_warn_n = -1)
        @test_throws ArgumentError screen_control(phi_warn = 1.2)
        Y = _doc_Y()
        @test_throws ArgumentError screen_gllvmtmb(Y; known_groups = Dict("g" => ["a", "b"]))
        @test_throws ArgumentError screen_gllvmtmb(Y; Xcoef_fixed = Dict("a" => 0))
        @test_throws ArgumentError screen_gllvmtmb(
            Y; control = screen_control(separation = "fixed"))
        @test_throws ArgumentError screen_gllvmtmb(Y; trait_names = ["a", "a", "c"])
        @test_throws ArgumentError screen_gllvmtmb(
            Y; weights = ones(size(Y)), failure = zeros(size(Y)))
        scr = screen_gllvmtmb(Y; trait_names = ["a", "b", "c"], unit = 1:12)
        @test_throws ArgumentError screen_table(scr, "not_a_table")
        @test screen_table(scr) == screen_table(scr, "summary")
        @test_throws ArgumentError screen_gllvmtmb(fill(missing, 2, 3))
    end
end
