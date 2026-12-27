using GLLVModels, Test

# refs #947. The Poisson xlv Optim objective must return the 1e12 sentinel on an
# exception or a non-finite value, match the packed objective on a valid trial
# point, and rethrow InterruptException. Helpers are prefixed so this auto file
# can load beside test_phylo_xlv_verdict.jl.

const _PPXLV947_TREE = "(((A:0.3,B:0.3):0.2,(C:0.3,D:0.3):0.2):0.2,(E:0.4,F:0.4):0.2);"

struct _Ppxlv947InterruptY <: AbstractMatrix{Int}
    sz::Tuple{Int,Int}
end
Base.size(m::_Ppxlv947InterruptY) = m.sz
Base.getindex(::_Ppxlv947InterruptY, ::Int, ::Int) = throw(InterruptException())

@testset "phylo poisson xlv: guarded objective returns the sentinel, rethrows Interrupt (#947)" begin
    phy = GLLVModels.augmented_phy(_PPXLV947_TREE)
    p, n, K, q = 6, 30, 1, 1
    Y = [(t + s) % 6 for t in 1:p, s in 1:n]
    X = reshape(collect(range(-1.0, 1.0; length = n)), n, 1)
    rr = GLLVModels.rr_theta_len(p, K)
    th = zeros(p + q * K + rr + 1)
    @test GLLVModels._phylo_poisson_xlv_nll_guarded(th, Y, p, K, phy, X; q_lv = q) ==
          GLLVModels._phylo_poisson_xlv_nll_packed(th, Y, p, K, phy, X; q_lv = q)
    th[end] = 1000.0
    @test GLLVModels._phylo_poisson_xlv_nll_guarded(th, Y, p, K, phy, X; q_lv = q) == 1e12
    th0 = zeros(p + q * K + rr + 1)
    @test_throws InterruptException GLLVModels._phylo_poisson_xlv_nll_guarded(
        th0, _Ppxlv947InterruptY((p, n)), p, K, phy, X; q_lv = q)
end
