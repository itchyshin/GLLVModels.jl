using Test
using GLLVModels

# Issue #750: the docstring signature lines of the exported generics `getLV`,
# `predict`, `residuals` and `simulate` must list every keyword the methods
# accept (`mask`, `offset`, ...). Each method is matched to the docstring that
# documents it by its argument types, and every keyword name must appear in
# that docstring's signature block (up to the first blank line). The varargs
# slot `kwargs...` of the forwarding methods names no keyword and is skipped.
_docs_750(g) = Base.Docs.meta(GLLVModels)[Base.Docs.Binding(GLLVModels, g)].docs
_sig_block_750(doc) = first(split(join(doc.text), "\n\n"))
_kws_750(me) = [string(k) for k in Base.kwarg_decl(me) if !endswith(string(k), "...")]

@testset "postfit docstring signatures list all keywords (#750)" begin
    for g in (:getLV, :predict, :residuals, :simulate)
        f = getfield(GLLVModels, g)
        docs = _docs_750(g)
        for me in methods(f)
            me.module === GLLVModels || continue
            doc = get(docs, Base.tuple_type_tail(me.sig), nothing)
            doc === nothing && continue
            block = _sig_block_750(doc)
            for kw in _kws_750(me)
                @test occursin(kw, block)
            end
        end
    end
end

# A shared docstring can be stored under a union of complete tuple signatures.
_doc_keys_750(docs, signature) = [key for key in keys(docs) if signature in Base.uniontypes(key)]

# Require help for each native positional method named by the issue. Separate
# keyword-only overloads for the same fit type do not satisfy this check.
@testset "postfit docstrings explain mask and offset (#750)" begin
    first_arm = Tuple{GllvmFit,AbstractMatrix}
    second_arm = Tuple{GllvmFit}
    shared_key = Union{first_arm,second_arm}
    shared_docs = Dict(shared_key => nothing)
    @test _doc_keys_750(shared_docs, first_arm) == [shared_key]
    @test _doc_keys_750(shared_docs, second_arm) == [shared_key]
    @test isempty(_doc_keys_750(shared_docs, Tuple{BinomialFit,AbstractMatrix}))

    for (g, T) in ((:getLV, GllvmFit), (:getLV, BinomialFit), (:getLV, PoissonFit),
                   (:predict, GllvmFit), (:predict, BinomialFit), (:predict, PoissonFit),
                   (:residuals, GllvmFit), (:residuals, BinomialFit), (:residuals, PoissonFit),
                   (:simulate, BinomialFit), (:simulate, PoissonFit))
        docs = _docs_750(g)
        signature = g === :simulate ? Tuple{T,Integer} : Tuple{T,AbstractMatrix}
        matching_keys = _doc_keys_750(docs, signature)
        @test length(matching_keys) == 1
        length(matching_keys) == 1 || continue

        native_methods = [m for m in methods(getfield(GLLVModels, g))
                          if m.module === GLLVModels && Base.tuple_type_tail(m.sig) == signature]
        @test length(native_methods) == 1
        length(native_methods) == 1 || continue

        doc = docs[only(matching_keys)]
        kws = _kws_750(only(native_methods))
        for kw in kws
            @test occursin(kw, _sig_block_750(doc))
        end
        body = join(split(join(doc.text), "\n\n")[2:end], "\n\n")
        for kw in (g === :simulate ? ("offset",) : ("mask", "offset"))
            @test kw in kws
            @test occursin(kw, body)
        end
        @test occursin("ArgumentError", body)
    end
end
