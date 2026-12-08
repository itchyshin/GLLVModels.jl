using GLLVModels, Test, Markdown
using Base.Docs: meta, DocStr

# A bare underscore in docstring or docs prose (`family_id 16 ... some_name`, `Σ_phy ... K_B`)
# can open an emphasis span in Julia's Markdown parser: `_id 16 ... some_` becomes italic, the
# underscores vanish from the rendered text, and a ``[`f`](@ref)`` link inside the span is
# swallowed (it renders as dead text). The parser also pairs an underscore with one inside a
# LATER code span, so a single bare `X_lv` before `z_total` is enough. Put identifiers and
# symbols with underscores in backticks. This test parses every docstring and docs/src page and
# fails on any Italic/Bold node whose source delimiter is `_`/`__` rather than `*`/`**`.
# test_docstring_ref_linebreaks.jl catches the visible symptom (a leaked `](@ref)`); this
# catches the latent form before a link is added to the paragraph.

# Allowlist for INTENTIONAL underscore emphasis (`_not_` meant as italics), as
# "<binding or page file>" => "<span text>". Empty: every hit found so far was a bug.
const _INTENTIONAL_UNDERSCORE_EMPHASIS = Dict{String,Set{String}}()

_flat(x::AbstractString) = String(x)
_flat(x::Markdown.Code) = x.code
_flat(x::Union{Markdown.Bold, Markdown.Italic}) = _flat(x.text)
_flat(x::Markdown.Link) = _flat(x.text)
_flat(x::Vector) = join(map(_flat, x), "")
_flat(::Any) = ""

_emph!(out, x::Union{Markdown.Bold, Markdown.Italic}) = (push!(out, x); _emph!(out, x.text))
_emph!(out, x::Markdown.Paragraph) = _emph!(out, x.content)
_emph!(out, x::Markdown.Header) = _emph!(out, x.text)
_emph!(out, x::Markdown.List) = foreach(i -> _emph!(out, i), x.items)
_emph!(out, x::Markdown.BlockQuote) = _emph!(out, x.content)
_emph!(out, x::Markdown.Admonition) = _emph!(out, x.content)
_emph!(out, x::Markdown.Table) = foreach(r -> foreach(c -> _emph!(out, c), r), x.rows)
_emph!(out, x::Markdown.Link) = _emph!(out, x.text)
_emph!(out, x::Vector) = foreach(i -> _emph!(out, i), x)
_emph!(out, x::Markdown.MD) = _emph!(out, x.content)
_emph!(out, ::Any) = nothing

# (kind, text) of every Italic/Bold node of `text` whose raw source is delimited by underscores:
# the first 12 characters of the span text follow a `_` (`__`) and no `*` (`**`) in the source.
function _underscore_emphasis(text::AbstractString)
    nodes = Any[]; _emph!(nodes, Markdown.parse(text))
    hits = Tuple{String,String}[]
    for n in nodes
        t = _flat(n.text); isempty(t) && continue
        pre = first(t, min(12, length(t)))
        d = n isa Markdown.Bold ? ("__", "**") : ("_", "*")
        occursin(d[1] * pre, text) && !occursin(d[2] * pre, text) &&
            push!(hits, (n isa Markdown.Bold ? "Bold" : "Italic", t))
    end
    return hits
end

_allowed(key, t) = t in get(_INTENTIONAL_UNDERSCORE_EMPHASIS, key, Set{String}())

function _underscore_emphasis_docstrings(mod::Module)
    bad = String[]
    for (_, md) in meta(mod), (_, ds) in md.docs
        ds isa DocStr || continue
        key = string(ds.data[:binding])
        for (_, t) in _underscore_emphasis(join(string.(ds.text), ""))
            _allowed(key, t) || push!(bad, "$key ($(basename(string(get(ds.data, :path, "")))):$(get(ds.data, :linenumber, 0))): $(first(t, 40))")
        end
    end
    return sort!(unique(bad))
end

function _underscore_emphasis_pages(dir::AbstractString)
    isdir(dir) || return String[]
    bad = String[]
    for f in sort(readdir(dir)); endswith(f, ".md") || continue
        for (_, t) in _underscore_emphasis(read(joinpath(dir, f), String))
            _allowed(f, t) || push!(bad, "$f: $(first(t, 40))")
        end
    end
    return sort!(unique(bad))
end

@testset "docs/src pages: no bare-underscore emphasis span" begin
    bad = _underscore_emphasis_pages(joinpath(pkgdir(GLLVModels), "docs", "src"))
    isempty(bad) || println("pages with a bare-underscore emphasis span (backtick the identifier): ", join(bad, "\n  "))
    @test isempty(bad)
end

@testset "docstrings: no bare-underscore emphasis span" begin
    bad = _underscore_emphasis_docstrings(GLLVModels)
    isempty(bad) || println("docstrings with a bare-underscore emphasis span (backtick the identifier):\n  ", join(bad, "\n  "))
    @test isempty(bad)
end
