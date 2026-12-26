# Parse source without executing package code. Include short-form methods.
function visit(x, file, line=0)
    x isa Expr || return
    if x.head in (:function, :(=))
        sig = x.args[1]
        base = sig
        while base isa Expr && base.head in (:where, :(::))
            base = base.args[1]
        end
        if base isa Expr && base.head == :call
            name = last(split(string(base.args[1]), '.'))
            keywords = String[]
            for part in base.args[2:end]
                part isa Expr && part.head == :parameters || continue
                for kw in part.args
                    arg = kw isa Expr && kw.head == :kw ? kw.args[1] : kw
                    arg isa Expr && arg.head == :(::) && (arg = arg.args[1])
                    push!(keywords, string(arg))
                end
            end
            println(name, '\t', join(keywords, "|"), '\t', file, ':', line, '\t', replace(string(sig), r"\s+" => " "))
        end
        return
    end
    x.head in (:module, :toplevel, :block, :macrocall, :if) || return
    for child in x.args
        child isa LineNumberNode && (line = child.line)
        visit(child, file, line)
    end
end
for file in sort(readlines(`git ls-tree -r --name-only $(ARGS[1]) src`))
    endswith(file, ".jl") || continue
    visit(Meta.parseall(read(`git show $(ARGS[1]):$file`, String)), file)
end
