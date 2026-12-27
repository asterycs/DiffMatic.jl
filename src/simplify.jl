# Copyright 2025, Jimmy Envall and contributors
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

function simplify(arg::Value)
    return arg
end

function simplify(arg::UnaryOperation{Op}) where {Op}
    return UnaryOperation{Op}(simplify(evaluate(arg.arg)))
end

function simplify(arg::BinaryOperation{Op}) where {Op}
    simplified =
        evaluate(simplify(Op(), simplify(evaluate(arg.arg1)), simplify(evaluate(arg.arg2))))

    # Ensure the output is consistent.
    if !issetequal(get_free_indices(simplified), get_free_indices(arg))
        @assert false "Something went wrong, please open an issue with your input."
    end

    return simplified
end

function simplify(arg::BinaryOperation{Mult})
    renamed = rename_unary_deltas(arg)
    a1 = simplify(evaluate(renamed.arg1))
    a2 = simplify(evaluate(renamed.arg2))
    rewritten = graph_rewrite(a1, a2, unique(get_free_indices(renamed)))
    if !isnothing(rewritten)
        return rewritten
    end
    return evaluate(simplify(Mult(), a1, a2))
end

# Rename delta-pinned indices across unary functions.
# Example: cos(x₅δ₅⁸)y⁵ -> cos(x⁸)y⁸.
function rename_unary_deltas(arg::BinaryOperation{Mult})
    free_letters = Set(i.letter for i ∈ get_free_indices(arg))
    factors = collect_factors(arg)

    for k ∈ eachindex(factors)
        unary = factors[k]

        if !(unary isa UnaryOperation)
            continue
        end

        inner = collect_factors(unary.arg)

        for δ ∈ [f for f ∈ inner if f isa KrD]
            ids = δ.indices
            i_free = ids[1].letter ∈ free_letters
            j_free = ids[2].letter ∈ free_letters

            if !(i_free ⊻ j_free)
                continue
            end

            onto = i_free ? ids[1] : ids[2]
            from_letter = i_free ? ids[2].letter : ids[1].letter

            # Every bound letter will be renamed to the pinned letter.
            occurrences =
                [i for g ∈ factors for i ∈ get_indices(g) if i.letter == onto.letter]

            if length(occurrences) != 1
                continue
            end

            # No other delta may touch the bound letter: the rename below rewrites
            # every index on that letter, including indices inside other deltas.
            krd_count = count(
                d ->
                    d isa KrD && from_letter ∈ (d.indices[1].letter, d.indices[2].letter),
                (d for g ∈ factors for d ∈ deep_factors(g)),
            )

            if krd_count != 1
                continue
            end

            # No leaf carries the bound letter twice (renaming would collide
            # two indices on it).
            leaves = (d for g ∈ factors for d ∈ deep_factors(g))
            if any(
                leaf -> count(i -> i.letter == from_letter, get_indices(leaf)) > 1,
                leaves,
            )
                continue
            end

            rest = [f for f ∈ inner if !(f isa KrD && f == δ)]

            if isempty(rest)
                continue
            end

            new_unary = UnaryOperation{typeof(unary).parameters[1]}(
                to_binary_operation(Mult(), rest),
            )

            new_factors = copy(factors)
            new_factors[k] = new_unary

            for m ∈ eachindex(new_factors)
                g = new_factors[m]

                for i ∈ get_indices(g)
                    if i.letter == from_letter
                        g = update_index(g, i, onto; allow_shape_change = true)
                    end
                end

                new_factors[m] = g
            end

            renamed = to_binary_operation(Mult(), new_factors)

            # TODO: Remove this check once the new standardization is in place.
            if issetequal(get_free_indices(renamed), get_free_indices(arg)) &&
               standard_shape_leaves(renamed)
                return renamed
            end

            return arg
        end
    end

    return arg
end

function standard_shape_leaves(arg::Union{Variable,Literal,KrD,Zero})
    return is_standard_form(arg)
end

function standard_shape_leaves(arg::Real)
    return true
end

function standard_shape_leaves(arg::UnaryOperation{Op}) where {Op}
    return standard_shape_leaves(arg.arg)
end

function standard_shape_leaves(arg::Power)
    return standard_shape_leaves(arg.base)
end

function standard_shape_leaves(arg::BinaryOperation)
    return standard_shape_leaves(arg.arg1) && standard_shape_leaves(arg.arg2)
end

function deep_factors(arg::Real)
    return Any[]
end

function deep_factors(arg::Union{Variable,Literal,KrD,Zero})
    return Any[arg]
end

function deep_factors(arg::UnaryOperation{Op}) where {Op}
    return deep_factors(arg.arg)
end

function deep_factors(arg::Power)
    return deep_factors(arg.base)
end

function deep_factors(arg::BinaryOperation)
    return [deep_factors(arg.arg1); deep_factors(arg.arg2)]
end

function to_binary_operation(op::Op, terms::AbstractArray) where {Op}
    if length(terms) == 1
        return first(terms)
    end

    return BinaryOperation{Op}(to_binary_operation(op, terms[1:(end-1)]), terms[end])
end

function simplify(::Mult, arg1::BinaryOperation{Mult}, arg2::Literal)
    op = BinaryOperation{Mult}(arg1, arg2)

    op = invoke(simplify, Tuple{Mult,BinaryOperation{Mult},Tensor}, Mult(), arg1, arg2)

    arg2_free_ids = get_free_indices(arg2)

    if !can_contract(arg1, arg2) || length(arg2_free_ids) != 1
        return op
    end

    target_idx = only(arg2_free_ids)
    tied_idx = flip(target_idx)
    factors = collect_factors(arg1)

    carriers = [k for k ∈ eachindex(factors) if tied_idx ∈ get_free_indices(factors[k])]

    if length(carriers) < 2
        return op
    end

    # Find element-wise product of matrices
    rest = [i for k ∈ carriers for i ∈ get_free_indices(factors[k]) if i != tied_idx]

    if length(unique(rest)) != length(rest)
        return op
    end

    delta = findfirst(k -> factors[k] isa KrD, carriers)
    reshaped = nothing

    if isnothing(delta)
        # E.g. x¹y¹1₁
        chosen = first(carriers)
        factors[chosen] =
            update_index(factors[chosen], tied_idx, target_idx; allow_shape_change = true)
        reshaped = evaluate(to_binary_operation(Mult(), factors))
    else
        # E.g. arg1 = x₁δ₁² arg2 = 1¹
        k = carriers[delta]
        wire_ids = filter(!isequal(tied_idx), get_free_indices(factors[k]))

        if length(wire_ids) != 1
            return op
        end

        wire = only(wire_ids)

        # Prevent the merge from tying to other factors.
        # Example: diag(A * B) -> A⁶₅B⁵₇δ⁶₇1⁷ -> A⁶₅B⁵⁶.
        if any(j -> j ∉ carriers && wire ∈ get_free_indices(factors[j]), eachindex(factors))
            return op
        end

        merged = Any[]

        for j ∈ eachindex(factors)
            if j == k
                continue
            end

            factor = factors[j]

            if j ∈ carriers
                factor = update_index(factors[j], tied_idx, wire; allow_shape_change = true)
            end

            push!(merged, factor)
        end

        reshaped = evaluate(to_binary_operation(Mult(), merged))
    end

    if !issetequal(get_free_indices(reshaped), get_free_indices(op))
        return op
    end

    if arg2.value != 1
        reshaped = BinaryOperation{Mult}(arg2.value, reshaped)
    end

    return simplify(reshaped)
end

function simplify(::Mult, arg1::Tensor, arg2::BinaryOperation{Mult})
    return simplify(Mult(), arg2, arg1)
end

function build_graph(factors)
    pendants = Dict{Int,Vector{Any}}()
    edges = Vector{Tuple{Any,Vector{Int}}}()
    scalars = Any[]

    for f ∈ factors
        ids = get_free_indices(f)

        if isempty(ids)
            push!(scalars, f)
            continue
        end

        if length(ids) > 2
            return nothing
        end

        letters = [i.letter for i ∈ ids]

        # A factor carrying the same letter twice is a trace.
        if length(letters) != length(unique(letters))
            return nothing
        end

        if length(ids) == 1
            push!(get!(pendants, only(letters), Any[]), f)
        else
            push!(edges, (f, letters))
        end
    end

    return (pendants, edges, scalars)
end

function set_letter_variance(f, letter, upper)
    for i ∈ get_free_indices(f)
        if i.letter != letter
            continue
        end

        target = upper ? Upper(letter) : Lower(letter)

        if i != target
            f = update_index(f, i, target; allow_shape_change = true)
        end
    end

    return f
end

function node_degrees(edges)
    degree = Dict{Int,Int}()

    for (_, ls) ∈ edges, l ∈ ls
        degree[l] = get(degree, l, 0) + 1
    end

    return degree
end

function find_dead_end(pendants, edges, pinned)
    degree = node_degrees(edges)

    for (k, (_, ls)) ∈ enumerate(edges)
        for (near, far) ∈ ((ls[1], ls[2]), (ls[2], ls[1]))
            if degree[near] == 1 && !(near ∈ pinned)
                return (k, near, far)
            end
        end
    end

    return nothing
end

function collapse_dead_ends!(pendants, edges, pinned)
    while true
        dead = find_dead_end(pendants, edges, pinned)

        if isnothing(dead)
            return
        end

        k, near, far = dead
        f, _ = edges[k]

        parts = Any[set_letter_variance(p, near, true) for p ∈ get(pendants, near, Any[])]
        push!(parts, set_letter_variance(f, near, false))
        folded = to_binary_operation(Mult(), parts)
        delete!(pendants, near)
        deleteat!(edges, k)
        push!(get!(pendants, far, Any[]), folded)
    end
end

function walk_path(pendants, edges, start)
    visited_edges = Set{Int}()
    nodes = Int[]
    path_edges = Any[]
    node = start

    while true
        if node ∈ nodes
            return nothing
        end

        push!(nodes, node)
        next = nothing

        for (j, (_, js)) ∈ enumerate(edges)
            if j ∉ visited_edges && node ∈ js
                next = j
                break
            end
        end

        if isnothing(next)
            break
        end

        g, gs = edges[next]
        push!(visited_edges, next)
        push!(path_edges, g)
        node = only(filter(!isequal(node), gs))
    end

    if length(visited_edges) != length(edges)
        return nothing
    end

    return (nodes, path_edges)
end

function letter_variance(f, letter)
    ids = filter(i -> i.letter == letter, get_free_indices(f))

    return isempty(ids) ? nothing : first(ids)
end

function orient(nodes, path_edges, pendants, pinned)
    if isempty(path_edges)
        ps = get(pendants, only(nodes), Any[])

        return isempty(ps) ? nothing : Vector{Any}[ps]
    end

    anchor = letter_variance(first(path_edges), first(nodes))

    if isnothing(anchor)
        return nothing
    end

    tie_upper = anchor isa Lower
    last_node = last(nodes)

    if last_node ∈ pinned
        far = letter_variance(last(path_edges), last_node)

        if isnothing(far) || (far isa Upper) != tie_upper
            return nothing
        end
    end

    groups = Vector{Any}[]

    for (k, n) ∈ enumerate(nodes)
        terminal = k == length(nodes)
        ps = get(pendants, n, Any[])

        if !isempty(ps)
            if n ∈ pinned
                push!(groups, Any[p for p ∈ ps])
            else
                v = terminal ? !tie_upper : tie_upper
                push!(groups, Any[set_letter_variance(p, n, v) for p ∈ ps])
            end
        end

        if terminal
            continue
        end

        e = path_edges[k]
        m = nodes[k+1]

        if !(n ∈ pinned)
            e = set_letter_variance(e, n, !tie_upper)
        end

        if !(m ∈ pinned)
            e = set_letter_variance(e, m, tie_upper)
        end

        push!(groups, Any[e])
    end

    return groups
end

function find_parallel_edges(edges)
    for i ∈ eachindex(edges)
        for j ∈ eachindex(edges)
            if i >= j
                continue
            end

            i_ids = get_free_indices(edges[i][1])
            j_ids = get_free_indices(edges[j][1])

            if issetequal(i_ids, j_ids)
                return (i, j)
            end
        end
    end

    return nothing
end

function contract_parallel_edges!(edges)
    while true
        found = find_parallel_edges(edges)

        if isnothing(found)
            return
        end

        i, j = found
        edges[i] = (BinaryOperation{Mult}(edges[i][1], edges[j][1]), edges[i][2])
        deleteat!(edges, j)
    end
end

# Put hadamard products at the start
function sort_factors(factors)
    selected_factors = falses(length(factors))
    sorted_factors = Any[]

    for (fi, _) ∈ enumerate(factors)
        if selected_factors[fi]
            continue
        end

        factor = factors[fi]
        indices = get_free_indices(factor)
        added = false

        for (oi, _) ∈ enumerate(factors)
            if selected_factors[oi]
                continue
            end
            if oi == fi
                continue
            end

            other_indices = get_free_indices(factors[oi])

            if isempty(setdiff(indices, other_indices)) &&
               length(indices) == length(other_indices)
                push!(sorted_factors, factors[oi])
                added = true
                selected_factors[oi] = true
            end
        end

        if added
            push!(sorted_factors, factors[fi])
            selected_factors[fi] = true
        end
    end

    for (si, _) ∈ enumerate(selected_factors)
        if !selected_factors[si]
            push!(sorted_factors, factors[si])
        end
    end

    return sorted_factors
end

# Factor graph (https://www.eigentales.com/Factor-Graphs/) based reordering.
function graph_rewrite(arg1, arg2, target_indices)
    factors = [collect_factors(arg1); collect_factors(arg2)]
    pinned = [i.letter for i ∈ target_indices]

    built = build_graph(factors)

    if isnothing(built)
        return nothing
    end

    pendants, edges, scalars = built

    contract_parallel_edges!(edges)

    collapse_dead_ends!(pendants, edges, pinned)

    degree = node_degrees(edges)

    if any(d -> d > 2, values(degree))
        return nothing
    end

    nodes = union(Set(keys(pendants)), Set(l for (_, ls) ∈ edges for l ∈ ls))

    starts = if isempty(edges)
        length(nodes) == 1 ? collect(nodes) : Int[]
    else
        [l for l ∈ pinned if get(degree, l, 0) == 1]
    end

    for start ∈ starts
        walked = walk_path(pendants, edges, start)

        if isnothing(walked)
            continue
        end

        visited, path_edges = walked

        if !issubset(nodes, Set(visited))
            continue
        end

        groups = orient(visited, path_edges, pendants, pinned)

        if isnothing(groups)
            continue
        end

        # Hadamard products have precedence and need to be at the start
        sorted_groups = Any[]

        for group ∈ groups
            sorted_group = sort_factors(group)

            push!(sorted_groups, sorted_group)
        end

        emitted = [to_binary_operation(Mult(), g) for g ∈ sorted_groups]
        rewritten = to_binary_operation(Mult(), [scalars; emitted])

        if issetequal(get_free_indices(rewritten), target_indices)
            return rewritten
        end
    end

    return nothing
end

function simplify(::Mult, arg1::BinaryOperation{Mult}, arg2::Tensor)
    op = BinaryOperation{Mult}(arg1, arg2)
    target_indices = unique(get_free_indices(op))

    rewritten = graph_rewrite(arg1, arg2, target_indices)

    if !isnothing(rewritten)
        return rewritten
    end

    return op
end

function simplify(::Mult, arg1::BinaryOperation{Mult}, arg2::BinaryOperation{Mult})
    if is_diagm(arg1)
        return invoke(
            simplify,
            Tuple{Mult,BinaryOperation{Mult},Tensor},
            Mult(),
            arg1,
            arg2,
        )
    elseif is_diagm(arg2)
        return invoke(
            simplify,
            Tuple{Mult,BinaryOperation{Mult},Tensor},
            Mult(),
            arg2,
            arg1,
        )
    end

    return invoke(simplify, Tuple{Mult,BinaryOperation{Mult},Tensor}, Mult(), arg1, arg2)
end

function simplify(::Mult, arg1::KrD, arg2::KrD)
    if !can_contract(arg1, arg2)
        return BinaryOperation{Mult}(arg1, arg2)
    end

    common = indices_in_common(arg1, arg2)

    if length(common) != 1
        return BinaryOperation{Mult}(arg1, arg2)
    end

    return Literal(1, only(common))
end

function simplify(::Mult, arg1::Value, arg2::Value)
    return evaluate(
        BinaryOperation{Mult}(evaluate(simplify(arg1)), evaluate(simplify(arg2))),
    )
end

function simplify(::Op, arg1::Value, arg2::Value) where {Op<:AdditiveOperation}
    return evaluate(BinaryOperation{Op}(simplify(evaluate(arg1)), simplify(evaluate(arg2))))
end
