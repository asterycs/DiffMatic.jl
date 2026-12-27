# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

using DiffMatic

using DiffMatic: Variable, KrD, Zero
using DiffMatic: BinaryOperation, UnaryOperation
using DiffMatic: IndexList, Upper, AdditiveOperation
using DiffMatic: get_free_indices

dc = DiffMatic

function can_remap(left::IndexList, right::IndexList)
    lu = unique(left)
    ru = unique(right)

    if length(lu) != length(ru)
        return false
    end

    let
        lu_letters = [i.letter for i ∈ left]
        ru_letters = [i.letter for i ∈ right]

        if length(unique(lu_letters)) != length(unique(ru_letters))
            return false
        end
    end

    index_map = Dict((l => r) for (l, r) ∈ zip(lu, ru))

    left_remap = [index_map[i] for i ∈ left]

    return left_remap == right
end

function equivalent(arg1, arg2)
    if !equiv(arg1, arg2)
        return false
    end

    arg1_free = get_free_indices(arg1)
    arg2_free = get_free_indices(arg2)

    # TODO: This check is incomplete, espec. the second line.
    return length(arg1_free) == length(arg2_free) &&
           count(i -> i isa Upper, arg1_free) == count(i -> i isa Upper, arg2_free)
end

function equiv(arg1::Real, arg2::Real)
    return arg1 == arg2
end

function equiv(left::Variable, right::Variable)
    left_ids, right_ids = dc.get_free_indices.((left, right))

    return left.id == right.id && can_remap(left_ids, right_ids)
end

function equiv(left::KrD, right::KrD)
    return can_remap(left.indices, right.indices)
end

function equiv(left::dc.Literal, right::dc.Literal)
    return left.value == right.value && can_remap(left.indices, right.indices)
end

function equiv(left::dc.Power, right::dc.Power)
    return left.exponent == right.exponent && equiv(left.base, right.base)
end

function equiv(left::Zero, right::Zero)
    return can_remap(dc.get_free_indices(left), dc.get_free_indices(right))
end

function equiv(left::BinaryOperation{T}, right::BinaryOperation{T}) where {T}
    return equiv(left.arg1, right.arg1) && equiv(left.arg2, right.arg2)
end

function additive_terms(t, sign = true)
    t isa BinaryOperation{dc.Add} &&
        return [additive_terms(t.arg1, sign); additive_terms(t.arg2, sign)]
    t isa BinaryOperation{dc.Sub} &&
        return [additive_terms(t.arg1, sign); additive_terms(t.arg2, !sign)]

    return Any[(sign, t)]
end

function match_terms(left, right)
    if isempty(left)
        return isempty(right)
    end

    for i ∈ eachindex(right)
        if first(left)[1] == right[i][1] && equiv(first(left)[2], right[i][2])
            return match_terms(left[2:end], [right[1:(i-1)]; right[(i+1):end]])
        end
    end

    return false
end

function equiv(
    left::BinaryOperation{T1},
    right::BinaryOperation{T2},
) where {T1<:AdditiveOperation,T2<:AdditiveOperation}
    left_terms = additive_terms(left)
    right_terms = additive_terms(right)

    return length(left_terms) == length(right_terms) && match_terms(left_terms, right_terms)
end

function equiv(left::BinaryOperation{dc.Mult}, right::BinaryOperation{dc.Mult})
    return (equiv(left.arg1, right.arg1) && equiv(left.arg2, right.arg2)) ||
           (equiv(left.arg1, right.arg2) && equiv(left.arg2, right.arg1))
end

function equiv(arg1::UnaryOperation{T}, arg2::UnaryOperation{T}) where {T}
    return equiv(arg1.arg, arg2.arg)
end

function equiv(arg1::T1, arg2::T2) where {T1,T2}
    return false
end
