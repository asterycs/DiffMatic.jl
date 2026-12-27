# Copyright 2025, Jimmy Envall and contributors
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

using DiffMatic
using Test

using DiffMatic: Variable, KrD, Zero, Literal
using DiffMatic: evaluate
using DiffMatic: Upper, Lower
using DiffMatic: BinaryOperation, Mult
using DiffMatic: get_free_indices

using LinearAlgebra: diag, diagm

dc = DiffMatic

# Such expression trees cannot be created from standard notation and are not treated
# @testset "simplify fully collapsible Mult * Mult" begin
#     d1 = KrD(Upper(1), Lower(2))
#     d2 = KrD(Upper(2), Lower(3))
#     d3 = KrD(Upper(3), Lower(4))
#     A = Variable("A", Upper(4), Lower(5))

#     op = dc.BinaryOperation{dc.Mult}(
#         dc.BinaryOperation{dc.Mult}(d1, d3),
#         dc.BinaryOperation{dc.Mult}(A, d2),
#     )

#     @test dc.simplify(op) == Variable("A", Upper(1), Lower(5))
# end

@testset "KrD collapsed correctly on element wise multiplications" begin
    x = Variable("x", Upper(1))
    y = Variable("y", Upper(2))
    z = Variable("z", Upper(3))

    e = (y .* z)' * x

    upper = dc.BinaryOperation{dc.Mult}(Variable("y", Upper(1)), Variable("x", Upper(1)))
    lower = dc.BinaryOperation{dc.Mult}(Variable("y", Lower(1)), Variable("x", Lower(1)))

    @test equivalent(dc.simplify(dc.diff(e, Variable("z", Upper(9)))), lower)
    @test equivalent(dc.evaluate(dc.simplify(dc.diff(e, Variable("z", Upper(9)))')), upper) # TODO: Remove the outer evaluate
    @test equivalent(dc.simplify(dc.diff(e', Variable("z", Upper(9)))), lower)
    @test equivalent(dc.evaluate(dc.simplify(dc.diff(e, Variable("z", Upper(9)))')), upper)
end

@testset "KrD collapsed correctly on element wise multiplications (mirrored)" begin
    x = Variable("x", Upper(1))
    y = Variable("y", Upper(2))
    z = Variable("z", Upper(3))

    e = x' * (y .* z)

    upper = dc.BinaryOperation{dc.Mult}(Variable("y", Upper(1)), Variable("x", Upper(1)))
    lower = dc.BinaryOperation{dc.Mult}(Variable("y", Lower(1)), Variable("x", Lower(1)))

    @test equivalent(dc.simplify(dc.diff(e, Variable("z", Upper(9)))), lower)
    @test equivalent(dc.evaluate(dc.simplify(dc.diff(e, Variable("z", Upper(9)))')), upper) # TODO: Remove the outer evaluate
    @test equivalent(dc.simplify(dc.diff(e', Variable("z", Upper(9)))), lower)
    @test equivalent(dc.evaluate(dc.simplify(dc.diff(e, Variable("z", Upper(9)))')), upper)
end

@testset "simplify preserves the free indices" begin
    @matrix A B
    @vector x y

    for e ∈ (
        diag(diagm(x)),
        diag(diagm(A * x)),
        diag(diagm(x' * B' * A * A)),
        diag(diagm(x)) * y',
        diagm(x) * y,
        sum(diag(diagm(A * x))),
        jacobian(diag(diagm(A * x)), x),
        jacobian(diag(diagm(x' * B' * A * A)), x),
        gradient(sum(x .* y), x),
    )
        @test issetequal(get_free_indices(dc.simplify(e)), get_free_indices(e))
    end
end

@testset "a constant vector times KrD is absorbed" begin
    mult(l, r) = BinaryOperation{Mult}(l, r)

    # Example:
    #
    #     A⁷₉ δ₉⁸ 1⁹  ->  A⁷⁸
    #
    # Reachable as diagm(x') * vector(3).
    A = Variable("A", Upper(7), Lower(9))
    d = KrD(Lower(9), Upper(8))

    expected = Variable("A", Upper(7), Upper(8))

    @test dc.simplify(mult(mult(A, d), Literal(1, Upper(9)))) == expected
    @test dc.simplify(mult(mult(d, A), Literal(1, Upper(9)))) == expected

    @test dc.simplify(mult(mult(A, d), Literal(3, Upper(9)))) == mult(3, expected)
    @test dc.simplify(mult(mult(d, A), Literal(3, Upper(9)))) == mult(3, expected)
end

@testset "rename deltas pinned across unary boundaries" begin
    mult(l, r) = BinaryOperation{Mult}(l, r)
    cos(arg) = dc.UnaryOperation{dc.Cos}(arg)
    sin(arg) = dc.UnaryOperation{dc.Sin}(arg)

    function check_rename(term, expected)
        result = dc.rename_unary_deltas(term)
        @test result !== term
        @test equivalent(result, expected)
    end

    @testset "basic rename" begin
        # cos(x₅δ₅⁸)y⁵ → cos(x⁸)y⁸
        x = Variable("x", Lower(5))
        d = KrD(Lower(5), Upper(8))
        y = Variable("y", Upper(5))
        term = mult(cos(mult(x, d)), y)
        expected = mult(cos(Variable("x", Upper(8))), Variable("y", Upper(8)))
        check_rename(term, expected)
    end

    @testset "carriers outside the unary" begin
        # cos(A₅₇x⁷δ₅⁸)y⁵a₅ → cos(A⁸₇x⁷)y⁸a⁸
        A = Variable("A", Lower(5), Lower(7))
        x = Variable("x", Upper(7))
        d = KrD(Lower(5), Upper(8))
        y = Variable("y", Upper(5))
        a = Variable("a", Lower(5))
        term = mult(mult(cos(mult(mult(A, x), d)), y), a)
        expected = mult(
            mult(
                cos(mult(Variable("A", Upper(8), Lower(7)), Variable("x", Upper(7)))),
                Variable("y", Upper(8)),
            ),
            Variable("a", Upper(8)),
        )
        check_rename(term, expected)
    end

    @testset "tied composite is not a collision" begin
        # cos(x₉w₉δ₉⁸)y⁹ → cos(x⁸w⁸)y⁸
        x = Variable("x", Lower(9))
        w = Variable("w", Lower(9))
        d = KrD(Lower(9), Upper(8))
        y = Variable("y", Upper(9))
        term = mult(cos(mult(mult(x, w), d)), y)
        expected = mult(
            cos(mult(Variable("x", Upper(8)), Variable("w", Upper(8)))),
            Variable("y", Upper(8)),
        )
        check_rename(term, expected)
    end

    @testset "mixed variances and internal contractions" begin
        # cos(A₅⁷x₇δ⁵₈)y⁵A₅⁶ → cos(A₈⁷x₇)y₈A₈⁶
        A = Variable("A", Lower(5), Upper(7))
        x = Variable("x", Lower(7))
        d = KrD(Upper(5), Lower(8))
        y = Variable("y", Upper(5))
        outer_A = Variable("A", Lower(5), Upper(6))
        term = mult(mult(cos(mult(mult(A, x), d)), y), outer_A)
        expected = mult(
            mult(
                cos(mult(Variable("A", Lower(8), Upper(7)), Variable("x", Lower(7)))),
                Variable("y", Lower(8)),
            ),
            Variable("A", Lower(8), Upper(6)),
        )
        check_rename(term, expected)
    end

    @testset "reversed delta index order" begin
        # cos(x₅δ⁸₅)y⁵ → cos(x⁸)y⁸
        x = Variable("x", Lower(5))
        d = KrD(Upper(8), Lower(5))
        y = Variable("y", Upper(5))
        term = mult(cos(mult(x, d)), y)
        expected = mult(cos(Variable("x", Upper(8))), Variable("y", Upper(8)))
        check_rename(term, expected)
    end

    @testset "no carriers outside the unary" begin
        # cos(A₅⁷x₇δ⁵₈)1 → cos(A₈⁷x₇)1
        A = Variable("A", Lower(5), Upper(7))
        x = Variable("x", Lower(7))
        d = KrD(Upper(5), Lower(8))
        term = mult(cos(mult(mult(A, x), d)), 1)
        expected =
            mult(cos(mult(Variable("A", Lower(8), Upper(7)), Variable("x", Lower(7)))), 1)
        check_rename(term, expected)
    end

    @testset "other unary operations" begin
        # sin(x₅δ₅⁸)y⁵ → sin(x⁸)y⁸
        x = Variable("x", Lower(5))
        d = KrD(Lower(5), Upper(8))
        y = Variable("y", Upper(5))
        term = mult(sin(mult(x, d)), y)
        expected = mult(sin(Variable("x", Upper(8))), Variable("y", Upper(8)))
        check_rename(term, expected)
    end

    @testset "earlier unary without a delta" begin
        # sin(z₆)cos(x₅δ₅⁸)y⁵ → sin(z₆)cos(x⁸)y⁸
        z = Variable("z", Lower(6))
        x = Variable("x", Lower(5))
        d = KrD(Lower(5), Upper(8))
        y = Variable("y", Upper(5))
        term = mult(mult(sin(z), cos(mult(x, d))), y)
        expected = mult(mult(sin(z), cos(Variable("x", Upper(8)))), Variable("y", Upper(8)))
        check_rename(term, expected)
    end

    @testset "earlier rejected delta" begin
        # cos(δ₁²x₅δ₅⁸)y⁵ → cos(δ₁²x⁸)y⁸
        d0 = KrD(Lower(1), Upper(2))
        x = Variable("x", Lower(5))
        d = KrD(Lower(5), Upper(8))
        y = Variable("y", Upper(5))
        term = mult(cos(mult(mult(d0, x), d)), y)
        expected = mult(cos(mult(d0, Variable("x", Upper(8)))), Variable("y", Upper(8)))
        check_rename(term, expected)
    end

    @testset "multiple unary operations" begin
        # cos(x₅δ₅⁸)sin(z₅)y⁵ → cos(x⁸)sin(z⁸)y⁸
        x = Variable("x", Lower(5))
        d = KrD(Lower(5), Upper(8))
        z = Variable("z", Lower(5))
        y = Variable("y", Upper(5))
        term = mult(mult(cos(mult(x, d)), sin(z)), y)
        expected = mult(
            mult(cos(Variable("x", Upper(8))), sin(Variable("z", Upper(8)))),
            Variable("y", Upper(8)),
        )
        check_rename(term, expected)
    end
end

@testset "rename_unary_deltas rejection cases" begin
    mult(l, r) = BinaryOperation{Mult}(l, r)
    cos(arg) = dc.UnaryOperation{dc.Cos}(arg)

    @testset "both delta letters are free" begin
        # cos(x₅δ₅⁸)1
        x = Variable("x", Lower(5))
        d = KrD(Lower(5), Upper(8))
        term = mult(cos(mult(x, d)), 1)
        @test dc.rename_unary_deltas(term) === term
    end

    @testset "neither delta letter is free" begin
        # cos(x₅δ₅⁸)y⁵z₈
        x = Variable("x", Lower(5))
        d = KrD(Lower(5), Upper(8))
        y = Variable("y", Upper(5))
        z = Variable("z", Lower(8))
        term = mult(mult(cos(mult(x, d)), y), z)
        @test dc.rename_unary_deltas(term) === term
    end

    @testset "pinned letter occurs outside the delta" begin
        # cos(x₅δ₅⁸)y⁵w⁸
        x = Variable("x", Lower(5))
        d = KrD(Lower(5), Upper(8))
        y = Variable("y", Upper(5))
        w = Variable("w", Upper(8))
        term = mult(mult(cos(mult(x, d)), y), w)
        @test dc.rename_unary_deltas(term) === term
    end

    @testset "another delta touches the bound letter" begin
        # cos(x₅δ₅⁸δ₅⁶)y⁵
        x = Variable("x", Lower(5))
        d = KrD(Lower(5), Upper(8))
        d2 = KrD(Lower(5), Upper(6))
        y = Variable("y", Upper(5))
        term = mult(cos(mult(mult(x, d), d2)), y)
        @test dc.rename_unary_deltas(term) === term
    end

    @testset "a leaf carries the bound letter twice" begin
        # cos(A₅⁵δ₅⁸)y⁵
        A = Variable("A", Lower(5), Upper(5))
        d = KrD(Lower(5), Upper(8))
        y = Variable("y", Upper(5))
        term = mult(cos(mult(A, d)), y)
        @test dc.rename_unary_deltas(term) === term
    end

    @testset "the unary argument contains only the delta" begin
        # cos(δ₅⁸)y⁵
        d = KrD(Lower(5), Upper(8))
        y = Variable("y", Upper(5))
        term = mult(cos(d), y)
        @test dc.rename_unary_deltas(term) === term
    end

    @testset "no unary delta matches" begin
        # x₅y⁵
        x = Variable("x", Lower(5))
        y = Variable("y", Upper(5))
        term = mult(x, y)
        @test dc.rename_unary_deltas(term) === term
    end
end
