# Copyright 2025, Jimmy Envall and contributors
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

using LinearAlgebra: tr, diag, diagm, norm, I

@testset "test gradient in standard notation" begin
    @scalar a b
    @vector x y c
    @matrix A B C

    @test to_std(gradient(x' * x, x)) == "2x"
    @test to_std(gradient(tr(x * x'), x)) == "2x"
    @test to_std(gradient((y .* c)' * x, x)) == "c ⊙ y"
    @test to_std(gradient((x .* c)' * x, x)) == "2(x ⊙ c)"
    @test to_std(gradient((x + y)' * x, x)) == "2x + y"
    @test to_std(gradient((x - y)' * x, x)) == "2x - y"
    @test to_std(gradient(sin(tr(x * x')), x)) == "2cos(xᵀx)x"
    @test to_std(gradient(cos(tr(x * x')), x)) == "(-2)sin(xᵀx)x"
    @test to_std(gradient(tr(A), x)) == "vec(0)"
    @test to_std(gradient(abs(x' * x), x)) == "2sgn(xᵀx)x"
    @test to_std(gradient(x' * B' * A * A * x, x)) == "AᵀAᵀBx + BᵀAAx"
    @test to_std(gradient((A' * B * x)' * A * x, x)) == "AᵀAᵀBx + BᵀAAx"
    @test to_std(gradient(a * sin.(y)' * x, x)) == "asin(y)"
    @test to_std(gradient(a * sin.(x)' * y, x)) == "aIᵀ(cos(x) ⊙ y)"
    @test to_std(gradient(sin.(y)' * x * a, x)) == "asin(y)"
    @test to_std(gradient(sin.(x)' * y * a, x)) == "aIᵀ(cos(x) ⊙ y)"
    @test to_std(gradient(x' * sin.(y) * a, x)) == "asin(y)"
    @test to_std(gradient(y' * sin.(x) * a, x)) == "aIᵀ(cos(x) ⊙ y)"
    @test to_std(gradient(sin.(x .* y)' * x, x)) == "y ⊙ x ⊙ cos(x ⊙ y) + sin(x ⊙ y)"
    @test to_std(gradient(sum(x), x)) == "vec(1)"
    @test to_std(gradient(2 * sum(x), x)) == "2vec(1)"
    @test to_std(gradient(sum(2 * x), x)) == "2vec(1)"
    @test to_std(gradient(2 * sum(sin.(x)), x)) == "2Iᵀ(cos(x) ⊙ vec(1))"
    @test to_std(gradient(sum(2 * sin.(x)), x)) == "2Iᵀ(cos(x) ⊙ vec(1))"
    @test to_std(gradient(diag(A)'*x, x)) == "diag(A)"
    @test to_std(gradient(2 * sum(cos.(A * x + y)), x)) == "(-2)Aᵀ(sin(Ax + y) ⊙ vec(1))"
    @test to_std(gradient(sum(2 * cos.(A * x + y)), x)) == "(-2)Aᵀ(sin(Ax + y) ⊙ vec(1))"
    @test to_std(gradient(sum(x .^ 2), x)) == "2Iᵀ(x ⊙ vec(1))"
    @test to_std(gradient(sum(x .^ 3), x)) == "3Iᵀ(x² ⊙ vec(1))"
    @test to_std(gradient(sum(x)^2, x)) == "2sum(xᵀ)vec(1)"
    @test to_std(gradient(sum(x .^ 2)^2, x)) == "2sum(xᵀ²)2x"
    @test to_std(gradient(sum((x + y) .^ 2), x)) == "2x + 2y"
    @test to_std(gradient(sum((x .* y) .^ 2), x)) == "2Iᵀ(y ⊙ y ⊙ x ⊙ vec(1))" # TODO: Fold the y:s
    @test to_std(gradient(sum((A * x - y) .^ 2), x)) == "2AᵀAx - 2Aᵀy" # TODO: Would be less work to factor out At
    @test to_std(gradient(log.(x)'*x, x)) == "vec(1) + log(x)"
    @test to_std(gradient(log.(x)'*log.(x), x)) == "2(log(x) ⊘ x)"
    @test to_std(gradient((x' * A * x) ^ (-2), x)) == "(-2)(xᵀAᵀx)⁻³Aᵀx + (-2)(xᵀAᵀx)⁻³Ax"
    @test to_std(gradient((x' * A * x) ^ 2, x)) == "2xᵀAxAᵀx + 2xᵀAxAx"
    @test to_std(gradient(((A .* B) * C * x)' * x, x)) == "(A ⊙ B)Cx + Cᵀ(Aᵀ ⊙ Bᵀ)x"
    @test to_std(gradient(((A .* (B .* C)) * C * x)' * x, x)) ==
          "(B ⊙ C ⊙ A)Cx + Cᵀ(Bᵀ ⊙ Cᵀ ⊙ Aᵀ)x"
    @test to_std(gradient(sum((A .* B) * C * x), x)) == "Cᵀ(Aᵀ ⊙ Bᵀ)vec(1)"
    @test to_std(gradient((x .^ 2 .* y)' * c, x)) == "2Iᵀ(x ⊙ y ⊙ c)"
    @test to_std(gradient(norm(A * x, 2), x)) == "21/2sum((xᵀAᵀ)²)⁻¹⸍²Aᵀ(vec(1) ⊙ Ax)" # TODO: Collapse the leading fraction
    @test to_std(gradient(log.(A*x)' * x, x)) == "Aᵀ(x ⊘ (Ax)) + log(Ax)"
    @test to_std(gradient(x' * sin.(A * x), x)) == "Aᵀ(x ⊙ cos(Ax)) + sin(Ax)"
    @test_broken to_std(gradient(tr(diagm(x) * A * diagm(y) * B), x)) isa String
end

@testset "test Jacobian in standard notation" begin
    @matrix A B C
    @vector x y

    @test to_std(jacobian(A * x, x)) == "A"
    @test to_std(jacobian(A' * x, x)) == "Aᵀ"
    @test to_std(jacobian((A .* B) * log.(A * x), x)) == "(A ⊙ B)diagm(vec(1) ⊘ (Ax))A"
    @test to_std(jacobian(abs.(x), x)) == "diagm(sgn(x))I"
    @test to_std(jacobian(log.(x), x)) == "diagm(vec(1) ⊘ x)I"
    @test to_std(jacobian(diagm(A*x)*x, x)) == "diagm(Ax)I + diagm(x)A"
    @test to_std(jacobian(sin.(A * x + y), x)) == "diagm(cos(Ax + y))A"
    @test to_std(jacobian(diag(diagm(x' * B' * A * A)), x)) == "Iᵀdiagm(vec(1))AᵀAᵀB"
    @test to_std(jacobian(((A .* B) * C * x)' * x * x, x)) ==
          "xᵀCᵀ(Aᵀ ⊙ Bᵀ)xI + xxᵀCᵀ(Aᵀ ⊙ Bᵀ) + xxᵀ(A ⊙ B)C"
end

@testset "test diagonal expressions in standard notation" begin
    @matrix A B
    @vector x y z

    # The Kronecker delta that 'diagm' introduces is removed by
    # the vector of ones that 'diag' contracts against it, and that ones vector is then
    # tied element-wise to the remainder, where it contributes nothing.
    @test to_std(diag(diagm(x))) == "Ivec(1) ⊙ x"
    @test to_std(diag(diagm(A * x))) == "Ivec(1) ⊙ Ax"
    @test to_std(diag(diagm(diag(diagm(x))))) == "Ivec(1) ⊙ x"
    @test to_std(diag(A)' * x) == "sum(xᵀdiagm(diag(A)))" # TODO: Make simpler
    @test_broken to_std(sum(diag(A))) == "tr(A)"
    @test to_std(jacobian(diag(diagm(A * x)), x)) == "A"

    # Here KrD sits further inside the tree.
    @test to_std(diag(diagm(x)) * y') == "xyᵀ"
    @test to_std(y * diag(diagm(x))') == "yxᵀ"
    @test to_std(diag(diagm(x))' * y) == "xᵀy"
    @test to_std(A * diag(diagm(x))) == "Ax"
    @test to_std(diag(diagm(x)) .* y) == "y ⊙ x"
    @test to_std((diag(diagm(x)) .* y)' * z) == "(xᵀ ⊙ yᵀ)z"
    @test to_std(sum(diag(diagm(A * x)))) == "vec(1)ᵀAx"

    # Check that constants survive.
    @test to_std(diagm(x') * vector(1)) == "Iᵀ(x ⊙ vec(1))"
    @test to_std(diagm(x') * vector(3)) == "Iᵀ(x ⊙ vec(3))"

    @test_broken to_std(jacobian(diag(A * diagm(x)), x)) == "(A ⊙ I)diagm(vec(1))I"
    @test to_std(diag(A * B)) == "diag(AB)"
end

@testset "test broadcast addition and subtraction with a constant in standard notation" begin
    @matrix A
    @vector x

    for op ∈ (+, -)
        @test to_std(op.(x, 1)) == "x $(op) vec(1)"
        @test to_std(op.(1, x)) == "vec(1) $(op) x"
        @test to_std(op.(A, 1)) == "A $(op) mat(1)"
        @test to_std(op.(2, A)) == "mat(2) $(op) A"
        @test to_std(op.(x, -1)) == "x $(op) vec((-1))"
        @test to_std(op.(x' * x, 1)) == "xᵀx $(op) 1"
        @test to_std(gradient(sum(op.(x, 1)), x)) == "vec(1)"
    end
end

@testset "test trace expressions in standard notation" begin
    @matrix A B

    @test to_std(tr(A)) == "tr(A)"
    @test to_std(tr(A * B)) == "tr(AB)"
    @test to_std(tr(A .* B)) == "tr(A ⊙ B)" # TODO: More efficient would be diag(A)' * diag(B)
    @test to_std(tr(tr(A) * B)) == "tr(A)tr(B)"
    @test to_std(tr(A) * B) == "tr(A)B"
    @test to_std(tr(A) * tr(B)) == "tr(A)tr(B)"
end

@testset "matrix sum" begin
    @matrix A B

    @test to_std(sum(A)) == "sum(vec(1)ᵀA)"
    @test to_std(sum(A .* B)) == "sum(vec(1)ᵀ(A ⊙ B))"
end

@testset "matrix sums in derivatives" begin
    @matrix A B
    @vector x y w

    @test to_std(derivative(sum(A), A)) == "vec(1)vec(1)ᵀ"
    @test to_std(derivative(sum(A * B), A)) == "Bvec(1)vec(1)ᵀ"
    @test to_std(gradient(sum(A .* diagm(x)), x)) == "Iᵀ(vec(1) ⊙ diag(A))"
    @test to_std(gradient(sum(A * diagm(x) * B), x)) == "Iᵀ(Bvec(1) ⊙ Aᵀvec(1))"
    @test to_std(hessian(sum(diagm(x) * A * diagm(x)), x)) == "Aᵀ + A"
    @test to_std(jacobian(sum(A * diagm(x) * B) * x, x)) ==
          "vec(1)ᵀA(Bvec(1) ⊙ x)I + x(vec(1)ᵀA ⊙ vec(1)ᵀBᵀ)"
    @test to_std(gradient(sum(y * w'), w)) == "sum(yᵀ)vec(1)"
end

@testset "test a contracted vector of ones is not dropped" begin
    @matrix A
    @vector x

    @test to_std(sum(x)) == "sum(x)"
    @test to_std(sum(A * x)) == "vec(1)ᵀAx"
    @test to_std(gradient(sum(x), x)) == "vec(1)"
    @test to_std(gradient(sum(A * x), x)) == "Aᵀvec(1)"
end

@testset "test exp in standard notation" begin
    @matrix A
    @vector x y

    @test to_std(exp.(A * x)) == "exp(Ax)"
    @test to_std(exp(x' * x)) == "exp(xᵀx)"
    @test to_std(sum(exp.(A * x))) == "sum(exp(Ax))"

    @test to_std(gradient(sum(exp.(A * x)), x)) == "Aᵀ(exp(Ax) ⊙ vec(1))"
    @test to_std(gradient(exp(x' * x), x)) == "2exp(xᵀx)x"
    @test to_std(gradient(y' * exp.(A * x), x)) == "Aᵀ(exp(Ax) ⊙ y)"
    @test to_std(jacobian(exp.(A * x), x)) == "diagm(exp(Ax))A"
    @test to_std(hessian(sum(exp.(A * x)), x)) == "Aᵀdiagm(vec(1) ⊙ exp(Ax))A"
end

@testset "test elementwise multiplication in standard notation" begin
    @matrix A B
    @vector x

    # Matched variance
    @test to_std(A .* B) == "A ⊙ B"
    @test to_std(A .* A) == "A ⊙ A"
    @test to_std(A' .* B') == "Aᵀ ⊙ Bᵀ"

    # Mixed variance
    @test to_std(A .* B') == "A ⊙ Bᵀ"
    @test to_std(A' .* B) == "Aᵀ ⊙ B"
    @test to_std(A .* A') == "A ⊙ Aᵀ"
    @test to_std(A' .* A) == "Aᵀ ⊙ A"

    # Composed expressions
    @test to_std((A .* A') * x) == "(A ⊙ Aᵀ)x"
    @test to_std((A .* B') * x) == "(A ⊙ Bᵀ)x"
    @test to_std(x' * (A .* A') * x) == "xᵀ(A ⊙ Aᵀ)x"
    @test to_std(jacobian((A .* A') * x, x)) == "A ⊙ Aᵀ"
    @test to_std(jacobian((A .* B') * x, x)) == "A ⊙ Bᵀ"
    @test to_std(gradient(x' * (A .* A') * x, x)) == "(Aᵀ ⊙ A)x + (A ⊙ Aᵀ)x"
    @test to_std(gradient(x' * (A .* B') * x, x)) == "(Aᵀ ⊙ B)x + (A ⊙ Bᵀ)x"
    @test to_std(gradient(sum((A .* A') * x), x)) == "(Aᵀ ⊙ A)vec(1)"
end

@testset "test derivative in standard notation" begin
    @matrix A B C X
    @vector x y z

    @test to_std(derivative(diag(A)'*x, A)) == "Iᵀdiagm(vec(1))Iᵀdiagm(x)I"
    @test to_std(derivative(tr(A), A)) == "I"
    @test to_std(derivative(sum(-y .* (X*z)), X)) == "(-1)zyᵀ"
    @test to_std(derivative(sum((A .* B) * C * x), x)) == "vec(1)ᵀ(A ⊙ B)C"
end

@testset "test Hessian in standard notation" begin
    @matrix A B
    @vector x

    @test to_std(hessian(x' * A * x, x)) == "Aᵀ + A"
    @test to_std(hessian(2 * x' * A * x, x)) == "2Aᵀ + 2A"
    @test to_std(hessian(2 * x' * x, x)) == "4I"
    @test to_std(hessian(sin(cos(x' * A * B' * x)), x)) ==
          "(-1)cos(cos(xᵀBAᵀx))sin(xᵀBAᵀx)BAᵀ + cos(cos(xᵀBAᵀx))(-1)BAᵀxcos(xᵀBAᵀx)xᵀABᵀ + cos(cos(xᵀBAᵀx))(-1)BAᵀxcos(xᵀBAᵀx)xᵀBAᵀ + (-1)sin(xᵀBAᵀx)BAᵀxsin(cos(xᵀBAᵀx))sin(xᵀBAᵀx)xᵀABᵀ + (-1)sin(xᵀBAᵀx)BAᵀxsin(cos(xᵀBAᵀx))sin(xᵀBAᵀx)xᵀBAᵀ + (-1)cos(cos(xᵀBAᵀx))sin(xᵀBAᵀx)ABᵀ + cos(cos(xᵀBAᵀx))(-1)ABᵀxcos(xᵀBAᵀx)xᵀABᵀ + cos(cos(xᵀBAᵀx))(-1)ABᵀxcos(xᵀBAᵀx)xᵀBAᵀ + (-1)sin(xᵀBAᵀx)ABᵀxsin(cos(xᵀBAᵀx))sin(xᵀBAᵀx)xᵀABᵀ + (-1)sin(xᵀBAᵀx)ABᵀxsin(cos(xᵀBAᵀx))sin(xᵀBAᵀx)xᵀBAᵀ"
    @test to_std(hessian(x' * sin.(A * x), x)) ==
          "diagm(cos(Ax))A + Aᵀdiagm(cos(Ax)) + (-1)Aᵀdiagm(sin(Ax) ⊙ x)A"
    @test to_std(hessian(tr(A), x)) == "mat(0)ᵀ" # TODO: Drop the transpose

    # These reach an order-3 intermediate.
    @test to_std(hessian((A * x)' * sin.(B * x), x)) ==
          "Aᵀdiagm(cos(Bx))B + (-1)Bᵀdiagm(Ax ⊙ sin(Bx))B + Bᵀdiagm(cos(Bx))A"
    @test to_std(hessian((A * x)' * sin.(A * x), x)) ==
          "Aᵀdiagm(cos(Ax))A + (-1)Aᵀdiagm(Ax ⊙ sin(Ax))A + Aᵀdiagm(cos(Ax))A"
end

@testset "test graph rewriting of products" begin
    @matrix A B C
    @vector x y

    # One node, one pendant, two edges to the boundary.
    @test to_std(hessian(y' * sin.(A * x), x)) == "Aᵀdiagm(sin(Ax) ⊙ y)(-1)A"

    # One node, two pendants.
    @test to_std(hessian(sin.(A * x)' * cos.(B * x), x)) ==
          "(-1)Bᵀdiagm(cos(Bx) ⊙ sin(Ax))B + (-1)Bᵀdiagm(sin(Bx) ⊙ cos(Ax))A + (-1)Aᵀdiagm(sin(Ax) ⊙ cos(Bx))A + (-1)Aᵀdiagm(sin(Bx) ⊙ cos(Ax))B"

    # Now with a sum rather than an inner product.
    @test to_std(hessian(sum(sin.(A * x) .* cos.(B * x)), x)) ==
          "(-1)Bᵀdiagm(sin(Ax) ⊙ cos(Bx))B + (-1)Bᵀdiagm(cos(Ax) ⊙ sin(Bx))A + (-1)Aᵀdiagm(cos(Bx) ⊙ sin(Ax))A + (-1)Aᵀdiagm(cos(Ax) ⊙ sin(Bx))B"

    # One node with three pendants.
    @test to_std(hessian((x .* y)' * sin.(A * x), x)) ==
          "Iᵀdiagm(y ⊙ cos(Ax))A + (-1)Aᵀdiagm(x ⊙ y ⊙ sin(Ax))A + Aᵀdiagm(y ⊙ cos(Ax))"

    # Two nodes joined by an edge, so two 'diagm's in the same term, and a term that collapses into a pendant of its neighbour.
    @test to_std(hessian(sin.(A * x)' * B * cos.(C * x), x)) ==
          "(-1)Cᵀdiagm(sin(Cx))Bᵀdiagm(cos(Ax))A + (-1)Cᵀdiagm(Bᵀsin(Ax) ⊙ cos(Cx))C + (-1)Aᵀdiagm(Bcos(Cx) ⊙ sin(Ax))A + Aᵀdiagm(cos(Ax))Bdiagm(sin(Cx))(-1)C"

end

@testset "standard-notation rendering of reciprocals and transposes" begin
    @matrix A B
    @vector x y

    @test to_std((x .^ -1) .* y) == "y ⊘ x"
    @test to_std(y ./ x) == "y ⊘ x"
    @test to_std(1 ./ x') == "vec(1)ᵀ ⊘ xᵀ"
    @test to_std(sum((x') .^ -1)) == "sum(vec(1)ᵀ ⊘ xᵀ)"
    @test to_std((A .* B)' * x) == "(Aᵀ ⊙ Bᵀ)x"
    @test to_std(x - x) == "vec(0)"
end

@testset "Kronecker-delta products via diagm/diag" begin
    @matrix A
    @vector x y

    @test to_std(diag(diagm(x) * diagm(y))) == "I(y ⊙ Ivec(1)) ⊙ x"
    @test to_std(diag(diagm(x') * diagm(y))) == "Iᵀ(y ⊙ x ⊙ Ivec(1))"
    @test to_std(diagm(x) * diagm(y) * vector(1)) == "I(y ⊙ Ivec(1)) ⊙ x"
    @test to_std(vector(1)' * diagm(x)) == "xᵀI"
    @test to_std(diagm(x') * vector(1)) == "Iᵀ(x ⊙ vec(1))"
    @test to_std(A .* I) == "diagm(diag(A))"
end
