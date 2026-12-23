"""Relative wrapped suspension, Part III, v0.9, 2026-12-23. Run with Python 3 and SymPy."""
from itertools import combinations_with_replacement, product
from math import comb, prod
from sympy import Matrix, Poly, Symbol, eye, zeros


def norm_coefficients(roots):
    """Represent multiplication by A+sB in the power basis, without root weights."""
    z = Symbol("z")
    m = len(roots)
    g = Poly(prod(z-x for x in roots), z)
    c = zeros(m)
    for j in range(m-1):
        c[j+1, j] = 1
    for i in range(m):
        c[i, m-1] = -g.nth(i)
    a = c*c + c + 3*eye(m)
    b = c**3 - 2*c + eye(m)
    # Evaluate at m+1 integers, enough to compare degree at most m.
    return [int((a+s*b).det()) for s in range(m+1)]


def check(roots):
    points = sorted(set(roots))
    multiplicities = [roots.count(x) for x in points]
    m = len(roots)
    count, weighted = [0]*(m+1), [0]*(m+1)
    for qs in product(*(range(e+1) for e in multiplicities)):
        q = sum(qs)
        local = prod(comb(e, j) for e, j in zip(multiplicities, qs))
        count[q] += local
        weighted[q] += local*prod((x*x+x+3)**(e-j) * (x**3-2*x+1)**j
                                  for x, e, j in zip(points, multiplicities, qs))
    assert count == [comb(m, q) for q in range(m+1)]
    assert sum(c*(-1)**q for q, c in enumerate(count)) == 0
    assert norm_coefficients(roots) == [
        sum(c*s**q for q, c in enumerate(weighted)) for s in range(m+1)]


def check_gluing():
    """Contract two internal edges, one adjacent to a zero-input vertex."""
    count = 0
    for ma, mb, mc in product(range(5), repeat=3):
        total = ma+mb+mc
        for ja, jb in product((-2, 1), repeat=2):
            by_output = {}
            for qa, qb, qc in product(range(ma+1), range(mb+1), range(mc+1)):
                jc_out = -qc
                jb_out = jb+jc_out-qb
                ja_out = ja+jb_out-qa
                weight = comb(ma, qa)*comb(mb, qb)*comb(mc, qc)
                by_output[ja_out] = by_output.get(ja_out, 0)+weight
            assert by_output == {ja+jb-q: comb(total, q) for q in range(total+1)}
            count += 1
    return count


def check_node():
    """Verify the polynomial matrix identities and the chosen Tor generator."""
    x, y, b, z = map(Symbol, ("x", "y", "b", "z"))
    d1 = Matrix([[x, z]])
    d2 = Matrix([[y, -z], [-b, x]])
    d3 = Matrix([[x, z], [b, y]])
    relation = x*y-b*z
    assert d1*d2 == Matrix([[relation, 0]])
    assert d2*d3 == d3*d2 == relation*eye(2)
    ex, ez = eye(2).columnspace()
    assert y*ex-d2.subs(z, 0)*ex == b*ez
    assert d2.subs(z, 0)*ez == x*ez
    delta1, delta2 = (d.T.subs({x: 0, z: 0}) for d in (d2, d3))
    gen = Matrix([b, y])
    assert delta1*gen == zeros(2, 1) and delta2*ez == gen
    assert gen.subs(b, 0) == y*ez and delta1.subs(b, 0)*ez == zeros(2, 1)
    assert delta1*ez == -b*ex and delta2*ex == zeros(2, 1)


if __name__ == "__main__":
    total = 0
    for m in range(1, 8):
        for roots in combinations_with_replacement((-2, 0, 1), m):
            check(roots)
            total += 1
    # Local algebra of the mixed assignment of z^2.
    eps = Matrix([[0, 0], [1, 0]])
    assert eps**2 == zeros(2)
    assert ((3*eye(2)+eps)*(eye(2)+2*eps)).trace() == 6
    print(total, "root multisets: local degrees, trace/norm and s=-1 OK")
    print(check_gluing(), "labelled three-vertex trees: coefficients OK")
    check_node()
    print("node: matrix factorization, connecting class and specialization identities OK")
