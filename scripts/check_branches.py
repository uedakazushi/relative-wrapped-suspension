"""Relative wrapped suspension, Part III, v0.11, 2026-12-24. Run with Python 3 and SymPy."""
from fractions import Fraction as Q
from itertools import combinations, combinations_with_replacement, product
from math import comb, prod
from sympy import Matrix, Poly, Symbol, eye, zeros, symbols, simplify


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


def defect(n, r):
    return max(n, 0)+max(r, 0)-max(n+r, 0)


def section_at_zero(slopes, shifts, pi):
    """Vertical slice of the lifted triangle using rational arithmetic."""
    cuts = [a*a+2*j*pi for a, j in zip(slopes, shifts)]
    # The three sides on the vertical axis have values cuts[i].  Use
    # the opposite vertices to select a half-line for each side.
    lo, hi = [], []
    for i in range(3):
        j, k = (i+1) % 3, (i+2) % 3
        x = (cuts[k]-cuts[j])/(slopes[j]-slopes[k])
        side = (slopes[j]-slopes[i])*x+cuts[j]-cuts[i]
        assert side != 0
        (lo if side > 0 else hi).append(i)
    return cuts, lo, hi


def check_triangles():
    count = 0
    for slopes in combinations([Q(1, 2**i) for i in range(6)], 3):
        for n, r in product(range(-6, 7), repeat=2):
            shifts = (0, n, n+r)
            signatures = []
            # Every side test is affine in pi, so matching strict signs
            # at these classical bounds certify the signs at pi itself.
            for pi in (Q(333, 106), Q(355, 113)):
                cuts, lo, hi = section_at_zero(slopes, shifts, pi)
                assert lo and hi
                signs = []
                for c in cuts:
                    j = int((c+pi)//(2*pi))
                    assert (2*j-1)*pi < c < (2*j+1)*pi
                    signs.append(j)
                signatures.append((lo, hi, signs))
            assert signatures[0] == signatures[1]
            num = max(0, min(signs[i] for i in hi)-max(signs[i] for i in lo))
            assert num == defect(n, r)
            count += 1
    return count


def compose_shifts(left, right, extra):
    # Record the decrease in output winding, with both exponents retained.
    coeffs = {}
    for (a, b), mult in left.items():
        for (c, d), other in right.items():
            for q in range(extra+1):
                key = a+c+extra-q, b+d+q
                coeffs[key] = coeffs.get(key, 0)+mult*other*comb(extra, q)
    return coeffs


def check_associativity():
    one = {(0, 0): 1}
    count = 0
    for n, r, t in product(range(-9, 10), repeat=3):
        first = compose_shifts(one, one, defect(n, r))
        last = compose_shifts(one, one, defect(r, t))
        lhs = compose_shifts(first, one, defect(n+r, t))
        rhs = compose_shifts(one, last, defect(n, r+t))
        assert lhs == rhs
        count += 1
    assert compose_shifts(one, one, defect(2, -2)) == {
        (2, 0): 1, (1, 1): 2, (0, 2): 1}
    return count


def check_legendre():
    # Partial Legendre transform. A,C,D are G_tt, G_tm, G_mm.
    A, C, D = symbols("A C D", nonzero=True)
    actions = Matrix([[A, C], [0, 1]])
    velocities = Matrix([[1, 0], [-C, -D]])
    hessian = velocities * actions.inv()
    assert hessian == hessian.T and simplify(hessian.det() + D/A) == 0
    # mu -> -mu and p -> p+mu, with G(t,-mu) = G(t,mu)+t*mu.
    shear = Matrix([[1, 1], [0, -1]])
    other = hessian.subs(C, -C-1)
    assert (shear.T * other * shear - hessian).applyfunc(simplify) == zeros(2)


def check_two_windings():
    # Compare the support condition with the possible Laurent exponents.
    count = 0
    for p, q, d in product(range(-12, 13), repeat=3):
        if not d:
            continue
        possible = {0, d} == {p+q, p+q-1}
        assert possible == ((d == 1 and p+q == 1) or
                            (d == -1 and p+q == 0))
        if possible:
            assert {-d*(p+q), 1-d*(p+q)} == {0, -d}
            count += 1
    # Branch exchange sends v-winding k to n_+-k and q to m-q.
    trials = 0
    for n, r, k, h in product(range(-7, 8), repeat=4):
        m = defect(n, r)
        for q in range(m+1):
            exchanged = max(n+r, 0)-(k+h-q)
            assert exchanged == max(n, 0)-k+max(r, 0)-h-(m-q)
            assert comb(m, q) == comb(m, m-q)
            trials += 1
    return count, trials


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
    print(check_triangles(), "lifted triangles: exact vertical slices OK")
    print(check_associativity(), "winding triples: two-variable associativity OK")
    check_legendre()
    normalizations, exchanges = check_two_windings()
    print("Partial Legendre Hessian and branch shear OK")
    print(normalizations, "normalizations and", exchanges, "branch exchanges OK")
