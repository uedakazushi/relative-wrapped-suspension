"""conic-lifts v0.1, 2026-12-23. Run with Python 3 and SymPy."""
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
