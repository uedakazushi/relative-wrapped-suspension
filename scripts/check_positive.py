"""Positive filtration of the thimble model, v0.8, 2026-12-23.

Read a letter (e,k) as s(w^e y^k). Keep the actual Koszul insertion signs.
The path starts at an arbitrary vertex. The degree changes at the seam are even.
"""
from collections import Counter
from itertools import product


def sign(k):
    return -1 if k % 2 else 1


def test_square():
    # Endpoint contributions of the restricted bar differential.
    for n, D, q in product(range(2, 11), range(1, 9), range(7)):
        for e in (0, 1):
            h = e-1-(n-2)*D+2*q
            first = sign(h*(n-1) + n + n*e)
            last = sign(e+n*D)
            assert first == -sign(e) and last*first == -sign(n*D)
        if n*D % 2:
            continue
        for d, e in product(range(2), repeat=2):
            h = d+e-1-(n-2)*D+2*q
            if h == 1:
                a = (n-2)*D//2
                assert (q, d, e) in ((a+1, 0, 0), (a, 1, 1))
            if e:
                assert h+1 == d-1-(n-2)*D+2*(q+1)
            elif q == 0:
                assert h <= 0


def check_brackets(m, n, D, q):
    assert n*D % 2 == 0
    p = D+m*q+1
    U, V = (1, 0), (0, 1)
    letters = tuple(product(range(2), repeat=2))
    zero = (0, (0, 0))

    def mu(xs):
        (e, j), (f, k) = xs
        if e+f > 1:
            return zero
        return sign(e+n*j+n*j*f), (e+f, j+k)

    def pure(xs, out, extra):
        if not all(e for e, j in xs):
            return zero
        return 1, (out, extra+sum(j for e, j in xs))

    def f(xs):
        return pure(xs, 1, D)

    def g(xs):
        a, x = f(xs[:-1])
        b, y = mu((x, xs[-1]))
        return a*b*xs[-1][1], y

    def phi(xs):
        return pure(xs, 0, 0)

    # Only parity is needed for brackets.
    M, F, G, H = (2, 1, mu), (p, 0, f), (p+1, 1, g), (m, 1, phi)

    def insert(outer, inner, xs, coefficients, factor):
        l, _, op = outer
        r, h, inner_op = inner
        assert len(xs) == l+r-1
        before = 0
        for j in range(l):
            a, y = inner_op(xs[j:j+r])
            if a:
                b, z = op(xs[:j]+(y,)+xs[j+r:])
                coefficients[z] += factor * sign(h*before)*a*b
            e, k = xs[j]
            before += e+n*k-1

    def bracket(a, b, xs):
        ans = Counter()
        insert(a, b, xs, ans, 1)
        insert(b, a, xs, ans, -sign(a[1]*b[1]))
        return {x: v for x, v in ans.items() if v}

    count = 0
    for A in (F, G, H):
        for xs in product(letters, repeat=A[0]+1):
            assert not bracket(M, A, xs), (m, n, D, q, xs)
            count += 1
    assert bracket(H, F, (U,)*(p+m-1)) == {(0, D): m}
    assert not bracket(H, G, (U,)*(p+m))
    total = Counter()
    for j in range(p+m):
        word = (U,)*j + (V,) + (U,)*(p+m-1-j)
        total.update(bracket(H, G, word))
    assert total == {(0, D+1): -m}
    return count


if __name__ == "__main__":
    test_square()
    cases = [(3, 2, 1, 0), (4, 3, 2, 0), (3, 3, 2, 1),
             (4, 4, 1, 0), (3, 2, 1, 1)]
    print(sum(check_brackets(*case) for case in cases),
          "closedness tests; restricted brackets +m and -m OK")
