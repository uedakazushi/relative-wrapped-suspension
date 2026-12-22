"""relative-wrapped-suspension v0.8, 2026-12-23. Finite checks only. Run with Python 3 + SymPy."""
from itertools import product
import sympy as s

x, y, t = s.symbols("x y t")
iota = s.Matrix([[0, 1], [0, 0]])
ix = s.kronecker_product(iota, s.eye(2))
iy = s.kronecker_product(s.diag(1, -1), iota)
ex = ix.T
unit = s.eye(4)


def check_massey(m):
    D = x*ix + y*iy + t*x**(m-1)*ex
    assert (D*D).expand() == t*x**m*unit
    A = {j: -t*x**(m-1-j)*ex for j in range(1, m)}
    A[1] += ix
    for j in range(1, m+1):
        p = sum((A[k]*A[j-k] for k in range(1, j)), s.zeros(4))
        if j < m:
            assert (D*A[j] + A[j]*D - p).expand() == s.zeros(4)
        else:
            assert p.expand() == -t*unit
    assert (A[1]*iy + iy*A[1]).expand() == s.zeros(4)


def check_weights(m, w):
    # Coefficients of the invariant Koszul complex in degrees 1 and 2.
    # P,Q denote the multiplicities of the two derivative symbols.
    found = {1: set(), 2: set()}
    for I, J in product(range(2), repeat=2):
        for Q in range(w + 4):
            P = m*w + Q + I - J
            degree = I + 3*J - 2*Q + 2*w
            if P >= 0 and degree in found:
                found[degree].add((I, J, P, Q))
    d = (m+1)*w
    assert found[1] == {(1, 0, d+1, w), (0, 1, d, w+1)}
    assert found[2] == {(0, 0, d-1, w-1), (1, 1, d+1, w+1)}


def b2(a, b):
    # Return the bar coefficient and exterior basis letter (u v = z).
    if a == "e":
        return 1, b
    if b == "e":
        return (-1 if a in "uv" else 1), a
    return {("u", "v"): (-1, "z"), ("v", "u"): (1, "z")}.get((a, b), (0, "e"))


def high(word):
    if set(word) <= {"u", "z"}:
        return {0: (1, "e"), 1: (1, "v")}.get(word.count("z"), (0, "e"))
    return 0, "e"


def check_bracket(m):
    # Only words with at most two non-u letters can contribute.
    from itertools import combinations
    for n in range(3):
        for positions in combinations(range(m+1), n):
            for letters in product("evz", repeat=n):
                word = ["u"]*(m+1)
                for j, a in zip(positions, letters):
                    word[j] = a
                coeff = {a: 0 for a in "euvz"}
                for width in (2, m):
                    for j in range(m+2-width):
                        before, block, after = word[:j], word[j:j+width], word[j+width:]
                        sign = (-1)**sum(a in "ez" for a in before)
                        c, b = b2(*block) if width == 2 else high(block)
                        args = before + [b] + after
                        d, out = high(args) if width == 2 else b2(*args)
                        coeff[out] += sign*c*d
                assert not any(coeff.values()), (word, coeff)


for size in range(3, 11):
    check_massey(size)
    check_bracket(size)
    for winding in range(1, 5):
        check_weights(size, winding)
print("Koszul matrices, Massey products, bar bracket (m=3..10) and weights (w=1..4) OK")


def check_twists_and_cocores(m):
    # The x-factor of V and K, and the two maps contributing to the pairing.
    V = s.Matrix([[0, x**m], [t, 0]])
    K = s.Matrix([[0, x], [t*x**(m-1), 0]])
    p, j = s.diag(1, x**(m-1)), s.diag(x**(m-1), 1)
    assert K*p == p*V and V*j == j*K
    assert j*p == x**(m-1)*s.eye(2)
    assert s.kronecker_product(j*p, s.eye(2))*iy == x**(m-1)*iy
    delta = s.ones(m, 1)
    diffs = s.Matrix([[(i == k)*1 - ((i-1) % m == k)*1 for k in range(m)]
                      for i in range(m)])
    assert diffs.rank() == m-1 and diffs*delta == s.zeros(m, 1)
    twists = [s.eye(m)-delta*diffs.row(i) for i in range(m)]
    total = s.eye(m)
    for M in twists:
        total *= M
        assert all(M*N == N*M for N in twists)
    assert total == s.eye(m)
    # Coefficients of positive order with the supplementary y-exponent bound.
    allowed = []
    for order in range(1, 7):
        for arity in range(0, 13, 2):
            da = (m+1)*order-1+arity//2
            db = order-1+arity//2
            assert da-db == m*order and 2*(da-(m+1)*db) == m*(2-arity)
            if db <= 0:
                allowed.append((order, arity, da, db))
    assert allowed == [(1, 0, m, 0)]


for size in range(3, 11):
    check_twists_and_cocores(size)
print("Twist pairings, lattice actions and bounded curved terms (m=3..10) OK")


def check_winding_comparison(m):
    # D and winding for u, v, z, plus the unit in the target.
    for i in range(m):
        j = (i+1) % m
        d = 2 * int(i == m-1)
        assert (1-d)*m + 2*(1+i-j) == m
        assert (3+d)*m + 2*(-1+j-i) == 3*m
        for power in range(7):
            assert 2*(1+(m+1)*power-(m+1)*power+i-j) == d*m
            assert 2*((m+1)*power-(m+1)*(power+1)+j-i) == (-2-d)*m
    alphabet = {(1, 1), (3, -1), (4, 0)}
    outputs = alphabet | {(0, 0)}
    inputs = {(0, 0)}
    for arity in range(1, 17):
        inputs = {(a+c, b+d) for a, b in inputs for c, d in alphabet}
        possible = {(a+1-arity, b) for a, b in inputs} & outputs
        assert possible == (alphabet if arity == 1 else set())


for size in range(3, 11):
    check_winding_comparison(size)
print("Winding degrees and zero-fibre comparison components (m=3..10, arity=1..16) OK")


def check_suspension():
    # Degree restrictions for operations and comparison maps, including n=2.
    for n, m in product(range(2, 11), range(3, 11)):
        for P, Q, R in product(range(13), repeat=3):
            if not 1 <= P+Q+R <= 12:
                continue
            for I, J in product(range(2), repeat=2):
                w, remainder = divmod(P-Q-I+J, m)
                if remainder:
                    continue
                degree = I+(n-1)*J-(n-2)*Q-(n-1)*R+2*w
                if w < 0:
                    assert degree <= -(n-2)*(m-1) <= 0
                if degree in (1, 2):
                    assert 0 <= m*w <= P+Q+R+1
        assert -(m-2)*(n-2)-n < 0 < n
        assert 2*(-1-m*(n-2)/2) == -2-m*(n-2)
    # Negative-winding degree-one maps become possible in dimension one.
    assert 1+2-2 == 1  # m=3, v,v -> u
    # Two square variables. p is independent so the same block tests the
    # first two factors in all higher dimensions.
    p, a, b, y = s.symbols("p a b y")
    D = a*ix+b*iy+(a+p*b)*ex+b*iy.T
    eta1 = ix-ex-p*iy.T
    eta2 = iy-iy.T
    omega = eta1*eta2
    assert (D*D).expand() == (a*a+b*b+p*a*b)*unit
    for eta in (eta1, eta2):
        assert (D*eta+eta*D).expand() == s.zeros(4)
        assert (eta*eta).expand() == -unit
    assert (omega+eta2*eta1).expand() == -p*unit
    assert (omega**2+p*omega+unit).expand() == s.zeros(4)
    Y = y*omega.subs(p, x*y)
    assert (Y**2 + y**2*(unit+x*Y)).expand() == s.zeros(4)
    assert ((unit+x*Y)*(unit-x*Y-x**2*y**2*unit)).expand() == unit
    # Character group mod chi = Z/m plus n independent parity factors.
    for n in range(2, 10):
        for j in (0, 1):
            sets = [mask for mask in product(range(2), repeat=n)
                    if all((bit-j) % 2 == 0 for bit in mask)]
            assert sets == [(j,)*n]
            assert (sum(sets[0])+j) % 2 == (j*(n-1)) % 2


check_suspension()
print("Winding bounds (n=2..10, m=3..10, arity<=12), Clifford block and localization OK")



def check_reconstruction():
    """Finite checks of the two gradings, the relative cone and transfer trees."""
    from collections import Counter
    from functools import lru_cache
    from itertools import product
    from math import gcd

    for n, m in product(range(2, 11), range(3, 11)):
        s = n - 2
        step = (m*s + 2)//gcd(s, 2), 2//gcd(s, 2)

        def degree(i, j, a, b):
            # A monomial in e_i R e_j, computed arrow by arrow from the left.
            pos, d = i, 0
            for _ in range(a):
                d += 2*(pos == m-1)
                pos = (pos+1) % m
            for _ in range(b):
                pos = (pos-1) % m
                d -= s + 2*(pos == m-1)
            assert pos == j and m*(d+s*b) == 2*(a-b+i-j)
            return d

        for i in range(m):
            counts = Counter()
            for a, b in product(range(2*step[0]+13), range(13)):
                j = (i+a-b) % m
                d = degree(i, j, a, b)
                counts[j, d, b-a] += 1
                if d == 0 and i == j:
                    assert (a, b) == (step[0]*(b//step[1]), step[1]*(b//step[1]))
            assert counts[i, 0, 0] == (13 if n == 2 else 1)
            assert n == 2 or max(counts.values()) == 1

            # Cone of G_{i-1}[-beta] -> G_i. Terms are source, target,
            # X-exponent, Y-exponent, t-exponent and integer coefficient.
            prev, nxt = (i-1) % m, (i+1) % m
            beta = degree(i, prev, 0, 1)
            sign = 1 if beta % 2 == 0 else -1
            vertex = i, nxt, prev, i
            deg = 0, 2*(i == m-1)-1, beta-1, -n
            ell = 0, -1, 1, 0
            D = [(0, 1, m-1, 0, 1, 1), (1, 0, 1, 0, 0, 1),
                 (2, 3, m-1, 0, 1, -sign), (3, 2, 1, 0, 0, -sign),
                 (2, 0, 0, 1, 0, 1), (3, 1, 0, 1, 0, sign)]
            for u, v, a, b, t, c in D:
                assert deg[v] + degree(vertex[v], vertex[u], a, b) == deg[u] + 1
                assert ell[v] + b-a+m*t == ell[u]

            def compose(left, right):
                total = Counter()
                for (j, k, a, b, t, c), (i0, j0, p, q, w, r) in product(left, right):
                    if j == j0:
                        total[i0, k, a+p, b+q, t+w] += c*r
                return Counter({term: c for term, c in total.items() if c})

            def scalar(a, b, t):
                return Counter((k, k, a, b, t) for k in range(4))

            assert compose(D, D) == scalar(m, 0, 1)
            ht = [(u, v, a, b, 0, c) for u, v, a, b, t, c in D if t]
            hy = [(0, 2, 0, 2*m-1, 0, 1), (1, 3, 0, 2*m-1, 0, sign)]
            for h, target in [(ht, scalar(m, 0, 0)), (hy, scalar(0, 2*m, 0))]:
                total = compose(D, h)
                total.update(compose(h, D))
                assert {term: c for term, c in total.items() if c} == target

    @lru_cache(None)
    def tree(r, q):
        # Pairs (sum of input lengths, output length) for non-leaf roots.
        def branch(a, b):
            if (a, b) == (1, 0):
                return {(h, h) for h in range(-2, 3)}
            return {(u, v+1) for u, v in tree(a, b) if v < 2}

        states = {(0, 0)} if (r, q) == (0, 1) else set()
        if q:
            states.update((u, v+1) for u, v in branch(r, q-1) if v < 2)
        for a, b in product(range(r+1), range(q+1)):
            if 0 < a+b < r+q:
                for (u, v), (w, z) in product(branch(a, b), branch(r-a, q-b)):
                    if abs(v+z) <= 2:
                        states.add((u+w, v+z))
        return states

    for r, q in product(range(13), range(13)):
        for u, v in tree(r, q):
            assert v-u == r-2+2*q and 2*q <= r+4
    assert all(tree(r, (r+4)//2) for r in range(13))
    print("Bidegrees and cone homotopies (n=2..10, m=3..10), transfer trees (r,q<=12) OK")


def check_outward():
    """Compare the two-term resolution degrees with iterated Serre shifts."""
    for m, n in product(range(3, 11), range(2, 11)):
        d = [0]*(m-1) + [2]
        shift = [2-n-u for u in d]
        period = (n-2)*m+2
        assert sum(shift) == -period and sum(v+n-1 for v in shift) == m-2
        for i in range(m):
            # A frame at vertex i+eps maps to Y^b on the target.
            for b, eps in product(range(3*m), range(2)):
                ell = b+eps
                j = (i+ell) % m
                degree = sum(shift[(i+eps+h) % m] for h in range(b)) + eps*(1-d[i])
                assert degree == sum(shift[(i+h) % m] for h in range(b)) + eps*(1-d[(i+b) % m])
                assert (n-1)*b*m == 2*(j-i-ell) + m*(ell-degree)
                if i == j:
                    assert degree == -(b//m)*period - eps*(1+(m-1)*(n-2))
        # Operations have degree 2-r. For n=2 low arities require the cocycle argument.
        for r, q, out in product(range(1, 41), range(7), range(2)):
            if q == 0 and r == 1:
                continue
            diff, rem = divmod(r - 2 + period*q, n-1)
            if rem or not 0 <= diff + out <= r:
                continue
            delta = diff - m*q
            assert (n-1)*delta == r-2-(m-2)*q
            if n == 2 and q:
                assert q == 1 and diff == r and out == 0 and delta == r-m
            else:
                assert delta >= 0
            assert (delta == 0) == ((r, q) in ((2, 0), (m, 1)))
        for i in range(m):
            assert shift[i] - 1 != 1-d[i]  # the only possible cut has F^1(w_i)=0
        # Enumerate all possible bidegrees of comparison maps in this range.
        for r, q, out in product(range(1, 41), range(7), range(2)):
            p, rem = divmod(r-1+period*q, n-1)
            p += out
            if rem or p > r:
                continue
            delta = p-out-m*q
            assert delta*(n-1) == r-1-(m-2)*q
            assert delta >= 0 and (delta == 0) == (r == 1 and q == 0)
            if q:
                assert n > 2 and r >= m*q+1
    print("Outward thimbles: Serre shifts, periods, filtration (m=3..10, n=2..10, r<=40, q<=6) OK")


if __name__ == "__main__":
    check_reconstruction()
    check_outward()
