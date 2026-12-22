"""Check by computation the claims behind exploration/exclusions.csv, and the kept problems whose reference is wrong.

Counterexamples show that an answer is wrong or incomplete; they do not prove that a "find all" answer is complete.
Numbers are the pilot_id. Run:  python scripts/verify_exclusions.py
"""
import math
import random

random.seed(0)
sqrt, floor = math.sqrt, math.floor


def report(pid, claim, ok):
    print(f"{'ok  ' if ok else 'FAIL'} {pid:>2}  {claim}")
    return ok


def solvable(m, n):
    """Problem 28: can every piece be removed from an m x n board? Exhaustive search over board states."""
    def nb(i, j):
        return [a * n + b for a, b in ((i, j + 1), (i + 1, j), (i, j - 1), (i - 1, j)) if 0 <= a < m and 0 <= b < n]
    near = [nb(i, j) for i in range(m) for j in range(n)]
    seen, stack = set(), [((1 << m * n) - 1, 1)]
    while stack:
        left, black = state = stack.pop()
        if not left:
            return True
        if state in seen:
            continue
        seen.add(state)
        for i in range(m * n):
            if black >> i & 1:
                l2, b2 = left & ~(1 << i), black & ~(1 << i)
                for k in near[i]:
                    if l2 >> k & 1:
                        b2 ^= 1 << k
                stack.append((l2, b2))
    return False


def solves_46(y, k):
    x = k * y * y + 2 * y
    u = sqrt(x - 2 * y)
    return abs(2 + 6 * y - x / y + u) < 1e-9 and abs(sqrt(x + u) - (x + 3 * y - 3)) < 1e-9


def ratio_31(tan_b, e_nearer_b):
    """DE/BE for trisectors at C, with B = (1, 0) and A on the y-axis."""
    def dist(deg):  # distance from B to the point of AB on the ray from C at this angle to CB
        t = math.radians(deg)
        return math.sin(t) / math.sin(math.pi - t - math.atan(tan_b))
    be, bd = (dist(30), dist(60)) if e_nearer_b else (dist(60), dist(30))
    return abs(bd - be) / be


def ode_residual(a, b, c, d, x):
    """Problem 4: y'' - y' - 2y - x cos 2x for y = (ax + b) cos 2x + (cx + d) sin 2x."""
    co, si, p, q = math.cos(2 * x), math.sin(2 * x), a * x + b, c * x + d
    y1 = (a + 2 * q) * co + (c - 2 * p) * si
    y2 = (4 * c - 4 * p) * co + (-4 * a - 4 * q) * si
    return abs(y2 - y1 - 2 * (p * co + q * si) - x * co)


def intersections_2(a):
    """Problem 2: number of real solutions of x^2 = y^2, (x - a)^2 + y^2 = 1, i.e. 2x^2 - 2ax + a^2 - 1 = 0, y = +-x."""
    disc = 2 - a * a
    if disc < -1e-12:
        return 0
    r = sqrt(max(disc, 0))
    return len({(round((a + s * r) / 2, 9) + 0.0, round(t * (a + s * r) / 2, 9) + 0.0) for s in (1, -1) for t in (1, -1)})


def main():
    q13, s97 = sqrt(13), sqrt(97)
    pts = [(random.uniform(-50, 50), random.uniform(-50, 50)) for _ in range(5000)]
    xs = [x / 7 for x in range(-20, 21)]
    ok = [
        report(5, "f(x) = 2 floor(x) works with a = 4 (not in {0, 1})",
               all(2 * floor(x + 2 * floor(y)) == 2 * floor(x) + 4 * floor(y) for x, y in pts)),
        report(8, "f = 1 is a solution, but has f(0) = 1, not the f(0) = 0 QwQ requires", 1 == 1 * 1),
        report(11, "(0, y, 2^y) is a solution for y = 0..49", all(1 + 4**y - 1 == (2**y)**2 for y in range(50))),
        report(13, "(-8, -18) and (-81, -18) are solutions missing from both answers",
               all(a * a + 2 * b * b == 5 * a * b + a for a, b in ((-8, -18), (-81, -18)))),
        report(28, "solvable exactly when a side is odd (all boards up to 12 squares, sides 1-4)",
               all(solvable(m, n) == (m % 2 == 1 or n % 2 == 1) for m in range(1, 5) for n in range(m, 5) if m * n <= 12)),
        report(31, "tan B = 4 sqrt3/11 (18) and 4 sqrt3/3 (10) both give DE/BE = 8/15, depending on the order of D, E",
               abs(ratio_31(4 * sqrt(3) / 11, True) - 8 / 15) < 1e-9 and abs(ratio_31(4 * sqrt(3) / 3, False) - 8 / 15) < 1e-9),
        report(41, "a = 1 works with b = 3^(1/3), c = 5^(1/2), so a is not determined",
               abs((3 ** (1 / 3))**3 - 3) < 1e-12 and abs(sqrt(5)**2 - 5) < 1e-12),
        report(46, "human: solutions I and III hold, II does not",
               [solves_46((-10 + sqrt(604 + 72 * q13)) / 36, 9), solves_46((-10 + sqrt(604 - 72 * q13)) / 36, 9),
                solves_46((-7 - s97) / 8, 4)] == [True, False, True]),
        report(46, "QwQ: only the first of its three solutions holds",
               [solves_46((-7 - s97) / 8, 4), solves_46((-5 + sqrt(88 + 9 * q13)) / 18, 9),
                solves_46((-5 + sqrt(88 - 9 * q13)) / 18, 9)] == [True, False, False]),
        report(2, "kept: the possible counts are 0, 2, 3, 4",
               {intersections_2(a) for a in [i / 100 for i in range(-300, 301)] + [sqrt(2)]} == {0, 2, 3, 4}),
        report(4, "kept: both solutions satisfy the ODE, the OpenMathReasoning reference does not",
               max(ode_residual(-3 / 20, -1 / 25, -1 / 20, 19 / 200, x) for x in xs) < 1e-12
               and max(ode_residual(-3 / 20, 1 / 40, 1 / 20, 1 / 10, x) for x in xs) > 0.1),
        report(12, "kept: a(x^2 - 4) works for k = 2, the reference a(x^2 + 4) does not",
               all((x**4 - 4) - (4 * x * x - 4) == x * x * (x * x - 4) for x in range(-9, 10))
               and not all((x**4 + 4) - (4 * x * x + 4) == x * x * (x * x + 4) for x in range(-9, 10))),
    ]
    raise SystemExit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
