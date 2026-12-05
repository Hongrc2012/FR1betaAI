import math
Z95 = 1.959963984540054
Z_CRIT = 1.96

def wilson(k, n, z=Z95):
    n = int(n)
    k = int(k)
    if n <= 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half), p)

def ci_disjoint(ci1, ci2):
    lo1, hi1 = (ci1[0], ci1[1])
    lo2, hi2 = (ci2[0], ci2[1])
    return hi1 < lo2 or hi2 < lo1

def two_prop_z(k1, n1, k2, n2):
    n1, n2, k1, k2 = (int(n1), int(n2), int(k1), int(k2))
    p1, p2 = (k1 / max(n1, 1), k2 / max(n2, 1))
    pool = (k1 + k2) / max(n1 + n2, 1)
    se = math.sqrt(pool * (1 - pool) * (1 / max(n1, 1) + 1 / max(n2, 1)))
    z = (p1 - p2) / se if se > 1e-12 else 0.0
    ci1, ci2 = (wilson(k1, n1), wilson(k2, n2))
    return dict(p1=round(p1, 6), p2=round(p2, 6), z=round(z, 4), ci1=[round(ci1[0], 6), round(ci1[1], 6)], ci2=[round(ci2[0], 6), round(ci2[1], 6)], ci_disjoint=bool(ci_disjoint(ci1, ci2)), significant=bool(abs(z) > Z_CRIT), note='')

def one_prop_z_vs_p0(k, n, p0):
    n, k = (int(n), int(k))
    p = k / max(n, 1)
    se = math.sqrt(p0 * (1 - p0) / max(n, 1))
    z = (p - p0) / se if se > 1e-12 else 0.0
    ci = wilson(k, n)
    return dict(p=round(p, 6), p0=round(p0, 6), z=round(z, 4), ci=[round(ci[0], 6), round(ci[1], 6)], ci_lower_above_p0=bool(ci[0] > p0), significant_above=bool(z > Z_CRIT), significant_below=bool(z < -Z_CRIT), note='z vs  p0CI  > p0')
