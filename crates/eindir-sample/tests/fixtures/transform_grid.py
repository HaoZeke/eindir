"""Fresh truncated-normal grid. mpmath, 40 decimal places."""

from mpmath import mp, mpf, exp, log, sqrt, pi, diff, nstr

mp.dps = 40


def phi(x):
    return exp(-(x * x) / 2) / sqrt(2 * pi)


def Phi(x):
    if x == -mp.inf:
        return mpf(0)
    if x == mp.inf:
        return mpf(1)
    return mp.ncdf(x)


def image(z, center, scale, lower, upper):
    z = mpf(z)
    center = mpf(center)
    scale = mpf(scale)
    alpha = (mpf(lower) - center) / scale if lower is not None else -mp.inf
    beta = (mpf(upper) - center) / scale if upper is not None else mp.inf
    left = Phi(alpha)
    right = Phi(beta)
    delta = right - left
    if delta <= 0:
        raise ValueError("empty truncation")
    weight = left + Phi(z) * delta
    # Stay inside the open unit interval so the quantile exists.
    tiny = mpf("1e-18")
    if weight <= tiny or weight >= 1 - tiny:
        return None
    y = sqrt(2) * mp.erfinv(2 * weight - 1)
    value = center + scale * y
    slope = scale * phi(z) * delta / phi(y)
    log_abs = log(abs(slope))
    return value, log_abs


def num(value):
    if value is None:
        return "nan"
    return nstr(value, 20, strip_zeros=False)


def main():
    latents = [-40, -8, -3, -1, -1e-8, 0, 1e-8, 1, 3, 8, 40]
    centers = [0, mpf("0.4")]
    scales = [1, mpf("1.5")]
    bounds = [
        (None, None),
        (-30, None),
        (mpf("-0.5"), None),
        (0, None),
        (mpf("0.25"), None),
        (None, 30),
        (None, mpf("0.5")),
        (None, 0),
        (None, mpf("-0.25")),
        (-30, 30),
        (-2, 2),
        (mpf("-0.2"), mpf("0.3")),
    ]
    rows = []
    for center in centers:
        for scale in scales:
            for lower, upper in bounds:
                for latent in latents:
                    def pack(z, c=center, s=scale, lo=lower, hi=upper):
                        return image(z, c, s, lo, hi)

                    placed = pack(latent)
                    if placed is None:
                        continue
                    value, log_abs = placed

                    def val(z):
                        got = pack(z)
                        if got is None:
                            return mpf("nan")
                        return got[0]

                    def lad(z):
                        got = pack(z)
                        if got is None:
                            return mpf("nan")
                        return got[1]

                    d_v_z = diff(val, mpf(latent))
                    d_l_z = diff(lad, mpf(latent))

                    def val_c(c):
                        got = image(latent, c, scale, lower, upper)
                        return mpf("nan") if got is None else got[0]

                    def lad_c(c):
                        got = image(latent, c, scale, lower, upper)
                        return mpf("nan") if got is None else got[1]

                    def val_s(s):
                        got = image(latent, center, s, lower, upper)
                        return mpf("nan") if got is None else got[0]

                    def lad_s(s):
                        got = image(latent, center, s, lower, upper)
                        return mpf("nan") if got is None else got[1]

                    d_v_c = diff(val_c, mpf(center))
                    d_l_c = diff(lad_c, mpf(center))
                    d_v_s = diff(val_s, mpf(scale))
                    d_l_s = diff(lad_s, mpf(scale))
                    if lower is None:
                        d_v_lo = d_l_lo = None
                    else:  # noqa: the defaults freeze this row's other endpoint

                        def val_lo(lo, hi=upper):
                            got = image(latent, center, scale, lo, hi)
                            return mpf("nan") if got is None else got[0]

                        def lad_lo(lo, hi=upper):
                            got = image(latent, center, scale, lo, hi)
                            return mpf("nan") if got is None else got[1]

                        d_v_lo = diff(val_lo, mpf(lower))
                        d_l_lo = diff(lad_lo, mpf(lower))
                    if upper is None:
                        d_v_hi = d_l_hi = None
                    else:

                        def val_hi(hi, lo=lower):
                            got = image(latent, center, scale, lo, hi)
                            return mpf("nan") if got is None else got[0]

                        def lad_hi(hi, lo=lower):
                            got = image(latent, center, scale, lo, hi)
                            return mpf("nan") if got is None else got[1]

                        d_v_hi = diff(val_hi, mpf(upper))
                        d_l_hi = diff(lad_hi, mpf(upper))
                    slopes = (d_v_z, d_l_z, d_v_c, d_l_c, d_v_s, d_l_s)
                    extra = []
                    if lower is not None:
                        extra.extend((d_v_lo, d_l_lo))
                    if upper is not None:
                        extra.extend((d_v_hi, d_l_hi))
                    if any(not mp.isfinite(v) for v in slopes + tuple(extra)):
                        continue
                    lo_tok = "none" if lower is None else num(lower)
                    hi_tok = "none" if upper is None else num(upper)
                    fields = [
                        "G",
                        num(latent),
                        num(center),
                        num(scale),
                        lo_tok,
                        hi_tok,
                        num(value),
                        num(log_abs),
                        num(d_v_z),
                        num(d_l_z),
                        num(d_v_c),
                        num(d_l_c),
                        num(d_v_s),
                        num(d_l_s),
                        num(d_v_lo),
                        num(d_l_lo),
                        num(d_v_hi),
                        num(d_l_hi),
                    ]
                    rows.append(" ".join(fields))
    print(f"# mpmath dps=40 points={len(rows)}")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
