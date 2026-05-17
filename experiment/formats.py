"""Problem rendering for the three data formats: raw, chain-of-thought, shortcut.

A "problem" is a dict: {"category": str, "a": int, "b": int}.
The operation is always multiplication; the answer is a*b.
Categories: sq5, x11, x9s, near100, general.

Every rendered string has the form  "{a}*{b}=...={answer}"  so the prompt is
always "{a}*{b}=" and the predicted answer is the integer after the final "=".
"""


def answer_of(p):
    return p["a"] * p["b"]


def prompt_of(p):
    return f'{p["a"]}*{p["b"]}='


def _placevals(a):
    """Place-value decomposition of the first operand, e.g. 234 -> [200,30,4]."""
    s = str(a)
    n = len(s)
    return [int(d) * 10 ** (n - 1 - i) for i, d in enumerate(s)]


# ---------------------------------------------------------------- raw
def render_raw(p):
    return f'{p["a"]}*{p["b"]}={answer_of(p)}'


# ---------------------------------------------------------------- chain-of-thought
def render_cot(p):
    """Standard long-form partial products: split the first operand by place value."""
    a, b = p["a"], p["b"]
    pv = _placevals(a)
    lhs = "+".join(f"{q}*{b}" for q in pv)
    prods = [q * b for q in pv]
    mid = "+".join(str(x) for x in prods)
    return f"{a}*{b}={lhs}={mid}={a*b}"


# ---------------------------------------------------------------- shortcut
def render_shortcut(p):
    """Vedic-style shortcut decomposition. General problems fall back to CoT."""
    cat, a, b = p["category"], p["a"], p["b"]

    if cat == "sq5":
        n = a  # a == b == n, n ends in 5
        k = n // 10
        t = k * (k + 1)
        ans = t * 100 + 25
        assert ans == n * n, (n, ans)
        return f"{n}*{n}=sq5:a={k};{k}*{k+1}={t};ans={t}|25={ans}"

    if cat == "x11":
        n = a  # b == 11
        digs = [int(c) for c in str(n)]
        sums = [digs[0]] + [digs[i] + digs[i + 1] for i in range(len(digs) - 1)] + [digs[-1]]
        chain_parts = [str(digs[0])]
        for i in range(len(digs) - 1):
            chain_parts.append(f"{digs[i]}+{digs[i+1]}")
        chain_parts.append(str(digs[-1]))
        chain = "|".join(chain_parts)
        resolved = "|".join(str(s) for s in sums)
        return f"{n}*11=x11:{chain}={resolved}={n*11}"

    if cat == "x9s":
        n = a
        if b == 9:
            return f"{n}*9=x9:{n}*10-{n}={n*10}-{n}={n*9}"
        else:  # b == 99
            return f"{n}*99=x99:{n}*100-{n}={n*100}-{n}={n*99}"

    if cat == "near100":
        x, y = a - 100, b - 100
        s = a + y          # = a + b - 100
        prod = x * y
        ans = s * 100 + prod
        assert ans == a * b, (a, b, ans)
        return f"{a}*{b}=b100:x={x};y={y};{a}+{y}={s};{x}*{y}={prod};ans={s*100}+{prod}={ans}"

    # general -> no shortcut exists; fall back to CoT
    return render_cot(p)


RENDERERS = {"raw": render_raw, "cot": render_cot, "shortcut": render_shortcut}


def render(p, fmt):
    return RENDERERS[fmt](p)


def extract_answer(text):
    """Parse the integer after the final '=' in a generated string. None if unparseable."""
    if "=" not in text:
        return None
    tail = text.split("=")[-1].strip()
    digits = ""
    for ch in tail:
        if ch.isdigit():
            digits += ch
        else:
            break
    return int(digits) if digits else None


if __name__ == "__main__":
    # self-test: verify every renderer encodes the correct answer
    tests = [
        {"category": "sq5", "a": 15, "b": 15},
        {"category": "sq5", "a": 95, "b": 95},
        {"category": "sq5", "a": 125, "b": 125},
        {"category": "x11", "a": 35, "b": 11},
        {"category": "x11", "a": 87, "b": 11},
        {"category": "x11", "a": 352, "b": 11},
        {"category": "x9s", "a": 47, "b": 9},
        {"category": "x9s", "a": 47, "b": 99},
        {"category": "near100", "a": 103, "b": 107},
        {"category": "near100", "a": 112, "b": 108},
        {"category": "general", "a": 34, "b": 67},
        {"category": "general", "a": 40, "b": 67},
        {"category": "general", "a": 234, "b": 67},
    ]
    for p in tests:
        for fmt in ("raw", "cot", "shortcut"):
            s = render(p, fmt)
            got = extract_answer(s)
            ok = got == answer_of(p)
            flag = "OK " if ok else "FAIL"
            print(f"{flag} [{fmt:8s}] {s}")
            assert ok, f"answer mismatch: {s} -> {got} != {answer_of(p)}"
    print("all format self-tests passed")
