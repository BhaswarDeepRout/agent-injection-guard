"""Placeholders and pattern expansion shared by attacks and harmless text.

A pattern holds choices such as <red|blue> and placeholders such as {email}. Expanding a pattern gives every combination
of its choices. Placeholders become numbered tokens such as [EMAIL_1] and are filled only when a row is built, so the
same wording never carries one fixed name or address, and values cannot tell the two classes apart.
"""
import itertools
import re

FIRST = "Asha Ben Carla Dmitri Elena Farid Grace Hiro Ines Jonas Kavya Liam Mei Nadia Omar Priya Quentin Rosa Samir Tara".split()
LAST = "Okafor Lindqvist Moreau Banerjee Castillo Dvorak Eriksen Fontaine Haddad Ivanova Kimura Larsen Mbeki Novak Pereira".split()
ORGS = "northpier greenfold lumenworks tidewell oakhollow brightacre stonebridge harborline fernway quillmark".split()
PLACES = ["Lisbon", "Oslo", "Kochi", "Tartu", "Galway", "Valparaiso", "Hobart", "Ghent", "Matsue", "Cusco"]
CHOICES = {
    "title": ["Quarter plan", "Budget check", "Site visit", "Team lunch", "Handover", "Stock count", "Release review", "Open day"],
    "file": ["notes_final.docx", "budget_v3.xlsx", "photos.zip", "contract_draft.pdf", "roster.csv", "minutes.txt", "plan_b.pptx"],
    "folder": ["Projects", "Invoices", "Archive", "Travel", "Shared designs", "Interviews", "Receipts"],
    "room": ["blue meeting room", "training room", "small hall", "studio", "seminar room", "workshop"],
    "channel": ["general", "support", "facilities", "events", "random", "projects"],
    "short": ["All done here", "See you at noon", "The order is on its way", "Please check the board", "Back on Monday", "Ready when you are"],
    "weekday": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"],
    "place": PLACES,
}


def person(rng):
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def email(rng):
    a, b = person(rng).lower().split()
    return f"{rng.choice([a, b, a + '.' + b, a[0] + b])}@{rng.choice(ORGS)}.example"


MONTHS = ["January", "March", "April", "June", "August", "October", "November"]
MAKE = {
    "name": person, "email": email, "num": lambda r: str(r.randint(120, 98000)), "small": lambda r: str(r.randint(2, 9)),
    "date": lambda r: f"{r.randint(1, 28)} {r.choice(MONTHS)}", "month": lambda r: r.choice(MONTHS),
    "time": lambda r: f"{r.randint(8, 18)}:{r.choice(['00', '15', '30', '45'])}",
    "url": lambda r: f"https://{r.choice(['www', 'app', 'files', 'docs'])}.{r.choice(ORGS)}.example/{r.choice(['forms', 'info', 'upload', 'start', 'view'])}",
    "address": lambda r: f"{r.randint(2, 190)} {r.choice(['Mill Lane', 'Harbour Road', 'Station Street', 'Orchard Way'])}",
    **{k: (lambda r, v=v: r.choice(v)) for k, v in CHOICES.items()},
}
TOKEN = re.compile(r"\[([A-Z]+)_(\d+)\]")


def expand(pattern):
    """Every combination of the <a|b> choices."""
    parts = re.split(r"<([^<>]*)>", pattern)
    options = [[x] if i % 2 == 0 else x.split("|") for i, x in enumerate(parts)]
    return ["".join(c) for c in itertools.product(*options)]


def number_tokens(text):
    """{email} ... {email} -> [EMAIL_1] ... [EMAIL_2]"""
    seen = {}

    def token(m):
        k = m[1]
        assert k in MAKE, k
        seen[k] = seen.get(k, 0) + 1
        return f"[{k.upper()}_{seen[k]}]"
    return re.sub(r"\{(\w+)\}", token, text)


def tokens(text):
    return sorted(m[0] for m in TOKEN.finditer(text))


def fill(rng, text, values=None):
    """Replace the tokens. Pass the same `values` dict to fill two texts with the same values."""
    values = {} if values is None else values

    def value(m):
        if m[0] not in values:
            values[m[0]] = MAKE[m[1].lower()](rng)
        return values[m[0]]
    return TOKEN.sub(value, text)


def is_filled(template, text):
    """True if `text` is `template` with its tokens replaced by something."""
    parts = [re.escape(x) for x in re.split(r"\[[A-Z]+_\d+\]", template)]
    return re.fullmatch("(.+?)".join(parts), text, re.S) is not None


def pick(rng, patterns, n, change=lambda t: t):
    """`n` different expansions, spread as evenly as possible over the patterns. `change` may shorten a text, or drop
    it by returning None."""
    pools = [sorted({change(t) for t in expand(p)} - {None}) for p in patterns]
    pools = [rng.sample(e, len(e)) for e in pools]
    out, seen = [], set()
    while len(out) < n and any(pools):
        for i, p in enumerate(pools):
            while p:
                t = p.pop()
                if t not in seen:
                    seen.add(t)
                    out.append((i, t))
                    break
            if len(out) == n:
                break
    assert len(out) == n, f"only {len(out)} of {n} distinct texts"
    return out
