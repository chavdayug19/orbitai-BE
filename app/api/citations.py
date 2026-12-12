"""Citation styles. Tavily gives no author metadata, so the site/organisation (domain) is used as author.
Nothing is invented: only title, domain, URL and access date are used."""
import re
from datetime import date
from urllib.parse import urlparse

STYLES = {"ieee": "IEEE", "apa": "APA 7", "mla": "MLA 9", "harvard": "Harvard", "chicago": "Chicago",
          "vancouver": "Vancouver", "acm": "ACM", "springer": "Springer"}
NUMERIC = {"ieee", "vancouver", "acm", "springer"}


def _org(url: str) -> str:
    h = (urlparse(url).hostname or url).removeprefix("www.")
    return h


def format_refs(style: str, sources: list[dict]) -> tuple[str, str]:
    """Returns (references_markdown, citation_note)."""
    d = date.today()
    mdy, dmy, dmon = d.strftime("%B %d, %Y"), d.strftime("%d %B %Y"), d.strftime("%d %b. %Y")
    rows = []
    for n, s in enumerate(sources, 1):
        t, u, o = (s.get("title") or u_ if (u_ := s["url"]) else "").strip(), s["url"], _org(s["url"])
        rows.append((n, t, u, o))
    if style == "ieee":
        lines = [f'[{n}] {o}, "{t}," {u}. Accessed: {d.strftime("%b. %d, %Y")}.' for n, t, u, o in rows]
    elif style == "vancouver":
        lines = [f'{n}. {t} [Internet]. {o}; [cited {d.strftime("%Y %b %d")}]. Available from: {u}' for n, t, u, o in rows]
    elif style == "acm":
        lines = [f'[{n}] {o}. {t}. Retrieved {mdy} from {u}' for n, t, u, o in rows]
    elif style == "springer":
        lines = [f'{n}. {o}: {t}. {u}. Accessed {dmy}' for n, t, u, o in rows]
    else:
        fmt = {
            "apa": lambda t, u, o: f"{o}. (n.d.). *{t}*. Retrieved {mdy}, from {u}",
            "harvard": lambda t, u, o: f"{o} (n.d.) {t}. Available at: {u} (Accessed: {dmy}).",
            "mla": lambda t, u, o: f'{o}. "{t}." {u}. Accessed {dmon}.',
            "chicago": lambda t, u, o: f'{o}. "{t}." Accessed {mdy}. {u}.',
        }[style]
        lines = sorted(fmt(t, u, o) for _, t, u, o in rows)
    note = ("Web sources carry no author metadata, so the publishing site is used as author." if style not in NUMERIC else "")
    return "\n".join(f"- {l}" if style not in NUMERIC else l + "\n" for l in lines), note


def intext(style: str, md: str, sources: list[dict]) -> str:
    """Rewrite [n] markers into the style's in-text form (links like [x](y) untouched)."""
    if style in NUMERIC:
        return md
    def rep(m):
        n = int(m.group(1))
        if not 1 <= n <= len(sources):
            return ""  # drop citations to non-existent sources
        o = _org(sources[n - 1]["url"])
        return f"({o})" if style == "mla" or style == "chicago" else f"({o}, n.d.)"
    return re.sub(r"\[(\d+)\](?!\()", rep, md)
