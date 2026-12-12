"""Chunking strategies (how a document is cut before embedding)."""
import re

import numpy as np

STRATEGIES = {
    "paragraph": "Paragraphs packed up to the size limit (default; good for prose)",
    "fixed": "Fixed-size windows with overlap (good for unstructured / noisy text)",
    "sentence": "Whole sentences grouped up to the size limit (good for Q&A, FAQs)",
    "markdown": "Split at headings, keeps the heading with each chunk (docs, READMEs)",
    "semantic": "Split where the topic changes, using embeddings (best quality, slower)",
}
_sent = re.compile(r"(?<=[.!?।])\s+|\n+")


def _pack(units: list[str], size: int, overlap: int, sep: str = " ") -> list[str]:
    out, cur = [], ""
    for u in units:
        while len(u) > size:  # a single unit longer than size
            if cur:
                out.append(cur); cur = ""
            out.append(u[:size]); u = u[max(size - overlap, 1):]
        if cur and len(cur) + len(sep) + len(u) > size:
            out.append(cur)
            cur = (cur[-overlap:] + sep + u).strip() if overlap else u
        else:
            cur = f"{cur}{sep}{u}" if cur else u
    if cur:
        out.append(cur)
    return out


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _sent.split(text) if s.strip()]


async def chunk(text: str, strategy: str, size: int, overlap: int, embed=None) -> list[str]:
    text = text.replace("\r\n", "\n")
    if strategy == "fixed":
        s = re.sub(r"\s+", " ", text).strip()
        step = max(size - overlap, 1)
        return [s[i:i + size] for i in range(0, len(s), step)]
    if strategy == "sentence":
        return _pack(_sentences(text), size, overlap)
    if strategy == "markdown":
        parts = re.split(r"(?m)^(?=#{1,6}\s)", text)
        out = []
        for p in (x.strip() for x in parts if x.strip()):
            head = p.split("\n", 1)[0] if p.startswith("#") else ""
            body = _pack([x.strip() for x in re.split(r"\n\s*\n", p) if x.strip()], size, overlap, "\n\n")
            out += [b if (not head or b.startswith(head)) else f"{head}\n{b}" for b in body]
        return out
    if strategy == "semantic" and embed:
        sents = _sentences(text)
        if len(sents) < 3:
            return _pack(sents, size, overlap)
        v = np.array(await embed(sents), dtype=np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
        sims = (v[:-1] * v[1:]).sum(1)
        cut = np.percentile(sims, 25)  # break at the weakest 25% of sentence links
        out, cur = [], [sents[0]]
        for s, sim in zip(sents[1:], sims):
            if (sim < cut and len(" ".join(cur)) > size // 3) or len(" ".join(cur)) + len(s) > size:
                out.append(" ".join(cur)); cur = []
            cur.append(s)
        out.append(" ".join(cur))
        return out
    # paragraph (default)
    return _pack([p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()], size, overlap, "\n\n")
