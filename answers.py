"""Stable card fields and links derived from Gemini grounding metadata."""
import re
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field

from parser import MATH


class Draft(BaseModel):
    takeaway: str
    formulas: list[str] = Field(default_factory=list)
    key_points: list[str] = Field(default_factory=list)

    def as_text(self):
        lines = [self.takeaway]
        for formula in self.formulas:
            tex = formula.strip().strip("$")
            if tex and tex.lower() != "none":
                lines.append(tex if tex.startswith("@@MATH") else f"$${tex}$$")
        lines.extend("- " + point for point in self.key_points[:3])
        return "\n".join(lines)


class Comparison(BaseModel):
    status: Literal["agrees", "disagrees", "inconclusive"]
    reason: str
    source_ids: list[int]


class LookupResult(BaseModel):
    meaning: str
    definition: str
    explanation: str
    applications: list[str]


def card_fields(result):
    text = result["answer"]
    for citation in result.get("citations", []):
        text = text.replace(citation, "")
    formulas = list(dict.fromkeys(m.group().strip("$") for m in MATH.finditer(text)
                                  if m.group().startswith("$$")))
    text = re.sub(r"\$\$[\s\S]+?\$\$", "", text)
    lines = [re.sub(r"^(?:[-*•] |\d+\. |Answer:\s*)", "", line.strip())
             for line in text.splitlines() if line.strip()]
    return dict(takeaway=lines[0] if lines else "See formula below.",
                formulas=formulas, key_points=lines[1:4])


def grounded(response):
    """Keep supported passages linked to the search results that support them."""
    candidate = (response.candidates or [None])[0]
    metadata = getattr(candidate, "grounding_metadata", None)
    sources = {}
    for n, chunk in enumerate(getattr(metadata, "grounding_chunks", None) or []):
        web = chunk.web
        if not web or not web.uri:
            continue
        try:
            url = urlsplit(web.uri)
        except ValueError:
            continue
        if url.scheme in ("http", "https") and url.hostname:
            sources[n] = dict(url=web.uri, title=web.title or url.hostname)
    passages = []
    for support in getattr(metadata, "grounding_supports", None) or []:
        ids = [i for i in support.grounding_chunk_indices or [] if i in sources]
        if ids and support.segment and support.segment.text:
            passages.append(dict(text=support.segment.text, source_ids=ids))
    return sources, passages
