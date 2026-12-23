"""Shared helpers for the poetry corpus schema.

Poetry records use a simple per-poem schema::

    {"poet": str, "form": str, "text": str}

Line breaks in ``text`` are preserved for ghazal rhythm.
"""

FORM_GHAZAL = "ghazal"
_GHAZAL_MARKERS = ("غزل", "ghazal")


def poet_to_slug(display_name: str) -> str:
    """Convert a display poet name to hyphen-case slug (e.g. ``mirza-ghalib``)."""
    return display_name.strip().lower().replace(" ", "-")


def form_from_title(title: str) -> str:
    """Infer poem form from a Rekhta title or filename.

    Returns ``"ghazal"`` when the title contains Urdu ``غزل`` or Latin
    ``ghazal``, otherwise ``"unknown"``.
    """
    if "غزل" in title or "ghazal" in title.lower():
        return FORM_GHAZAL
    return "unknown"


def strip_poem(text: str) -> str:
    """Strip leading/trailing whitespace only, preserving internal newlines."""
    return text.strip()


def to_poem_record(poet: str, text: str, form: str = FORM_GHAZAL) -> dict[str, str]:
    """Build a poetry corpus record."""
    return {"poet": poet, "form": form, "text": text}
