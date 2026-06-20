import html


def clean_text(text: str) -> str:
    """Decode HTML entities and return the cleaned text."""
    if not text:
        return text
    return html.unescape(text)
