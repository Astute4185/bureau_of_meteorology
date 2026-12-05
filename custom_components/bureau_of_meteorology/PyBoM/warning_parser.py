"""Extract the structured text fields and explicit links from a warning bulletin."""

import re
from html.parser import HTMLParser
from urllib.parse import urlsplit

_HEADINGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_BLOCKS = _HEADINGS | {"p", "div", "section", "article", "li"}
_IGNORED = {"script", "style", "table", "svg", "template", "noscript", "head", "nav"}
_LABEL = re.compile(
    r"^(warning summary|summary|weather situation)\s*(?::\s*(.*))?$", re.IGNORECASE
)
_METADATA = re.compile(
    r"^(issued\s+(?:at|on|by)\b|(?:\w+\s+)*warning number\s*:)", re.IGNORECASE
)
_OTHER_SECTION = re.compile(
    r"^(?:.*\bsafety advice|next issue|latest river heights|warning details|"
    r"details|affected areas|locations (?:which|that|likely to)\b[^:]*|impacts?|"
    r"validity period|validity|valid for|reference links|further information)"
    r"\s*(?::|$)",
    re.IGNORECASE,
)
_UNSAFE = re.compile(r"<\s*/?\s*[a-zA-Z][^>]*>|\bdata:[^\s]*;base64,", re.IGNORECASE)
MAX_FIELD_LENGTH = 8192
MAX_LINKS = 32

_EXTENDED_LABEL = re.compile(
    r"^(warning details|details|(?:[a-z ]+ )?safety advice|next issue|"
    r"validity period|validity|valid for)\s*(?::\s*(.*))?$",
    re.IGNORECASE,
)
_WARNING_NUMBER = re.compile(
    r"^(?:[a-z ]+ )?warning number\s*:\s*([0-9]{1,9})$", re.IGNORECASE
)
_PRODUCT_ID = re.compile(r"ID[A-Z][0-9]{5}$")
_PUBLIC_PATH = re.compile(r"/warning/[a-z0-9-]+/(ID[A-Z][0-9]{5})/?")
_FLOOD_HEADING = re.compile(
    r"\b(?:river|creek|brook|catchment|stream|tributar(?:y|ies))\b", re.IGNORECASE
)


def _safe_url(value: object) -> str | None:
    """Accept only absolute HTTPS links without credentials or unsafe characters."""
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 2048
        or _UNSAFE.search(value)
        or any(
            char.isspace() or ord(char) < 32 or ord(char) == 127 or char in '\\<>"'
            for char in value
        )
    ):
        return None
    try:
        url = urlsplit(value)
        if (
            url.scheme == "https"
            and url.hostname
            and re.fullmatch(r"[a-zA-Z0-9.-]+", url.hostname)
            and url.username is None
            and url.password is None
            and url.port in {None, 443}
        ):
            return value
    except ValueError:
        return None
    return None


def _public_warning_url(value: object, warning_id: object) -> str | None:
    """Use a supplied public BOM link only if its product ID matches."""
    url = _safe_url(value)
    if url is None or not isinstance(warning_id, str):
        return None
    product = _PRODUCT_ID.fullmatch(warning_id.rsplit("_", 1)[-1])
    parts = urlsplit(url)
    path = _PUBLIC_PATH.fullmatch(parts.path)
    if (
        product
        and path
        and product[0] == path[1]
        and parts.hostname in {"bom.gov.au", "www.bom.gov.au"}
        and not parts.query
        and not parts.fragment
    ):
        return url
    return None


class _BulletinHTMLParser(HTMLParser):
    """Collect visible text blocks and preserve section boundaries."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks = []
        self._parts = []
        self._kind = ""
        self._ignored = []
        self.links = []
        self._link_url = None
        self._link_parts = []

    def _flush(self, *, end_link=True):
        text = " ".join("".join(self._parts).split())
        if text:
            self.blocks.append(
                ("boundary", "")
                if len(text) > MAX_FIELD_LENGTH or _UNSAFE.search(text)
                else (self._kind, text)
            )
        self._parts.clear()
        if end_link:
            self._finish_link()

    def _finish_link(self):
        label = " ".join("".join(self._link_parts).split())
        if (
            self._link_url
            and label
            and len(label) <= 512
            and not _UNSAFE.search(label)
            and len(self.links) < MAX_LINKS
            and not any(link["url"] == self._link_url for link in self.links)
        ):
            self.links.append({"title": label, "url": self._link_url})
        self._link_url = None
        self._link_parts.clear()

    def handle_starttag(self, tag, attrs):
        if self._ignored:
            if tag in _IGNORED:
                self._ignored.append(tag)
            return
        if tag in _IGNORED or tag == "hr":
            self._flush()
            self._kind = ""
            self.blocks.append(("boundary", ""))
            if tag in _IGNORED:
                self._ignored.append(tag)
        elif tag in _BLOCKS:
            self._flush()
            classes = (dict(attrs).get("class") or "").split()
            self._kind = "metadata" if {"p-id", "date"}.intersection(classes) else tag
        elif tag == "br":
            self._flush(end_link=False)
            if self._link_url:
                self._link_parts.append(" ")
        elif tag == "a":
            self._finish_link()
            self._link_url = _safe_url(dict(attrs).get("href"))

    def handle_endtag(self, tag):
        if self._ignored:
            if tag == self._ignored[-1]:
                self._ignored.pop()
        elif tag in _BLOCKS:
            self._flush()
            self._kind = ""
        elif tag == "a":
            self._finish_link()

    def handle_data(self, data):
        if not self._ignored:
            self._parts.append(data)
            if self._link_url:
                self._link_parts.append(data)

    def finish(self):
        self.close()
        self._flush()
        return self.blocks


def _is_body(kind, text):
    return (
        bool(text)
        and kind not in _HEADINGS | {"metadata", "li", "boundary"}
        and not (
            _LABEL.fullmatch(text)
            or _METADATA.match(text)
            or _OTHER_SECTION.match(text)
            or _EXTENDED_LABEL.fullmatch(text)
        )
    )


def _extended_label(text: str) -> tuple[str, str] | None:
    match = _EXTENDED_LABEL.fullmatch(text)
    if not match:
        return None
    label = match[1].lower()
    if label.endswith("safety advice"):
        field = "safety_advice"
    elif label in {"warning details", "details"}:
        field = "details"
    elif label == "next issue":
        field = "next_issue"
    else:
        field = "validity_period"
    return field, match[2] or ""


def _section_boundary(kind: str, text: str) -> bool:
    return bool(
        kind in _HEADINGS
        or kind in {"metadata", "boundary"}
        or _LABEL.fullmatch(text)
        or _extended_label(text)
        or _METADATA.match(text)
        or _OTHER_SECTION.match(text)
        or text.casefold().startswith("for more emergency information,")
    )


def _section_text(blocks: list[tuple[str, str]], index: int, value: str) -> str:
    parts = [value] if value else []
    length = len(value)
    for position in range(index + 1, len(blocks)):
        kind, text = blocks[position]
        if _section_boundary(kind, text):
            break
        if text:
            length += len(text) + bool(parts)
            if length > MAX_FIELD_LENGTH:
                return ""
            parts.append(text)
    return "\n".join(parts)


def _flood_details(blocks: list[tuple[str, str]], index: int) -> str:
    """Read the documented flood narrative and river subsections, not tables."""
    parts = []
    length = 0
    for position in range(index + 1, len(blocks)):
        kind, text = blocks[position]
        river_heading = (
            kind in {"h3", "h4"}
            and text.endswith(":")
            and _FLOOD_HEADING.search(text)
            and not (
                _OTHER_SECTION.match(text)
                or _extended_label(text)
                or _LABEL.fullmatch(text)
            )
        )
        if not river_heading:
            if _section_boundary(kind, text):
                break
            if kind not in {"p", "div", "li", ""} or not text:
                continue
        length += len(text) + bool(parts)
        if length > MAX_FIELD_LENGTH:
            return ""
        parts.append(text)
    # Do not expose an empty river heading as substantive details.
    return "\n".join(parts) if any(not part.endswith(":") for part in parts) else ""


def parse_warning_bulletin(
    payload: object,
) -> dict[str, str | int | list[dict[str, str]]]:
    """Read explicit fields, links and documented flood narrative sections."""
    if not isinstance(payload, dict) or not isinstance(
        data := payload.get("data"), dict
    ):
        return {}
    message = data.get("message")
    if not isinstance(message, str) or not message.strip():
        return {}
    links = []
    if re.search(r"<[a-zA-Z!/]", message):
        parser = _BulletinHTMLParser()
        try:
            parser.feed(message)
            blocks = parser.finish()
            links = parser.links
        except (ValueError, AssertionError):
            return {}
    else:
        blocks = [
            ("boundary", "")
            if len(text) > MAX_FIELD_LENGTH or _UNSAFE.search(text)
            else ("", text)
            for line in message.splitlines()
            if (text := " ".join(line.split()))
        ]

    fields = {}
    summary_label_seen = False
    flood_summary_index = None
    for index, (kind, text) in enumerate(blocks):
        label = _LABEL.fullmatch(text)
        if label is None or kind in {"metadata", "li", "boundary"}:
            continue
        field = (
            "weather_situation"
            if label[1].lower() == "weather situation"
            else "summary"
        )
        summary_label_seen |= field == "summary"
        value = label[2] or ""
        if not value and index + 1 < len(blocks):
            next_kind, next_text = blocks[index + 1]
            if _is_body(next_kind, next_text):
                value = next_text
        if value and len(value) <= MAX_FIELD_LENGTH:
            fields.setdefault(field, value)

    if not summary_label_seen and data.get("type") in ("flood_warning", "flood_watch"):
        title_seen = False
        for index, (kind, text) in enumerate(blocks):
            if kind in _HEADINGS:
                if title_seen:
                    break
                title_seen = kind in {"h1", "h2"} and "flood" in text.casefold()
            elif title_seen:
                if (
                    kind == "boundary"
                    or _LABEL.fullmatch(text)
                    or _OTHER_SECTION.match(text)
                ):
                    break
                if kind == "p" and _is_body(kind, text):
                    if len(text) <= MAX_FIELD_LENGTH:
                        fields["summary"] = text
                        flood_summary_index = index
                    break
    details_seen = False
    for index, (kind, text) in enumerate(blocks):
        number = _WARNING_NUMBER.fullmatch(text)
        if number and kind not in {"boundary", "li"}:
            fields.setdefault("warning_number", int(number[1]))
        labelled = _extended_label(text)
        if labelled is None or kind in {"metadata", "li", "boundary"}:
            continue
        field, value = labelled
        details_seen |= field == "details"
        if field in fields:
            continue
        value = _section_text(blocks, index, value)
        if value and len(value) <= MAX_FIELD_LENGTH:
            fields[field] = value
    if flood_summary_index is not None and not details_seen:
        details = _flood_details(blocks, flood_summary_index)
        if details and len(details) <= MAX_FIELD_LENGTH:
            fields["details"] = details
    if links:
        fields["reference_links"] = links
    url = _public_warning_url(data.get("warning_url"), data.get("id"))
    if url is None:
        for link in links:
            url = _public_warning_url(link["url"], data.get("id"))
            if url is not None:
                break
    if url is not None:
        fields["warning_url"] = url
    return fields
