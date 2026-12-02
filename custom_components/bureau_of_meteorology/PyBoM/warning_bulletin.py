"""Retrieve and parse individual BOM HTML warning bulletins."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from html.parser import HTMLParser
import re
from typing import TypedDict
from urllib.parse import urlsplit

import aiohttp

WARNING_DETAIL_URL = "https://api.weather.bom.gov.au/v1/warnings/"
WARNING_DETAIL_TIMEOUT = aiohttp.ClientTimeout(total=10)
_WARNING_ID = re.compile(r"[A-Za-z0-9_-]+")
_HEADINGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_BLOCKS = _HEADINGS | {"p", "li"}
_IGNORED = {"script", "style", "template", "iframe", "object", "svg"}


class WarningBulletinError(Exception):
    """An individual warning bulletin could not be retrieved or parsed."""


class RiverHeight(TypedDict, total=False):
    """River observation using the units and local time supplied by BOM."""

    location: str
    height: float
    unit: str
    tendency: str
    observation_time: str


class ReferenceLink(TypedDict):
    """A labelled web reference from the bulletin."""

    title: str
    url: str


class WarningFields(TypedDict, total=False):
    """Optional public bulletin fields, never raw HTML or images."""

    summary: str
    weather_situation: str
    details: str
    safety_advice: str
    next_issue: str
    warning_number: int
    validity_period: str
    river_heights: list[RiverHeight]
    reference_links: list[ReferenceLink]
    warning_url: str


class WarningBulletin(WarningFields):
    """Normalized bulletin with revision metadata for the enrichment layer."""

    issue_time: str | None


PUBLIC_FIELDS = tuple(WarningFields.__annotations__)


@dataclass(frozen=True)
class _Block:
    tag: str
    classes: tuple[str, ...]
    text: str


def _text(value: object) -> str | None:
    """Normalize optional strings."""
    return value.strip() or None if isinstance(value, str) else None


def _web_url(value: object) -> str | None:
    """Accept absolute web references; do not follow or rewrite links."""
    value = _text(value)
    if value is None or "\\" in value or any(c.isspace() or ord(c) < 32 for c in value):
        return None
    try:
        parsed = urlsplit(value)
        if (
            parsed.scheme in {"http", "https"}
            and parsed.hostname
            and parsed.username is None
            and parsed.password is None
            and parsed.port in (None, 80, 443)
        ):
            return value
    except ValueError:
        return None
    return None


def _bom_url(value: object) -> str | None:
    """Accept absolute HTTPS BOM warning URLs only."""
    url = _web_url(value)
    if url is not None:
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        if (
            parsed.scheme == "https"
            and (host == "bom.gov.au" or host.endswith(".bom.gov.au"))
            and parsed.port in (None, 443)
        ):
            return url
    return None


class _BulletinParser(HTMLParser):
    """Collect text blocks without executing HTML."""

    def __init__(self) -> None:
        """Initialize the parser state."""
        super().__init__(convert_charrefs=True)
        self.blocks: list[_Block] = []
        self._tag: str | None = None
        self._classes: tuple[str, ...] = ()
        self._parts: list[str] = []
        self._ignored: list[str] = []
        self.links: list[ReferenceLink] = []
        self._link_url: str | None = None
        self._link_parts: list[str] = []
        self.tables: list[list[list[str]]] = []
        self._table: list[list[str]] | None = None
        self._row: list[str] | None = None
        self._cell: list[str] | None = None
        self._table_depth = 0

    def _finish_link(self) -> None:
        title = " ".join("".join(self._link_parts).split())
        if self._link_url and title:
            self.links.append({"title": title, "url": self._link_url})
        self._link_url = None
        self._link_parts = []

    def _finish_cell(self) -> None:
        if self._row is not None and self._cell is not None:
            self._row.append(" ".join("".join(self._cell).split()))
        self._cell = None

    def _finish_row(self) -> None:
        self._finish_cell()
        if self._table is not None and self._row:
            self._table.append(self._row)
        self._row = None

    def _finish_table(self) -> None:
        self._finish_row()
        if self._table:
            self.tables.append(self._table)
        self._table = None

    def _flush(self) -> None:
        text = " ".join("".join(self._parts).split())
        if self._tag and text:
            self.blocks.append(_Block(self._tag, self._classes, text))
        self._tag = None
        self._classes = ()
        self._parts = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Collect heading and paragraph information."""
        if tag in _IGNORED:
            self._ignored.append(tag)
            return
        if self._ignored or tag == "img":
            return
        attributes = dict(attrs)
        if tag == "a":
            self._finish_link()
            self._link_url = _web_url(attributes.get("href"))
        if tag == "table":
            if self._table_depth == 0:
                self._flush()
                self._table = []
            self._table_depth += 1
            return
        if self._table_depth:
            if self._table_depth == 1:
                if tag == "tr":
                    self._finish_row()
                    self._row = []
                elif tag in {"td", "th"} and self._row is not None:
                    self._finish_cell()
                    self._cell = []
                elif tag == "br" and self._cell is not None:
                    self._cell.append(" ")
            return
        if tag in _BLOCKS:
            self._flush()
            self._tag = tag
            self._classes = tuple((attributes.get("class") or "").split())
        elif tag == "br":
            self._parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        """Finish a text block or ignored element."""
        if self._ignored:
            if tag == self._ignored[-1]:
                self._ignored.pop()
            return
        if tag == "a":
            self._finish_link()
        if self._table_depth:
            if tag == "table":
                self._table_depth -= 1
                if self._table_depth == 0:
                    self._finish_table()
            elif self._table_depth == 1:
                if tag in {"td", "th"}:
                    self._finish_cell()
                elif tag == "tr":
                    self._finish_row()
            return
        if tag == self._tag or tag == "div":
            self._flush()

    def handle_data(self, data: str) -> None:
        """Collect visible text from the current block."""
        if self._ignored:
            return
        if self._link_url:
            self._link_parts.append(data)
        if self._table_depth:
            if self._table_depth == 1 and self._cell is not None:
                self._cell.append(data)
        elif self._tag:
            self._parts.append(data)

    def close(self) -> None:
        """Finish parsing and flush trailing text."""
        super().close()
        self._flush()
        self._finish_link()
        self._finish_table()


def _heading(block: _Block) -> str:
    return block.text.casefold().rstrip(":").strip()


_SAFETY_HEADINGS = {"safety advice", "safety information", "emergency advice"}
_NEXT_HEADINGS = {"next issue", "next warning", "next warning issue"}
_DETAILS_HEADINGS = {"details", "warning details", "detailed warning information"}
_OTHER_HEADINGS = (
    _SAFETY_HEADINGS
    | _NEXT_HEADINGS
    | _DETAILS_HEADINGS
    | {
        "weather situation",
        "latest river heights",
        "summary",
        "warning summary",
        "validity period",
        "reference links",
        "further information",
    }
)
_NEXT_ISSUE = re.compile(
    r"^(?:(?:the )?next (?:[\w -]+ )?warning(?: summary)? (?:will|is)\b|"
    r"no further warnings\b|this is (?:a|the) final warning\b)",
    re.IGNORECASE,
)


def _section(blocks: list[_Block], names: set[str]) -> str | None:
    """Read explicitly labelled sections up to the next heading."""
    selected = []
    active = False
    for block in blocks:
        if block.tag in _HEADINGS:
            active = _heading(block) in names
        elif active and block.tag in {"p", "li"}:
            if names != _NEXT_HEADINGS and _NEXT_ISSUE.match(block.text):
                active = False
            elif names & _SAFETY_HEADINGS:
                selected.append(block.text)
            elif names == _NEXT_HEADINGS:
                selected.append(block.text)
            elif set(block.classes) & {"dt", "notice", "source"} or (
                names == {"weather situation"}
                and (
                    "sl" in block.classes
                    or block.text.casefold().startswith("for information on")
                )
            ):
                active = False
            else:
                selected.append(block.text)
    return "\n\n".join(selected) or None


def _summary(blocks: list[_Block], warning_type: object) -> str | None:
    """Extract source text using rules supported by the captured bulletins."""
    selected: list[str] = []
    if warning_type == "flood_warning":
        active = False
        for block in blocks:
            if block.tag == "p" and block.text.casefold().startswith(
                "flood warning number"
            ):
                active = True
                continue
            if active and block.tag in _HEADINGS:
                break
            if active and block.tag == "p":
                selected.append(block.text)
    elif warning_type in ("marine_wind_warning", "fire_weather_warning"):
        section_class = "warning" if warning_type == "marine_wind_warning" else "day"
        active = False
        for block in blocks:
            if block.tag in _HEADINGS:
                active = section_class in block.classes
                if active:
                    selected.append(block.text)
            elif active and block.tag == "p":
                if set(block.classes) & {"dt", "notice", "sl"}:
                    active = False
                else:
                    selected.append(block.text)
    elif warning_type == "heatwave_warning":
        for block in blocks:
            if block.tag in _HEADINGS and _heading(block).startswith("valid for"):
                selected.append(block.text)
            elif block.tag == "p" and re.match(
                r"^(?:low.intensity|severe|extreme) heatwave warning\b",
                block.text,
                re.I,
            ):
                selected.append(block.text)
    return "\n\n".join(selected) or _section(blocks, {"summary", "warning summary"})


def _details(
    blocks: list[_Block], warning_type: object, summary: str | None
) -> str | None:
    """Extract explicit details or flood-specific regional sections."""
    selected: list[str] = []
    if warning_type == "flood_warning":
        after_number = False
        heading: str | None = None
        for block in blocks:
            if block.tag == "p" and block.text.casefold().startswith(
                "flood warning number"
            ):
                after_number = True
            elif after_number and block.tag in _HEADINGS:
                if _heading(block) in _OTHER_HEADINGS:
                    break
                heading = block.text
            elif heading is not None and block.tag in {"p", "li"}:
                if _NEXT_ISSUE.match(block.text):
                    break
                # Do not publish a heading without any new information.
                if block.text not in (summary or "").split("\n\n"):
                    if heading not in selected:
                        selected.append(heading)
                    selected.append(block.text)
    explicit = _section(blocks, _DETAILS_HEADINGS)
    if explicit:
        selected.extend(explicit.split("\n\n"))
    summary_parts = set((summary or "").split("\n\n"))
    return (
        "\n\n".join(
            dict.fromkeys(part for part in selected if part not in summary_parts)
        )
        or None
    )


def _safety_advice(blocks: list[_Block], warning_type: object) -> str | None:
    """Preserve official advice, including the fire agency's leading list."""
    selected: list[str] = []
    if advice := _section(blocks, _SAFETY_HEADINGS):
        selected.append(advice)
    if warning_type == "fire_weather_warning":
        active = False
        for block in blocks:
            if block.tag in _HEADINGS:
                active = False
            elif (
                block.tag == "p"
                and "dt" in block.classes
                and re.search(r"\badvises\b.*:$", block.text, re.I)
            ):
                active = True
                selected.append(block.text)
            elif active and block.tag == "li":
                selected.append(block.text)
            elif active:
                active = False
            if block.tag == "p" and block.text.casefold().startswith(
                "for information on preparing for bushfires"
            ):
                selected.append(block.text)
    return "\n\n".join(selected) or None


def _next_issue(blocks: list[_Block]) -> str | None:
    """Extract the explicit issue section or the observed standalone notices."""
    return (
        _section(blocks, _NEXT_HEADINGS)
        or "\n\n".join(
            block.text
            for block in blocks
            if block.tag == "p" and _NEXT_ISSUE.match(block.text)
        )
        or None
    )


def _warning_number(blocks: list[_Block]) -> int | None:
    for block in blocks:
        if block.tag == "p" and (
            match := re.fullmatch(
                r"(?:flood )?warning number\s*:\s*([0-9]{1,9})", block.text, re.I
            )
        ):
            return int(match.group(1))
    return None


def _validity_period(blocks: list[_Block], warning_type: object) -> str | None:
    """Return stated validity wording, not a calculated expiry."""
    periods = []
    for block in blocks:
        if block.tag in _HEADINGS and _heading(block).startswith("valid for "):
            periods.append(block.text)
        elif (
            block.tag == "p"
            and "date" in block.classes
            and (match := re.search(r"\bfor the period\s+.+", block.text, re.I))
        ):
            periods.append(match.group())
        elif (
            warning_type == "fire_weather_warning"
            and block.tag in _HEADINGS
            and "day" in block.classes
        ):
            periods.append(block.text)
    return "\n\n".join(periods) or _section(blocks, {"validity period"})


_RIVER_HEADERS = {"location", "river height", "tendency", "time of observation"}
_HEIGHT = re.compile(r"(-?[0-9]{1,10}(?:\.[0-9]{1,10})?)\s*(m(?:AHD)?)", re.I)


def _river_heights(tables: list[list[list[str]]]) -> list[RiverHeight]:
    """Read only recognized river tables; skip malformed or empty readings."""
    result: list[RiverHeight] = []
    for table in tables:
        columns: dict[str, int] = {}
        for row in table:
            normalized = [cell.casefold().strip() for cell in row]
            if len(row) == 4 and set(normalized) == _RIVER_HEADERS:
                columns = {name: index for index, name in enumerate(normalized)}
                continue
            if not columns or len(row) != len(columns):
                continue
            location = row[columns["location"]]
            height = _HEIGHT.fullmatch(row[columns["river height"]])
            if not location or height is None:
                continue
            observation = RiverHeight(
                location=location,
                height=float(height.group(1)),
                unit="mAHD" if height.group(2).casefold() == "mahd" else "m",
            )
            if tendency := row[columns["tendency"]]:
                observation["tendency"] = tendency
            if timestamp := row[columns["time of observation"]]:
                observation["observation_time"] = timestamp
            result.append(observation)
    return result


def _reference_links(links: list[ReferenceLink]) -> list[ReferenceLink]:
    """Preserve the first labelled occurrence of each supplied URL."""
    unique: dict[str, ReferenceLink] = {}
    for link in links:
        unique.setdefault(link["url"], link)
    return list(unique.values())


def parse_warning_bulletin(payload: object, warning_id: str) -> WarningBulletin:
    """Parse the observed data object; accept legacy arrays by exact ID too."""
    if not isinstance(payload, Mapping):
        raise WarningBulletinError("Invalid warning detail response")
    data = payload.get("data")
    candidates = [data] if isinstance(data, Mapping) else data
    if not isinstance(candidates, list):
        raise WarningBulletinError("Invalid warning detail response")
    matches = [
        item
        for item in candidates
        if isinstance(item, Mapping) and item.get("id") == warning_id
    ]
    if len(matches) != 1:
        raise WarningBulletinError("Expected exactly one matching warning")
    detail = matches[0]
    message = _text(detail.get("message"))
    if message is None:
        raise WarningBulletinError("Missing warning bulletin message")
    parser = _BulletinParser()
    try:
        parser.feed(message)
        parser.close()
    except (AssertionError, ValueError) as err:
        raise WarningBulletinError("Invalid warning bulletin HTML") from err
    result = WarningBulletin(issue_time=_text(detail.get("issue_time")))
    if summary := _summary(parser.blocks, detail.get("type")):
        result["summary"] = summary
    if situation := _section(parser.blocks, {"weather situation"}):
        result["weather_situation"] = situation
    if details := _details(parser.blocks, detail.get("type"), result.get("summary")):
        result["details"] = details
    if advice := _safety_advice(parser.blocks, detail.get("type")):
        result["safety_advice"] = advice
    if next_issue := _next_issue(parser.blocks):
        result["next_issue"] = next_issue
    if (number := _warning_number(parser.blocks)) is not None:
        result["warning_number"] = number
    if validity := _validity_period(parser.blocks, detail.get("type")):
        result["validity_period"] = validity
    if heights := _river_heights(parser.tables):
        result["river_heights"] = heights
    if links := _reference_links(parser.links):
        result["reference_links"] = links
    if warning_url := _bom_url(detail.get("warning_url")):
        result["warning_url"] = warning_url
    return result


async def async_get_warning_bulletin(
    session: aiohttp.ClientSession, warning_id: str
) -> WarningBulletin:
    """Retrieve one warning with the caller's session; propagate cancellation."""
    if not isinstance(warning_id, str) or not _WARNING_ID.fullmatch(warning_id):
        raise WarningBulletinError("Invalid warning ID")
    try:
        async with session.get(
            WARNING_DETAIL_URL + warning_id,
            timeout=WARNING_DETAIL_TIMEOUT,
            headers={"Accept": "application/json"},
            allow_redirects=False,
        ) as response:
            if response.status != 200:
                raise WarningBulletinError(
                    f"Warning detail request returned HTTP {response.status}"
                )
            payload = await response.json()
    except (aiohttp.ClientError, TimeoutError, ValueError) as err:
        raise WarningBulletinError("Unable to retrieve warning detail") from err
    return await asyncio.to_thread(parse_warning_bulletin, payload, warning_id)
