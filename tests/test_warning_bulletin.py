"""Test bulletin parsing with synthetic HTML based on observed BOM structures."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest

from custom_components.bureau_of_meteorology.PyBoM.warning_bulletin import (
    WARNING_DETAIL_TIMEOUT,
    WARNING_DETAIL_URL,
    WarningBulletinError,
    async_get_warning_bulletin,
    parse_warning_bulletin,
)

WARNING_ID = "IDQ20835"


def payload(kind="flood_warning", message="<h3>Summary</h3><p>Example.</p>", **extra):
    return {"data": {"id": WARNING_ID, "type": kind, "message": message, **extra}}


def parse(kind, message):
    return parse_warning_bulletin(payload(kind, message), WARNING_ID)


def test_flood_summary_multiple_paragraphs():
    result = parse(
        "flood_warning",
        """
        <h2>Flood Warning</h2><h3>at Example</h3><p class="date">Issued at noon</p>
        <p>Flood Warning Number: 5</p><p>MINOR FLOODING</p><p>Rainfall &amp; rises.</p>
        <h3>River location:</h3><p>River details</p><h3>Safety Advice:</h3><p>Advice</p>
        <h3>Latest River Heights:</h3><table><tr><td>2 m</td></tr></table>
    """,
    )
    assert result["summary"] == "MINOR FLOODING\n\nRainfall & rises."
    assert "weather_situation" not in result
    assert "images" not in result


def test_marine_retains_multiple_periods_and_cancellations():
    result = parse(
        "marine_wind_warning",
        """
        <p class="date">Issued today</p><h3 class="warning">Wednesday</h3>
        <p><b>Strong Wind Warning</b> for:<br/>Example Coast</p>
        <p><b>Cancellation</b> for Other Coast</p><h3 class="warning">Thursday</h3>
        <p>Strong Wind Warning for New Coast</p><p class="dt">Next issue</p>
        <p class="notice">Check the latest forecast</p>
    """,
    )
    assert result["summary"] == (
        "Wednesday\n\nStrong Wind Warning for: Example Coast"
        "\n\nCancellation for Other Coast\n\nThursday\n\nStrong Wind Warning for New Coast"
    )
    assert "weather_situation" not in result


def test_fire_weather_situation_excludes_boilerplate():
    result = parse(
        "fire_weather_warning",
        """
        <p class="dt">Safety information</p><ul><li>Advice</li></ul>
        <h3 class="day">Wednesday:</h3><p><b>Extreme Fire Danger</b><br/>Example District</p>
        <h3>Weather Situation:</h3><p class="plane">Hot and dry.</p>
        <p class="sl">For information on preparing for bushfires</p><p class="dt">Next issue</p>
    """,
    )
    assert result["summary"] == "Wednesday:\n\nExtreme Fire Danger Example District"
    assert result["weather_situation"] == "Hot and dry."


def test_heatwave_ignores_images_and_retains_severities():
    html = """<h3>Valid for Wednesday to Friday</h3>
        <p><b>Extreme Heatwave Warning for: </b>District A</p>
        <p><b>Severe Heatwave Warning for: </b>District B</p>"""
    for day in range(4):
        html += f'<p><b>Heatwave Situation for day {day}</b></p><p><img src="data:image/png;base64,AAAA" alt=""/></p>'
    html += "<h3>Safety Advice</h3><p>Advice</p><h3>Weather Situation</h3><p>Hot.<br/>Dry.</p><p>The next heatwave warning will be issued tomorrow</p>"
    result = parse("heatwave_warning", html)
    assert result["summary"] == (
        "Valid for Wednesday to Friday\n\nExtreme Heatwave Warning for: District A"
        "\n\nSevere Heatwave Warning for: District B"
    )
    assert result["weather_situation"] == "Hot. Dry."
    assert "images" not in result
    assert "image_url" not in result
    assert "AAAA" not in repr(result)
    assert "bulletin_text" not in result


def test_unknown_type_only_explicit_sections():
    result = parse(
        "unverified_warning",
        "<p>Unclassified text</p><h3>Weather Situation</h3><p>Rain.</p><h3>Safety Advice</h3><p>Advice</p>",
    )
    assert "summary" not in result
    assert result["weather_situation"] == "Rain."


def test_explicit_summary_and_bom_url():
    result = parse_warning_bulletin(
        payload(
            "unknown",
            "<h3>Warning Summary:</h3><p>Summary.</p>",
            warning_url="https://www.bom.gov.au/warning/example",
        ),
        WARNING_ID,
    )
    assert result["summary"] == "Summary."
    assert result["warning_url"] == "https://www.bom.gov.au/warning/example"


@pytest.mark.parametrize(
    "source",
    [
        "https://www.bom.gov.au/map.png",
        "data:image/png;base64,AAAA",
        "javascript:alert(1)",
    ],
)
def test_images_are_ignored(source):
    result = parse(
        "unknown", f'<h3>Summary</h3><p>Before <img src="{source}" alt="Map">after.</p>'
    )
    assert result == {"issue_time": None, "summary": "Before after."}


@pytest.mark.parametrize(
    "url",
    [
        None,
        "",
        "http://bom.gov.au/warning",
        "https://bom.gov.au.example.com/warning",
        "https://user@bom.gov.au/warning",
        "https://bom.gov.au:bad/warning",
        "/warning/example",
    ],
)
def test_missing_or_invalid_warning_url_is_omitted(url):
    result = parse_warning_bulletin(payload(warning_url=url), WARNING_ID)
    assert "warning_url" not in result


def test_empty_optional_sections_are_omitted():
    result = parse(
        "unknown", "<h3>Summary</h3><p> </p><h3>Weather Situation</h3><p> </p>"
    )
    assert result == {"issue_time": None}


def test_script_and_style_are_not_extracted():
    result = parse(
        "unknown",
        "<h3>Summary</h3><p>Safe<script>bad()</script><style>bad</style> text</p>",
    )
    assert result["summary"] == "Safe text"


def test_legacy_array_exact_id():
    first = {"id": "OTHER", "message": "wrong"}
    target = payload()["data"]
    assert (
        parse_warning_bulletin({"data": [first, target]}, WARNING_ID)["summary"]
        == "Example."
    )


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        {"data": {}},
        {"data": []},
        {"data": [{"id": "OTHER"}]},
        {"data": [{"id": WARNING_ID}, {"id": WARNING_ID}]},
        {"data": {"id": WARNING_ID, "message": None}},
        {"data": {"id": WARNING_ID, "message": " "}},
    ],
)
def test_invalid_response(bad):
    with pytest.raises(WarningBulletinError):
        parse_warning_bulletin(bad, WARNING_ID)


def session_for(data=None, status=200):
    session = MagicMock(spec=aiohttp.ClientSession)
    response = AsyncMock()
    response.status = status
    response.json.return_value = data
    session.get.return_value.__aenter__.return_value = response
    return session, response


@pytest.mark.asyncio
async def test_http_uses_existing_session():
    session, _ = session_for(payload(issue_time="2026-12-01T00:00:00Z"))
    result = await async_get_warning_bulletin(session, WARNING_ID)
    assert result["issue_time"] == "2026-12-01T00:00:00Z"
    session.get.assert_called_once_with(
        WARNING_DETAIL_URL + WARNING_ID,
        timeout=WARNING_DETAIL_TIMEOUT,
        headers={"Accept": "application/json"},
        allow_redirects=False,
    )
    session.close.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [302, 404, 429, 500])
async def test_http_failure(status):
    session, response = session_for(status=status)
    with pytest.raises(WarningBulletinError, match=str(status)):
        await async_get_warning_bulletin(session, WARNING_ID)
    response.json.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [aiohttp.ClientConnectionError(), TimeoutError(), ValueError()]
)
async def test_request_failure(error):
    session, response = session_for()
    response.json.side_effect = error
    with pytest.raises(WarningBulletinError):
        await async_get_warning_bulletin(session, WARNING_ID)


@pytest.mark.asyncio
async def test_cancellation_propagates():
    session, response = session_for()
    response.json.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await async_get_warning_bulletin(session, WARNING_ID)


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["", "../warning", "abc?x=1", "a/b", None])
async def test_invalid_id(invalid):
    session, _ = session_for()
    with pytest.raises(WarningBulletinError):
        await async_get_warning_bulletin(session, invalid)
    session.get.assert_not_called()


def test_parser_failure_is_a_bulletin_error(monkeypatch):
    from custom_components.bureau_of_meteorology.PyBoM import warning_bulletin

    monkeypatch.setattr(
        warning_bulletin._BulletinParser,
        "feed",
        MagicMock(side_effect=ValueError("invalid HTML")),
    )  # noqa: SLF001
    with pytest.raises(WarningBulletinError, match="Invalid warning bulletin HTML"):
        parse("unknown", "<p>Example</p>")


def test_full_flood_sections_and_observations():
    result = parse(
        "flood_warning",
        """
        <h2>Flood Warning</h2><p>Flood Warning Number: 5</p>
        <p>Flooding is occurring.</p><p>River levels are rising.</p>
        <h3>Example River:</h3><p class="sl">Flooding is easing.</p>
        <p>Further rises are possible.</p>
        <h3>Second River:</h3><p>Flooding is occurring.</p><p>Levels are steady.</p>
        <h3>Safety Advice:</h3><p><ul><li>Avoid floodwater.</li>
        <li>Visit <a href="http://ses.example.gov.au">SES</a>
        <p>Call for emergency assistance.</p></ul>
        <h3>Next Issue:</h3><p>This is a final warning. No further warnings will be issued.</p>
        <h3>Latest River Heights:</h3><table><thead><tr><th>Location</th>
        <th>River Height</th><th>Tendency</th><th>Time of Observation</th></tr></thead>
        <tbody><tr><td>Gauge A</td><td>2.34 m</td><td>Falling</td>
        <td>7:05&nbsp;am&nbsp;Mon&nbsp;30/11/26</td></tr>
        <tr><td>Gauge B</td><td>75.29 mAHD</td><td>Steady</td><td>8 am</td></tr>
        <tr><td>Gauge C</td><td></td><td></td><td></td></tr></tbody></table>
        <p>Visit <a href="https://www.bom.gov.au/flood">BOM</a>.</p>
        """,
    )
    assert result == {
        "issue_time": None,
        "summary": "Flooding is occurring.\n\nRiver levels are rising.",
        "details": "Example River:\n\nFlooding is easing.\n\nFurther rises are possible.\n\nSecond River:\n\nLevels are steady.",
        "safety_advice": "Avoid floodwater.\n\nVisit SES\n\nCall for emergency assistance.",
        "next_issue": "This is a final warning. No further warnings will be issued.",
        "warning_number": 5,
        "river_heights": [
            {
                "location": "Gauge A",
                "height": 2.34,
                "unit": "m",
                "tendency": "Falling",
                "observation_time": "7:05 am Mon 30/11/26",
            },
            {
                "location": "Gauge B",
                "height": 75.29,
                "unit": "mAHD",
                "tendency": "Steady",
                "observation_time": "8 am",
            },
        ],
        "reference_links": [
            {"title": "SES", "url": "http://ses.example.gov.au"},
            {"title": "BOM", "url": "https://www.bom.gov.au/flood"},
        ],
    }


def test_marine_validity_next_issue_and_reference():
    result = parse(
        "marine_wind_warning",
        """
        <p class="date">Issued at 10 am<br/>for the period until midnight Thursday.</p>
        <h3 class="warning">Wind Warnings for Wednesday</h3><p>Strong Wind Warning</p>
        <p class="dt">The next marine wind warning summary will be issued by 4 pm.</p>
        <p class="notice">Check the <a href="http://www.bom.gov.au/forecast">forecast</a>.</p>
    """,
    )
    assert result["validity_period"] == "for the period until midnight Thursday."
    assert (
        result["next_issue"]
        == "The next marine wind warning summary will be issued by 4 pm."
    )
    assert result["reference_links"] == [
        {"title": "forecast", "url": "http://www.bom.gov.au/forecast"}
    ]
    assert (
        not {"river_heights", "warning_number", "safety_advice", "details"}
        & result.keys()
    )


def test_heatwave_safety_links_and_unlabelled_next_issue():
    result = parse(
        "heatwave_warning",
        """
        <h3>Valid for Friday to Sunday</h3><p>Severe Heatwave Warning for: District</p>
        <h3>Safety Advice</h3><ul><li>Keep cool.</li><li>Check on others.</li></ul>
        <p>For further safety information visit <a href="https://health.example.gov.au">Health</a>.</p>
        <h3>Weather Situation</h3><p>Hot and dry.</p>
        <p>The next heatwave warning will be issued tomorrow.</p>
    """,
    )
    assert (
        result["safety_advice"]
        == "Keep cool.\n\nCheck on others.\n\nFor further safety information visit Health."
    )
    assert result["weather_situation"] == "Hot and dry."
    assert result["validity_period"] == "Valid for Friday to Sunday"
    assert result["next_issue"] == "The next heatwave warning will be issued tomorrow."
    assert "warning_number" not in result
    assert "river_heights" not in result


def test_fire_weather_agency_preamble_and_final_issue():
    result = parse(
        "fire_weather_warning",
        """
        <p class="dt">Issued at noon.</p><p class="dt">The CFA advises that you:</p>
        <ul class="dot"><li>Action your plan.</li><li>Monitor conditions.</li></ul>
        <h3 class="day">For the rest of Friday:</h3><p>Extreme Fire Danger.</p>
        <h3>Weather Situation</h3><p class="plane">Hot.</p>
        <p class="sl">For information on preparing for bushfires go to <a href="http://cfa.example.gov.au">CFA</a>.</p>
        <p class="dt">No further warnings will be issued for this event.</p>
    """,
    )
    assert (
        result["safety_advice"]
        == "The CFA advises that you:\n\nAction your plan.\n\nMonitor conditions.\n\nFor information on preparing for bushfires go to CFA."
    )
    assert result["weather_situation"] == "Hot."
    assert result["validity_period"] == "For the rest of Friday:"
    assert result["next_issue"] == "No further warnings will be issued for this event."


def test_unknown_type_explicit_sections_and_duplicate_summary():
    result = parse(
        "unknown",
        """
        <h3>Summary</h3><p>Heavy rain.</p><h3>Details</h3><p>Heavy rain.</p><p>Local impacts.</p>
        <h3>Safety Advice</h3><p>Stay informed.</p><h3>Next Issue</h3><p>At noon.</p>
        <h3>Validity Period</h3><p>Until Friday.</p>
    """,
    )
    assert result["details"] == "Local impacts."
    assert result["safety_advice"] == "Stay informed."
    assert result["next_issue"] == "At noon."
    assert result["validity_period"] == "Until Friday."


def test_empty_optional_fields_and_unrecognized_tables():
    result = parse(
        "flood_warning",
        """
        <p>Flood Warning Number: unknown</p><h3>Safety Advice</h3><p> </p>
        <h3>Next Issue</h3><p></p><h3>Validity Period</h3><p> </p>
        <h3>Details</h3><p> </p><table><tr><td>1.5 m</td></tr></table>
        <p><a href="javascript:alert(1)">Ignore</a></p>
    """,
    )
    assert (
        not {
            "warning_number",
            "river_heights",
            "reference_links",
            "safety_advice",
            "next_issue",
            "validity_period",
        }
        & result.keys()
    )


def test_river_rows_by_header_order_and_malformed_values():
    result = parse(
        "unknown",
        """
        <table><tr><th>Tendency</th><th>Time of Observation</th><th>Location</th><th>River Height</th></tr>
        <tr><td></td><td></td><td>Gauge A</td><td>-0.12 m</td></tr>
        <tr><td>Steady</td><td>Today</td><td>Gauge B</td><td>NaN m</td></tr>
        <tr><td>Steady</td><td>Today</td><td>Gauge C</td><td>Unknown</td></tr>
        <tr><td>Broken</td><td>Today</td></tr></table><h3>Summary</h3><p>Flooding.</p>
    """,
    )
    assert result["river_heights"] == [
        {"location": "Gauge A", "height": -0.12, "unit": "m"}
    ]
    assert result["summary"] == "Flooding."


def test_no_valid_river_observations_omits_field():
    result = parse(
        "flood_warning",
        """
        <table><tr><th>Location</th><th>River Height</th><th>Tendency</th><th>Time of Observation</th></tr>
        <tr><td>Gauge A</td><td></td><td></td><td></td></tr></table>
        <h3>Summary</h3><p>Flooding.</p>
    """,
    )
    assert "river_heights" not in result
    assert result["summary"] == "Flooding."


@pytest.mark.parametrize(
    "url",
    [
        "javascript:alert(1)",
        "data:text/html,abc",
        "//example.gov.au",
        "https://user@example.gov.au",
        "https://example.gov.au:bad",
        "https://example.gov.au/a b",
        "mailto:example@example.gov.au",
    ],
)
def test_unsafe_reference_link_is_omitted(url):
    result = parse("unknown", f'<p><a href="{url}">Link</a></p>')
    assert "reference_links" not in result


def test_reference_links_deduplicated_and_images_ignored():
    result = parse(
        "unknown",
        """
        <a href="https://example.gov.au">First <b>label</b></a>
        <a href="https://example.gov.au">Duplicate</a>
        <a href="https://example.gov.au/map.png"><img src="data:image/png;base64,AAAA"/></a>
        <script><a href="https://evil.example">Hidden</a></script>
    """,
    )
    assert result == {
        "issue_time": None,
        "reference_links": [{"title": "First label", "url": "https://example.gov.au"}],
    }


def test_empty_regional_headings_do_not_create_details():
    result = parse(
        "flood_warning",
        """
        <p>Flood Warning Number: 1</p><p>Flooding.</p>
        <h3>Example River:</h3><p> </p><h3>Other River:</h3><p>Flooding.</p>
        <h3>Safety Advice</h3><p>Stay informed.</p>
    """,
    )
    assert "details" not in result
    assert result["safety_advice"] == "Stay informed."
