"""Offline bulletin parsing tests using synthetic content only."""

import sys
from pathlib import Path

import pytest

# Match the HA-independent import pattern used by the Stage 1 tests.
PYBOM_ROOT = (
    Path(__file__).resolve().parents[1] / "custom_components/bureau_of_meteorology"
)
if str(PYBOM_ROOT) not in sys.path:
    sys.path.insert(0, str(PYBOM_ROOT))

from PyBoM.warning_parser import parse_warning_bulletin


def bulletin(message, warning_type="severe_thunderstorm_warning"):
    """Build a synthetic envelope matching the Stage 1 response contract."""
    return {
        "metadata": {},
        "data": {
            "id": "TEST_IDQ00000",
            "type": warning_type,
            "message": message,
        },
    }


def test_extended_sections_and_reference_links():
    message = (
        "<h2>Severe Weather Warning</h2>"
        "<p>Warning Number: 7</p><p>Summary: Wind expected.</p>"
        "<h3>Warning Details</h3><p>First paragraph.</p><p>Second paragraph.</p>"
        "<h3>Safety Advice</h3><p>Follow these instructions:</p>"
        "<ul><li>Stay indoors.</li><li>Keep away from windows.</li></ul>"
        "<h3>Next Issue</h3><p>Tomorrow morning.</p>"
        "<p>Validity Period: Until tomorrow evening.</p>"
        "<h3>Reference Links</h3>"
        '<a href="https://example.invalid/advice">More <b>advice</b></a>'
        '<a href="https://example.invalid/advice">Duplicate</a>'
        "<h3>Latest River Heights</h3><table><tr><td>99.0</td></tr></table>"
    )
    assert parse_warning_bulletin(bulletin(message)) == {
        "summary": "Wind expected.",
        "warning_number": 7,
        "details": "First paragraph.\nSecond paragraph.",
        "safety_advice": "Follow these instructions:\nStay indoors.\nKeep away from windows.",
        "next_issue": "Tomorrow morning.",
        "validity_period": "Until tomorrow evening.",
        "reference_links": [
            {"title": "More advice", "url": "https://example.invalid/advice"}
        ],
    }


@pytest.mark.parametrize(
    "label",
    [
        "Warning Details",
        "Details",
        "Safety Advice",
        "Flood Safety Advice",
        "Next Issue",
        "Validity Period",
        "Validity",
        "Valid for",
    ],
)
def test_missing_extended_values_are_omitted(label):
    message = f"<h3>{label}:</h3><h3>Unrelated</h3><p>Not this field.</p>"
    assert parse_warning_bulletin(bulletin(message)) == {}


@pytest.mark.parametrize("number", ["-1", "3.5", "three", "1 of 3", "", "1234567890"])
def test_invalid_warning_numbers_are_omitted(number):
    assert parse_warning_bulletin(bulletin(f"Warning Number: {number}")) == {}


def test_plain_text_extended_fields():
    message = (
        "Warning Number: 12\nDetails: First.\nSecond.\nSafety Advice: Stay safe.\n"
        "Next Issue: Tomorrow.\nValidity: Until Friday."
    )
    assert parse_warning_bulletin(bulletin(message)) == {
        "warning_number": 12,
        "details": "First.\nSecond.",
        "safety_advice": "Stay safe.",
        "next_issue": "Tomorrow.",
        "validity_period": "Until Friday.",
    }


@pytest.mark.parametrize(
    "separator",
    [
        "<table><tr><td>99</td></tr></table>",
        "<hr>",
        "<script>Hidden</script>",
        "<h3>Unknown heading</h3>",
    ],
)
def test_extended_section_stops_at_boundary(separator):
    message = f"<h3>Details</h3><p>Keep.</p>{separator}<p>Do not include.</p>"
    assert parse_warning_bulletin(bulletin(message)) == {"details": "Keep."}


@pytest.mark.parametrize(
    "url",
    [
        "javascript:alert(1)",
        "data:text/html;base64,AAAA",
        "https://example.invalid/data:image/png;base64,AAAA",
        "//example.invalid",
        "/relative",
        "https://user@example.invalid",
        "https://example.invalid:9999",
        "https://example.invalid:bad",
        "https://example.invalid/a b",
        "https://example.invalid\\evil",
        "https://[bad",
        "ftp://example.invalid",
    ],
)
def test_unsafe_reference_links_omitted(url):
    assert (
        parse_warning_bulletin(bulletin(f'<p><a href="{url}">Reference</a></p>')) == {}
    )


def test_hidden_links_and_image_links_without_text_ignored():
    message = (
        '<table><a href="https://example.invalid/a">Hidden table</a></table>'
        '<script><a href="https://example.invalid/b">Hidden script</a></script>'
        '<a href="https://example.invalid/image"><img src="image.png"></a>'
    )
    assert parse_warning_bulletin(bulletin(message)) == {}


@pytest.mark.parametrize(
    "url",
    [
        "https://www.bom.gov.au/warning/flood-warning/IDQ00000",
        "https://bom.gov.au/warning/flood-warning/IDQ00000/",
    ],
)
def test_explicit_matching_warning_url(url):
    payload = bulletin("Summary: Test.")
    payload["data"]["warning_url"] = url
    assert parse_warning_bulletin(payload) == {"summary": "Test.", "warning_url": url}


@pytest.mark.parametrize(
    "url",
    [
        "https://www.bom.gov.au/warning/flood-warning/IDQ00001",
        "https://bom.gov.au.example.invalid/warning/flood-warning/IDQ00000",
        "http://www.bom.gov.au/warning/flood-warning/IDQ00000",
        "https://www.bom.gov.au/qld/warnings/",
        "https://www.bom.gov.au/warning/flood-warning/IDQ00000?redirect=example.invalid",
        "https://api.weather.bom.gov.au/v1/warnings/TEST_IDQ00000",
    ],
)
def test_no_guessing_warning_url(url):
    payload = bulletin("Summary: Test.")
    payload["data"]["warning_url"] = url
    assert parse_warning_bulletin(payload) == {"summary": "Test."}


def test_warning_url_from_matching_anchor():
    url = "https://www.bom.gov.au/warning/flood-warning/IDQ00000"
    payload = bulletin(f'<a href="{url}">Full bulletin</a>')
    assert parse_warning_bulletin(payload) == {
        "warning_url": url,
        "reference_links": [{"title": "Full bulletin", "url": url}],
    }


def test_explicit_details_override_flood_fallback():
    message = (
        "<h2>Flood Warning</h2><p>Summary lead.</p><p>Other content.</p>"
        "<h3>Details</h3><p>Explicit details.</p>"
    )
    assert parse_warning_bulletin(bulletin(message, "flood_warning")) == {
        "summary": "Summary lead.",
        "details": "Explicit details.",
    }


def test_flood_details_stop_before_observations():
    message = (
        "<h2>Flood Warning</h2><p>Summary lead.</p><p>Water rising.</p>"
        "<h3>Example River:</h3><p>More information.</p>"
        "<h3>Latest River Heights:</h3><table><tr><td>2.0</td></tr></table>"
    )
    assert parse_warning_bulletin(bulletin(message, "flood_warning")) == {
        "summary": "Summary lead.",
        "details": "Water rising.\nExample River:\nMore information.",
    }


def test_extended_resource_limits():
    message = "<h3>Details</h3><p>" + "x" * 5000 + "</p><p>" + "y" * 5000 + "</p>"
    message += "<h3>Reference Links</h3>" + "".join(
        f'<a href="https://example.invalid/{i}">Link {i}</a>' for i in range(40)
    )
    result = parse_warning_bulletin(bulletin(message))
    assert "details" not in result
    assert len(result["reference_links"]) == 32
    assert result["reference_links"][-1]["title"] == "Link 31"


def test_insecure_reference_link_omitted():
    message = '<a href="http://example.invalid">Link</a>'
    assert parse_warning_bulletin(bulletin(message)) == {}


def test_navigation_links_not_published():
    message = (
        "<h3>Details</h3><p>Keep.</p>"
        '<nav><a href="https://example.invalid/menu">Menu</a></nav>'
        "<p>Unrelated footer text.</p>"
    )
    assert parse_warning_bulletin(bulletin(message)) == {"details": "Keep."}


def test_multiline_link_preserves_complete_title():
    message = '<a href="https://example.invalid/advice">More<br>advice</a>'
    assert parse_warning_bulletin(bulletin(message)) == {
        "reference_links": [
            {"title": "More advice", "url": "https://example.invalid/advice"}
        ]
    }


def test_exact_field_size_limit():
    message = "<h3>Details</h3><p>" + "x" * 8192 + "</p>"
    assert parse_warning_bulletin(bulletin(message)) == {"details": "x" * 8192}
