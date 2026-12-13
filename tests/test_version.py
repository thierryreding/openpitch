# SPDX-License-Identifier: GPL-3.0-or-later
"""Calendar versions keep the month's zero (docs/decisions/0034)."""

import re

from openpitch import __version__, calendar_version


def test_the_month_keeps_its_zero():
    assert calendar_version("2027.1.0") == "2027.01.0"
    assert calendar_version("2026.12.1") == "2026.12.1"
    assert calendar_version("2027.3.0.dev0") == "2027.03.0.dev0"
    assert calendar_version("2027.01.2") == "2027.01.2"


def test_other_versions_are_left_alone():
    assert calendar_version("0.1.0.dev0") == "0.1.0.dev0"
    assert calendar_version("0.0.0") == "0.0.0"


def test_the_package_has_a_calendar_version():
    assert re.fullmatch(r"\d{4}\.\d{2}\.\d+(\.dev\d+)?", __version__)
