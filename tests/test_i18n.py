import pytest

from i18n import LANGUAGES, TEXT, default_language


def test_every_language_has_the_same_text_keys():
    assert set(TEXT) == set(LANGUAGES)
    assert set(TEXT["ja"]) == set(TEXT["en"])


@pytest.mark.parametrize(
    "locale, expected",
    [("ja-JP", "ja"), ("ja", "ja"), ("en-US", "en"), ("fr", "en"), (None, "ja")],
)
def test_default_language(locale, expected):
    assert default_language(locale) == expected
