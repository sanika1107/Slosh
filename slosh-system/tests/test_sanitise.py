"""Sanitiser rules (R-SAN-1, R-SAN-2, R-DATA-2). All example texts are invented."""
from __future__ import annotations

import pytest

from slosh.sources.sanitise import alphabetic_words, sanitise


def s(text: str, max_chars: int = 500, source: str = "bluesky") -> str:
    return sanitise(text, max_chars, source)


def test_urls_replaced():
    """R-SAN-1 (3): scheme links, www links and scheme-less links with a path."""
    assert s("see https://example.org/a?b=1 now") == "see <url> now"
    assert s("see http://x.io and www.example.com/page too") == "see <url> and <url> too"
    assert s("read news.example.com/2026/11/story-title for more") == "read <url> for more"
    assert s("awww.that is cute") == "awww.that is cute"


def test_email_replaced_and_not_turned_into_handle():
    """R-SAN-1 (4) before (6): an e-mail is not turned into a handle."""
    out = s("write to someone.name+tag@mail.example.com please")
    assert out == "write to <email> please"
    assert "@user" not in out


def test_did_replaced():
    """R-SAN-1 (5)."""
    assert s("follow did:plc:abcdefghijklmnopqrstuvwx today") == "follow <id> today"
    assert s("doc did:web:example.com here") == "doc <id> here"


def test_mentions_and_bare_handles():
    """R-SAN-1 (6)."""
    assert s("thanks @alice.bsky.social and @bob!") == "thanks @user and @user!"
    assert s("ask carol.bsky.social or dave-x.bsky.app") == "ask @user or @user"


def test_controls_and_bidi_removed_emoji_and_hashtags_kept():
    """R-SAN-1 (2): control and bidi characters removed; emoji and hashtags kept."""
    out = s("great\tgame\nlast night\x07 ‮flip⁦ #Sports 🎉")
    assert out == "great game last night flip #Sports 🎉"


def test_nfc_normalisation():
    """R-SAN-1 (1)."""
    assert s("café opens") == "café opens"


def test_whitespace_collapse_and_word_boundary_truncation():
    """R-SAN-1 (7), (8)."""
    assert s("  many    spaces   here ") == "many spaces here"
    out = s("alpha beta gamma delta epsilon", max_chars=17)
    assert out == "alpha beta gamma"


@pytest.mark.parametrize("text", [
    "hello @someone.bsky.social see https://a.b/c and did:plc:zzzzzzzzzzzzzzzzzzzzzzzz mail a@b.co",
    "plain text with #tags and 🎉 emoji",
    "x" * 30 + " " + "y" * 600,
])
def test_idempotent(text):
    """Sanitising twice changes nothing."""
    once = s(text)
    assert s(once) == once
    wiki = s(text, source="wikipedia")
    assert s(wiki, source="wikipedia") == wiki


def test_wikipedia_ips_and_user_links():
    """R-SAN-2."""
    out = s("Reverted edits by [[Special:Contributions/192.0.2.44|192.0.2.44]] ([[User talk:192.0.2.44|talk]]) "
            "to last version by [[User:Example Editor]]", source="wikipedia")
    assert out == "Reverted edits by [[user]] ([[user]]) to last version by [[user]]"
    assert s("undo 203.0.113.9 and 2001:db8::ff00:42:8329", source="wikipedia") == "undo <ip> and <ip>"
    # times and ordinary numbers are not addresses
    assert s("at 12:30:45 on day 3.5", source="wikipedia") == "at 12:30:45 on day 3.5"
    # Bluesky texts are not checked for IP addresses
    assert s("host 203.0.113.9") == "host 203.0.113.9"


def test_no_output_contains_the_original_identifier():
    """R-DATA-2: no identifier survives sanitisation."""
    ids = ["did:plc:qwertyuiopasdfghjklzxcvb", "frank.bsky.social", "https://bsky.app/profile/frank/post/3kx",
           "frank@example.net", "www.example.com/frank"]
    text = "post by " + " and ".join(ids)
    out = s(text)
    for ident in ids:
        assert ident not in out
    for frag in ("did:", "bsky.social", "http", "@example", "www."):
        assert frag not in out


def test_alphabetic_words_ignores_placeholders():
    """Used by too_few_words (R-SAN-3)."""
    assert alphabetic_words("<url> <url> 🎉") == 0
    assert alphabetic_words("@user @user nice") == 1
    assert alphabetic_words("Big win for the team") == 5
