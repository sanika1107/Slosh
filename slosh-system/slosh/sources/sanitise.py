"""Text sanitisation applied before anything is stored or published (R-SAN-1, R-SAN-2).

Order of the rules for every source:
  1. Unicode NFC normalisation
  2. control characters removed (tab and newline become a space), bidirectional overrides removed
  3. links -> <url>
  4. e-mail addresses -> <email>
  5. decentralised identifiers (did:plc:..., did:web:...) -> <id>
  6. at-mentions and bare Bluesky handles -> @user
  then, for the Wikipedia source only, links to user pages -> [[user]] and IP addresses -> <ip>
  7. whitespace collapse
  8. truncation to max_chars at a word boundary (tasks.clean_text)
Hashtags and emoji are kept because they carry topical signal. Sanitising twice changes nothing.
"""
from __future__ import annotations

import ipaddress
import re
import unicodedata

from ..tasks import clean_text

_BIDI = {chr(c) for c in list(range(0x202A, 0x202F)) + list(range(0x2066, 0x206A))}

# Rule 3. The specified patterns are https?://[^ ]+ and www.[^ ]+; \S+ is used instead of [^ ]+ so
# that a link followed by a non-breaking or other Unicode space does not swallow the next words.
# Scheme-less links with a path (e.g. "example.com/2026/story...", as Bluesky clients write link
# text) are replaced too, because they can point at a person's post or profile (E-1).
_URL_SCHEME = re.compile(r"https?://\S+", re.IGNORECASE)
_URL_WWW = re.compile(r"\bwww\.\S+", re.IGNORECASE)
_URL_BARE = re.compile(r"\b(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}/\S*", re.IGNORECASE)
# Rule 4.
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Rule 5.
_DID = re.compile(r"\bdid:(?:plc|web):\S+", re.IGNORECASE)
# Rule 6: "@" + handle (a domain-like name), and bare handles ending in .bsky.social / .bsky.app.
_MENTION = re.compile(r"(?<![\w@])@[A-Za-z0-9_](?:[A-Za-z0-9_.-]*[A-Za-z0-9_])?")
_BARE_HANDLE = re.compile(r"\b(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+bsky\.(?:social|app)\b", re.IGNORECASE)
# Wikipedia (R-SAN-2).
_WIKI_USER = re.compile(
    r"\[\[\s*(?:user(?:[ _]talk)?\s*:|special\s*:\s*contrib(?:ution)?s\s*/)[^\]]*\]\]", re.IGNORECASE)
_IPV4 = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
_IPV6 = re.compile(r"(?<![\w:.])[0-9A-Fa-f]{0,4}(?::[0-9A-Fa-f]{0,4}){2,7}(?![\w:])")
_SPACES = re.compile(r"\s+")


def _strip_controls(text: str) -> str:
    out = []
    for ch in text:
        if ch in ("\t", "\n"):
            out.append(" ")
        elif ch in _BIDI or unicodedata.category(ch) == "Cc":
            continue
        else:
            out.append(ch)
    return "".join(out)


def _ip_or_keep(m: re.Match) -> str:
    if not any(ch.isalnum() for ch in m.group(0)):      # a bare "::" is not an address worth hiding
        return m.group(0)
    try:
        ipaddress.ip_address(m.group(0))
    except ValueError:
        return m.group(0)
    return "<ip>"


def sanitise(text: str, max_chars: int, source: str = "bluesky") -> str:
    """Return the sanitised form of `text` (see the module docstring for the rules)."""
    text = unicodedata.normalize("NFC", text or "")
    text = _strip_controls(text)
    text = _URL_SCHEME.sub("<url>", text)
    text = _URL_WWW.sub("<url>", text)
    text = _URL_BARE.sub("<url>", text)
    text = _EMAIL.sub("<email>", text)
    text = _DID.sub("<id>", text)
    text = _MENTION.sub("@user", text)
    text = _BARE_HANDLE.sub("@user", text)
    if source == "wikipedia":
        text = _WIKI_USER.sub("[[user]]", text)
        text = _IPV6.sub(_ip_or_keep, text)
        text = _IPV4.sub(_ip_or_keep, text)
    text = _SPACES.sub(" ", text).strip()
    return clean_text(text, max_chars)


_PLACEHOLDERS = re.compile(r"<url>|<email>|<id>|<ip>|@user|\[\[user\]\]")


def alphabetic_words(text: str) -> int:
    """Number of whitespace-separated tokens containing a letter, ignoring the sanitiser's
    placeholders (so a post that is only links or only emoji counts zero)."""
    return sum(1 for tok in _PLACEHOLDERS.sub(" ", text).split() if any(ch.isalpha() for ch in tok))
