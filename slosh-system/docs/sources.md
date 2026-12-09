# Observed stream schemas (milestone M0)

Reconnaissance run on 2026-11-21 (about 23:50 IST): 60 seconds of raw frames from each live
service, inspected for field structure only. The raw frames were kept in a temporary folder outside
the repository, never printed, and deleted afterwards (R-BSKY-4, R-WIKI-4). The synthetic fixtures in
`tests/fakes.py` follow the schemas below; every text in them is invented.

## Bluesky Jetstream

* URL: `wss://jetstream2.us-east.bsky.network/subscribe?wantedCollections=app.bsky.feed.post`
  (no compression requested). The HTTP `User-Agent` header is accepted.
* Volume in 60 s: 2,741 text frames (45.7 per second): `commit/create` 2,601, `commit/delete` 99,
  `commit/update` 1, `account` 21, `identity` 19. `wantedCollections` filters commits only;
  identity and account events still arrive and are counted as `not_post`.
* Every frame: `did` (str), `time_us` (int, microseconds since the epoch), `kind` (`commit`,
  `identity`, `account`) and **`cursor` (int, equal to `time_us`)**. The `cursor` field is not
  mentioned in the specification; the adapter ignores it and keeps using `time_us` (R-BSKY-3).
* `commit`: `rev`, `operation` (`create` | `update` | `delete`), `collection`, `rkey`, `cid`, and
  `record` for creates and updates (none for deletes).
* `commit.record` of a post: `$type`, `createdAt`, `text` (always present, may be empty for
  image-only posts -> `no_text`), and optionally `langs` (list of BCP-47 tags; present in 92% of
  posts), `reply` (52% of posts), `embed`, `facets`, `labels`, `tags`, plus rare client-specific keys.
* Language tags seen most often: `en`, `de`, `es`, `ja`, `en-US`, `pt`, `fr`; 8% of posts carry no
  tag (`lang_missing` unless `capture.accept_missing_lang`).
* Resuming with `&cursor=<microseconds>` is supported by the service (Jetstream documentation);
  exercised in the tests against the fake server.

Result: the frames match R-BSKY-2 (text, first language tag, `"reply" in record`,
`time_us / 1e6`, `did + "/" + rkey`). No change to the adapter was needed.

## Wikimedia EventStreams, recent changes

* URL: `https://stream.wikimedia.org/v2/stream/recentchange`, request headers
  `Accept: text/event-stream` and a `User-Agent`. Response `200`,
  `Content-Type: text/event-stream; charset=utf-8`.
* Wire format: LF line ends; each event has `event: message`, `id: <JSON array>` (Kafka topic,
  partition and offset or timestamp per data centre) and one `data:` line holding the JSON event;
  occasional comment lines (`:`). The `id` is sent back verbatim as `Last-Event-ID` on reconnect.
* Volume in 60 s: 2,224 events (37 per second) across all wikis and types (`edit`, `categorize`,
  `log`, `new`, ...). English Wikipedia, namespace 0, non-bot, type `edit` or `new`: 59 events
  (about 1 per second), 49 of them with a non-empty `comment`.
* Fields used: `type`, `wiki`, `namespace`, `bot`, `comment` (edit summary), `timestamp`
  (int, seconds), `meta.id` (UUID string, present on every event), `revision.new` (fallback key).
  `user`, `title` and `parsedcomment` are present but never read or stored.

Result: matches R-WIKI-1..3. No change to the adapter was needed.

## Environment finding

The python.org installer of Python for macOS has no root certificates until
`Install Certificates.command` is run, so `wss://` and `https://` connections fail with
`CERTIFICATE_VERIFY_FAILED`. The capture tool therefore uses certifi's certificate bundle when
certifi is installed (it is, as a dependency of the packages in `requirements.txt`), and its error
messages name both fixes.
