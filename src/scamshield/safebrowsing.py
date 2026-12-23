"""Optional Google Safe Browsing lookup (v5 urls.search; v4 is deprecated).

Off by default for privacy: turning it on sends the links people submit to Google.
Google's terms limit this API to non-commercial use.
"""

import logging

import httpx

log = logging.getLogger(__name__)
ENDPOINT = "https://safebrowsing.googleapis.com/v5/urls:search"
MAX_URLS = 50  # API limit per request


class SafeBrowsing:
    def __init__(self, key: str, transport: httpx.AsyncBaseTransport | None = None):
        self._client = httpx.AsyncClient(
            timeout=2.0, transport=transport, headers={"X-Goog-Api-Key": key}
        )

    async def flagged(self, urls: list[str]) -> tuple[str, ...]:
        full = [u if "://" in u else "http://" + u for u in urls[:MAX_URLS]]
        params = [("alt", "json"), *(("urls", u) for u in full)]
        try:
            r = await self._client.get(ENDPOINT, params=params)
            r.raise_for_status()
            return tuple(t["url"] for t in r.json().get("threats", []))
        except (httpx.HTTPError, ValueError, KeyError) as e:
            # Log the error type only: the message would contain the user's link.
            log.warning("Safe Browsing lookup failed: %s", type(e).__name__)
            return ()
