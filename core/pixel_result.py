"""Read a completed PixelDojo or PixelRouter image. No keys or uploads."""

import json
from http.client import HTTPSConnection, HTTPException
from urllib.parse import unquote, urlsplit

HOSTS = {"pixelrouter.ai", "pixeldojo.ai", "cdn.pixeldojo.ai", "temp.pixeldojo.ai"}
# Live PixelRouter jobs may point at signed supplier files. Allow these
# routes only for the single-output receipt shape, never arbitrary URLs.
DELIVERY_PATHS = {
    "im.runware.ai": "/image/",
    "api.pruna.ai": "/v1/predictions/delivery/",
    "cdn.wavespeed.ai": "/",
    "d2h7xmz5gqybh9.cloudfront.net": "/output/",
}
LIMIT = 32 * 1024 * 1024


def image_url(raw):
    """Accept a direct output URL or either provider's completed receipt."""
    invalid = (
        "Use a completed image result or a direct PixelDojo or PixelRouter image link."
    )
    if not isinstance(raw, str) or len(raw) > 131072:
        raise ValueError(invalid)
    url = raw.strip()
    live_result = False
    if url.startswith("{"):
        try:
            job = json.loads(url)
            if job.get("status") != "completed" or job.get("type", "image") != "image":
                raise ValueError(invalid)
            result = job["output"]
            if isinstance(result, dict):
                images = result.get("images")
                if not isinstance(images, list) or not images:
                    raise ValueError(invalid)
                url = images[0]
            else:
                url = result
                live_result = job.get("sandbox") is False and job.get("type") == "image"
        except (ValueError, KeyError, RecursionError):
            raise ValueError(invalid) from None
    if (
        not isinstance(url, str)
        or not url.isascii()
        or len(url) > 8192
        or any(ord(c) <= 32 or ord(c) == 127 or c in "#\\" for c in url)
    ):
        raise ValueError(invalid)
    if url.startswith("/media/"):
        url = "https://pixelrouter.ai" + url
    parts = urlsplit(url)
    prefix = DELIVERY_PATHS.get(parts.netloc) if live_result else None
    path = unquote(parts.path)
    if (
        parts.scheme != "https"
        or (parts.netloc not in HOSTS and not prefix)
        or (prefix and (not parts.path.startswith(prefix) or parts.path == prefix))
        or any(piece in (".", "..") for piece in path.split("/"))
        or "\\" in path
        or parts.path in ("", "/")
        or (not prefix and path.startswith(("//", "/api/", "/v1/", "/dashboard")))
    ):
        raise ValueError(invalid)
    return parts


def fetch_image(raw):
    """Return (file suffix, bytes). No redirects, ambient cookies or credentials."""
    parts = image_url(raw)
    conn = HTTPSConnection(parts.netloc, timeout=12)
    failed = "Cannot download image. Check the link or download it manually."
    try:
        conn.request("GET", parts.path + ("?" + parts.query if parts.query else ""))
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(failed)
        data = response.read(LIMIT + 1)
    except (HTTPException, OSError):
        raise ValueError(failed) from None
    finally:
        conn.close()
    if len(data) > LIMIT:
        raise ValueError("Image exceeds 32 MiB.")
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png", data
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg", data
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return ".webp", data
    raise ValueError("Expected a PNG, JPEG or WebP image.")
