"""HTTPS for every official service, with two fallbacks after an SSL failure (certificates are always checked):

* certificate not trusted (CERTIFICATE_VERIFY_FAILED): retry with the operating system's trust store
  (truststore). Python's certifi bundle lacks the root that some networks use, e.g. a company proxy that
  inspects TLS with its own root installed in Windows; the browser and PowerShell then connect while
  Python does not.
* handshake dropped (e.g. UNEXPECTED_EOF): retry with TLS 1.2 and legacy server connect, which some
  government ArcGIS front ends need.
"""

from __future__ import annotations

import ssl
from typing import Optional

import requests
import requests.adapters

UA = {"User-Agent": "OpenEAP (open-source dam EAP tool)"}


class CompatAdapter(requests.adapters.HTTPAdapter):
    """TLS 1.2 with legacy server connect, certificate checks still on."""

    def init_poolmanager(self, *args, **kwargs):
        ctx = ssl.create_default_context()
        ctx.maximum_version = ssl.TLSVersion.TLSv1_2
        ctx.options |= getattr(ssl, "OP_LEGACY_SERVER_CONNECT", 0x4)
        kwargs["ssl_context"] = ctx
        return super().init_poolmanager(*args, **kwargs)


class OSTrustAdapter(requests.adapters.HTTPAdapter):
    """Verify certificates against the operating system's trust store instead of certifi."""

    def init_poolmanager(self, *args, **kwargs):
        import truststore

        kwargs["ssl_context"] = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        return super().init_poolmanager(*args, **kwargs)


def untrusted(e: Exception) -> bool:
    """True when the SSL error is a certificate the bundle cannot verify (not a dropped handshake)."""
    return "CERTIFICATE_VERIFY_FAILED" in str(e) or "certificate verify failed" in str(e)


def session(kind: str = "default") -> requests.Session:
    s = requests.Session()
    s.headers.update(UA)
    if kind == "os_trust":
        s.mount("https://", OSTrustAdapter())
    elif kind == "compat":
        s.mount("https://", CompatAdapter())
    return s


def fallback_for(e: Exception) -> str:
    return "os_trust" if untrusted(e) else "compat"


_sessions: dict[str, requests.Session] = {}


def get(url: str, params: Optional[dict] = None, timeout: float = 60.0) -> requests.Response:
    """GET with the SSL fallbacks above; raises for HTTP errors like requests does."""
    try:
        r = _sessions.setdefault("default", session()).get(url, params=params, timeout=timeout)
    except requests.exceptions.SSLError as e:
        kind = fallback_for(e)
        r = _sessions.setdefault(kind, session(kind)).get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r
