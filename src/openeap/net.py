"""HTTPS for every official service, with two fallbacks after an SSL failure (certificates are always checked):

* certificate not trusted (CERTIFICATE_VERIFY_FAILED): retry with the operating system's trust store
  (truststore). Python's certifi bundle lacks the root that some networks use, e.g. a company proxy that
  inspects TLS with its own root installed in Windows; the browser and PowerShell then connect while
  Python does not.
* handshake dropped (e.g. UNEXPECTED_EOF): retry with TLS 1.2 and legacy server connect, which some
  government ArcGIS front ends need.
"""

from __future__ import annotations

import json
import ssl
from typing import Optional
from urllib.parse import urlsplit

import requests
import requests.adapters

from .plain import outside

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


NO_ANSWER = ("sent something that is not data", "had too many requests from", "is out of order at the moment", "did not give it (error", "can't check the certificate of", "did not answer in time", "there is no connection to",
             "lets OpenEAP through to", "let OpenEAP through to")


def unanswered(said: str) -> bool:
    """Whether these are words of in_words() about a service that did not answer, so that asking it again later can help."""
    return any(x in said for x in NO_ANSWER)


def in_words(e: Exception) -> str:
    """Why a request or what was done with its answer failed, for the person at the screen."""
    if isinstance(e, json.JSONDecodeError):
        e = requests.exceptions.InvalidJSONError(str(e), response=getattr(e, "response", None))
    if not isinstance(e, requests.RequestException):
        if str(e) and (isinstance(e, ValueError) or type(e).__module__.startswith("openeap")):
            return str(e)
        return outside(e) or f"a mistake of OpenEAP's own, not yours ({type(e).__name__}: {e})"
    asked = e.response if e.response is not None else e.request
    host = urlsplit(getattr(asked, "url", None) or "").hostname or "the service"
    code = e.response.status_code if e.response is not None else None
    if isinstance(e, requests.exceptions.InvalidJSONError):
        return f"{host} sent something that is not data. Try again later"
    if code == 429:
        return f"{host} had too many requests from this network. Try again in a few minutes"
    if code is not None:
        return f"{host} is out of order at the moment (error {code}). Try again later" if code >= 500 else f"{host} did not give it (error {code})"
    if isinstance(e, requests.exceptions.SSLError):
        return f"this computer can't check the certificate of {host}, so OpenEAP does not talk to it. Try another network, or ask whoever runs this one"
    if isinstance(e, requests.exceptions.Timeout):
        return f"{host} did not answer in time. Try again later"
    if isinstance(e, requests.exceptions.ProxyError) and "407" in str(e):  # a company's or a school's own gate to the internet: other services can answer all the while
        return f"the network that this computer is on wants a name and a password before it lets OpenEAP through to {host}. Ask whoever runs it"
    if isinstance(e, requests.exceptions.ProxyError) and "403" in str(e):
        return f"the network that this computer is on does not let OpenEAP through to {host}. Ask whoever runs it to allow that address, or try another network"
    return f"there is no connection to {host}. Check that this computer is on the internet, and that nothing on its network blocks that address"
