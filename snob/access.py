"""Cloudflare Access: every request must carry the JWT that Access adds (Cf-Access-Jwt-Assertion).

Enabled when CF_ACCESS_TEAM_DOMAIN and CF_ACCESS_AUD are set (as in the workout planner). Without
them (development), the app is open. SNOB_ALLOWED_EMAILS optionally narrows access further than the
Access policy (comma-separated).
"""

from __future__ import annotations

import logging

import jwt
from fastapi import Request
from fastapi.responses import PlainTextResponse
from starlette.middleware.base import BaseHTTPMiddleware

log = logging.getLogger(__name__)

HEADER = "Cf-Access-Jwt-Assertion"
OPEN_PATHS = {"/healthz"}  # used by the Pi's own uptime check; reveals nothing


class AccessVerifier:
    def __init__(self, team_domain: str, audience: str, *, jwk_client=None):
        team = team_domain.removeprefix("https://").removesuffix(".cloudflareaccess.com").strip("/")
        self.audience = audience
        self.issuer = f"https://{team}.cloudflareaccess.com"
        self.jwk_client = jwk_client or jwt.PyJWKClient(f"{self.issuer}/cdn-cgi/access/certs", cache_keys=True)

    def email(self, token: str) -> str | None:
        """The user's email if the token is a valid Access token for this application, else None."""
        try:
            key = self.jwk_client.get_signing_key_from_jwt(token)
            payload = jwt.decode(token, key, algorithms=["RS256"], audience=self.audience, issuer=self.issuer)
            return payload.get("email")
        except Exception as e:
            log.info("rejected Access token: %s", e)
            return None


class AccessMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, verifier: AccessVerifier, allowed_emails: set[str] | None = None):
        super().__init__(app)
        self.verifier = verifier
        self.allowed = {e.lower() for e in allowed_emails or set()}

    async def dispatch(self, request: Request, call_next):
        if request.url.path in OPEN_PATHS:
            return await call_next(request)
        token = request.headers.get(HEADER) or request.cookies.get("CF_Authorization")
        email = self.verifier.email(token) if token else None
        if not email or (self.allowed and email.lower() not in self.allowed):
            return PlainTextResponse("Forbidden: open this app through its Cloudflare Access URL.", status_code=403)
        request.state.user_email = email
        return await call_next(request)
