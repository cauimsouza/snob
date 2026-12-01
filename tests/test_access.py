import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

from snob.access import AccessVerifier
from snob.config import Settings

AUD = "aud-tag"
ISS = "https://myteam.cloudflareaccess.com"


class FakeJWKClient:
    def __init__(self, public_key):
        self.public_key = public_key

    def get_signing_key_from_jwt(self, token):
        return self.public_key


@pytest.fixture
def keys():
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return private, private.public_key()


def token(private, *, email="me@example.com", aud=AUD, iss=ISS, exp_in=600):
    return jwt.encode({"email": email, "aud": aud, "iss": iss, "exp": int(time.time()) + exp_in}, private, algorithm="RS256")


def test_verifier(keys):
    private, public = keys
    v = AccessVerifier("myteam", AUD, jwk_client=FakeJWKClient(public))
    assert v.email(token(private)) == "me@example.com"
    assert v.email(token(private, aud="other-app")) is None
    assert v.email(token(private, iss="https://evil.cloudflareaccess.com")) is None
    assert v.email(token(private, exp_in=-10)) is None
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    assert v.email(token(other)) is None  # signed by someone else
    assert AccessVerifier("https://myteam.cloudflareaccess.com", AUD, jwk_client=FakeJWKClient(public)).issuer == ISS


def test_app_requires_access_token(tmp_path, keys):
    from snob.web import create_app

    private, public = keys
    settings = Settings(db_path=tmp_path / "x.db", llm_provider="none", allowed_emails="me@example.com")
    app = create_app(settings, access_verifier=AccessVerifier("myteam", AUD, jwk_client=FakeJWKClient(public)))
    c = TestClient(app)
    assert c.get("/").status_code == 403
    assert c.get("/static/style.css").status_code == 403
    assert c.get("/", headers={"Cf-Access-Jwt-Assertion": "garbage"}).status_code == 403
    assert c.get("/", headers={"Cf-Access-Jwt-Assertion": token(private)}).status_code == 200
    c.cookies.set("CF_Authorization", token(private))
    assert c.get("/films").status_code == 200
    c.cookies.clear()
    assert c.get("/", headers={"Cf-Access-Jwt-Assertion": token(private, email="stranger@example.com")}).status_code == 403
    assert c.get("/healthz").text == "ok"  # open for the Pi's uptime check
