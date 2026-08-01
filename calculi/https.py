"""
calculi/https.py
~~~~~~~~~~~~~~~~
Zero-dependency HTTPS tool.
"""
import urllib.request
import urllib.error
import json
import ssl


HTTP_VERBS = {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}


def _build_ssl_context(insecure=False, ca_bundle=None, client_cert=None):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    if insecure:
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    elif ca_bundle:
        ctx.load_verify_locations(cafile=ca_bundle)
    if client_cert:
        ctx.load_cert_chain(client_cert)
    return ctx


def request(url, method="GET", headers=None, body=None,
            timeout=30, insecure=False, ca_bundle=None, client_cert=None):
    """Send a single HTTP(S) request."""
    method = method.upper()
    if method not in HTTP_VERBS:
        raise ValueError(f"Unsupported HTTP method: {method}")
    data = body.encode() if isinstance(body, str) else body
    if data is not None:
        method = "POST" if method == "GET" else method
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("User-Agent", "calculi-https/1.0")
    if headers:
        for k, v in headers.items():
            req.add_header(k, v)
    if body and "Content-Type" not in (headers or {}):
        req.add_header("Content-Type", "application/json")
    ctx = _build_ssl_context(insecure, ca_bundle, client_cert)
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            ctype = resp.headers.get("Content-Type", "")
            raw = resp.read()
            result = {"status": resp.status, "headers": dict(resp.headers)}
            if "json" in ctype.lower():
                try:
                    result["body"] = json.loads(raw)
                except json.JSONDecodeError:
                    result["body"] = raw.decode(errors="replace")
            else:
                result["body"] = raw.decode(errors="replace")
            return result
    except urllib.error.HTTPError as e:
        return {"status": e.code, "error": str(e.reason), "headers": dict(e.headers)}


def get(url, **kw):
    return request(url, method="GET", **kw)


def post(url, body=None, **kw):
    return request(url, method="POST", body=body, **kw)


def fetch_json(url, **kw):
    r = request(url, method="GET", **kw)
    if "error" in r:
        raise RuntimeError(r["error"])
    if not isinstance(r.get("body"), dict):
        raise ValueError("Response is not valid JSON")
    return r["body"]


def download(url, dest_path, timeout=60, insecure=False, ca_bundle=None, client_cert=None):
    ctx = _build_ssl_context(insecure, ca_bundle, client_cert)
    req = urllib.request.Request(url)
    req.add_header("User-Agent", "calculi-https/1.0")
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp, open(dest_path, "wb") as f:
        while True:
            chunk = resp.read(8192)
            if not chunk:
                break
            f.write(chunk)
