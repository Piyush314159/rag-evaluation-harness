import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

class RequestError(RuntimeError):
    def __init__(self, http_status, status):
        self.http_status = http_status
        super().__init__(f"HTTP {http_status}" + (f" {status}" if status else ""))


def post_json(url, payload, headers=None):
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"} | (headers or {}),
    )
    try:
        with urlopen(request, timeout=600) as response:
            return json.load(response)
    except HTTPError as exc:
        try:
            details = json.load(exc).get("error", {})
        except (ValueError, AttributeError):
            details = {}
        status = (details.get("status") or details.get("code")) if isinstance(details, dict) else None
        raise RequestError(exc.code, status) from None
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"Request failed: {exc}") from None
