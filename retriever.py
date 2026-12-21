from dataclasses import dataclass
from urllib.parse import urljoin
import requests
from validator import validate_url

CONNECT_TIMEOUT = 5.0
READ_TIMEOUT = 8.0
MAX_REDIRECTS = 5
MAX_RESPONSE_BYTES = 1 * 1024 * 1024  # 1 MB limit
ALLOWED_CONTENT_TYPES = ("text/html", "application/xhtml+xml")

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AntiPhishingResearchBot/1.0"
)


@dataclass
class RetrievalResult:
    success: bool
    status: str  # SUCCESS, BLOCKED_DESTINATION, TIMEOUT, HTTP_ERROR, UNSUPPORTED_CONTENT, INSUFFICIENT_DATA
    final_url: str
    http_status_code: int | None = None
    headers: dict | None = None
    html_content: str | None = None
    redirect_count: int = 0
    error_message: str = ""


def fetch_website(url: str) -> RetrievalResult:
    """
    Perform controlled HTTP/HTTPS retrieval with redirect validation,
    timeouts, content-type filtering, and response size caps.
    """
    current_url = url
    redirect_count = 0

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    try:
        while redirect_count <= MAX_REDIRECTS:
            # Validate current target (essential on every redirect hop)
            is_valid, val_status, val_msg = validate_url(current_url)
            if not is_valid:
                return RetrievalResult(
                    success=False,
                    status=val_status,
                    final_url=current_url,
                    redirect_count=redirect_count,
                    error_message=val_msg,
                )

            response = session.get(
                current_url,
                timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
                allow_redirects=False,
                stream=True,
            )

            # Handle HTTP 3xx redirects manually
            if response.is_redirect or response.is_permanent_redirect:
                location = response.headers.get("Location")
                response.close()
                if not location:
                    return RetrievalResult(
                        success=False,
                        status="HTTP_ERROR",
                        final_url=current_url,
                        http_status_code=response.status_code,
                        redirect_count=redirect_count,
                        error_message="Redirect response missing Location header.",
                    )
                current_url = urljoin(current_url, location)
                redirect_count += 1
                continue

            # Check for HTTP client/server error codes (4xx / 5xx)
            if response.status_code >= 400:
                status_code = response.status_code
                response.close()
                return RetrievalResult(
                    success=False,
                    status="HTTP_ERROR",
                    final_url=current_url,
                    http_status_code=status_code,
                    redirect_count=redirect_count,
                    error_message=f"Website returned HTTP status {status_code}.",
                )

            # Enforce permitted Content-Type (HTML only)
            content_type = response.headers.get("Content-Type", "").lower()
            if not any(ct in content_type for ct in ALLOWED_CONTENT_TYPES):
                status_code = response.status_code
                response.close()
                return RetrievalResult(
                    success=False,
                    status="UNSUPPORTED_CONTENT",
                    final_url=current_url,
                    http_status_code=status_code,
                    redirect_count=redirect_count,
                    error_message=f"Unsupported content type: {content_type or 'unknown'}.",
                )

            # Stream response up to MAX_RESPONSE_BYTES
            chunks = []
            bytes_read = 0
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    bytes_read += len(chunk)
                    if bytes_read > MAX_RESPONSE_BYTES:
                        break
                    chunks.append(chunk)

            raw_bytes = b"".join(chunks)
            encoding = response.encoding or "utf-8"
            html_text = raw_bytes.decode(encoding, errors="replace").strip()
            headers_dict = dict(response.headers)
            status_code = response.status_code
            response.close()

            if not html_text:
                return RetrievalResult(
                    success=False,
                    status="INSUFFICIENT_DATA",
                    final_url=current_url,
                    http_status_code=status_code,
                    redirect_count=redirect_count,
                    error_message="Retrieved response contained empty HTML content.",
                )

            return RetrievalResult(
                success=True,
                status="SUCCESS",
                final_url=current_url,
                http_status_code=status_code,
                headers=headers_dict,
                html_content=html_text,
                redirect_count=redirect_count,
            )

        return RetrievalResult(
            success=False,
            status="HTTP_ERROR",
            final_url=current_url,
            redirect_count=redirect_count,
            error_message="Maximum redirect limit exceeded.",
        )

    except requests.Timeout:
        return RetrievalResult(
            success=False,
            status="TIMEOUT",
            final_url=current_url,
            redirect_count=redirect_count,
            error_message="Connection or read timeout while retrieving website.",
        )
    except requests.RequestException as exc:
        return RetrievalResult(
            success=False,
            status="HTTP_ERROR",
            final_url=current_url,
            redirect_count=redirect_count,
            error_message=f"Network error during retrieval: {type(exc).__name__}.",
        )
    finally:
        session.close()
