import ipaddress
import re
from urllib.parse import urlparse
from bs4 import BeautifulSoup

# Strict feature schema shared between offline training and live inference (NFR5)
FEATURE_VERSION = "v1.0"
FEATURE_COLUMNS = [
    # 1. URL-based features (12 features)
    "url_length",
    "hostname_length",
    "path_length",
    "num_dots",
    "num_hyphens",
    "num_underscores",
    "num_slashes",
    "num_question_marks",
    "num_equals",
    "has_at_symbol",
    "has_ip_in_hostname",
    "is_https",
    # 2. HTTP-response header features (5 features)
    "redirect_count",
    "has_strict_transport_security",
    "has_content_security_policy",
    "has_x_frame_options",
    "has_set_cookie",
    # 3. HTML-content features via BeautifulSoup (9 features)
    "html_length",
    "num_forms",
    "has_password_input",
    "has_external_form_action",
    "num_iframes",
    "num_scripts",
    "num_links",
    "external_link_ratio",
    "has_title",
]

SUSPICIOUS_URL_KEYWORDS = (
    "login",
    "signin",
    "verify",
    "update",
    "account",
    "secure",
    "banking",
    "webscr",
    "confirm",
    "password",
)


def _is_ip_address(hostname: str) -> int:
    try:
        ipaddress.ip_address(hostname)
        return 1
    except ValueError:
        return 0


def _get_registered_domain(hostname: str) -> str:
    """Extract approximate base domain (e.g., ://example.com -> example.com)."""
    parts = hostname.lower().strip(".").split(".")
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return hostname.lower()


def extract_features(
    url: str,
    headers: dict | None = None,
    html_content: str | None = None,
    redirect_count: int = 0,
) -> tuple[bool, dict | None, str]:
    """
    Extract URL, HTTP response, and HTML features in strict schema order.
    Returns: (is_sufficient, feature_dict, status_message)
    """
    if not url or not html_content or len(html_content.strip()) < 20:
        return False, None, "Insufficient HTML content available for feature extraction."

    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower()
    path = parsed.path or ""

    if not hostname:
        return False, None, "Missing hostname in URL."

    # Normalize HTTP headers to lowercase keys
    norm_headers = {str(k).lower(): str(v) for k, v in (headers or {}).items()}

    # Parse HTML safely with BeautifulSoup (no script execution)
    try:
        soup = BeautifulSoup(html_content, "html.parser")
    except Exception:
        return False, None, "Retrieved HTML content could not be parsed."

    base_domain = _get_registered_domain(hostname)

    # --- HTML Analysis ---
    forms = soup.find_all("form")
    password_inputs = soup.find_all("input", {"type": re.compile(r"^password$", re.I)})

    external_form_action = 0
    for form in forms:
        action = (form.get("action") or "").strip()
        if action.startswith(("http://", "https://")):
            action_host = (urlparse(action).hostname or "").lower()
            if action_host and _get_registered_domain(action_host) != base_domain:
                external_form_action = 1
                break

    iframes = soup.find_all("iframe")
    scripts = soup.find_all("script")
    links = soup.find_all("a", href=True)

    external_links = 0
    valid_links = 0
    for link in links:
        href = (link.get("href") or "").strip()
        if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        valid_links += 1
        if href.startswith(("http://", "https://")):
            link_host = (urlparse(href).hostname or "").lower()
            if link_host and _get_registered_domain(link_host) != base_domain:
                external_links += 1

    external_link_ratio = round(external_links / valid_links, 4) if valid_links > 0 else 0.0
    title_tag = soup.find("title")
    has_title = 1 if (title_tag and title_tag.get_text(strip=True)) else 0

    # --- Assemble Feature Dictionary matching FEATURE_COLUMNS ---
    features = {
        # URL features
        "url_length": len(url),
        "hostname_length": len(hostname),
        "path_length": len(path),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_underscores": url.count("_"),
        "num_slashes": url.count("/"),
        "num_question_marks": url.count("?"),
        "num_equals": url.count("="),
        "has_at_symbol": 1 if "@" in url else 0,
        "has_ip_in_hostname": _is_ip_address(hostname),
        "is_https": 1 if parsed.scheme.lower() == "https" else 0,
        # HTTP header features
        "redirect_count": int(redirect_count),
        "has_strict_transport_security": 1 if "strict-transport-security" in norm_headers else 0,
        "has_content_security_policy": 1 if "content-security-policy" in norm_headers else 0,
        "has_x_frame_options": 1 if "x-frame-options" in norm_headers else 0,
        "has_set_cookie": 1 if "set-cookie" in norm_headers else 0,
        # HTML content features
        "html_length": len(html_content),
        "num_forms": len(forms),
        "has_password_input": 1 if len(password_inputs) > 0 else 0,
        "has_external_form_action": external_form_action,
        "num_iframes": len(iframes),
        "num_scripts": len(scripts),
        "num_links": valid_links,
        "external_link_ratio": external_link_ratio,
        "has_title": has_title,
    }

    # Guarantee exact column ordering and completeness (NFR5)
    ordered_features = {col: features[col] for col in FEATURE_COLUMNS}
    return True, ordered_features, "Features extracted successfully."
