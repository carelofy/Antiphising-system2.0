import ipaddress
import socket
from urllib.parse import urlparse


ALLOWED_SCHEMES = {"http", "https"}


def is_public_ip(ip_str: str) -> bool:
    """Return True only if the IP address is globally routable (prevents SSRF)."""
    try:
        ip_obj = ipaddress.ip_address(ip_str)
        return (
            ip_obj.is_global
            and not ip_obj.is_private
            and not ip_obj.is_loopback
            and not ip_obj.is_link_local
            and not ip_obj.is_multicast
            and not ip_obj.is_reserved
            and not ip_obj.is_unspecified
        )
    except ValueError:
        return False


def validate_url(raw_url: str) -> tuple[bool, str, str]:
    """
    Validate URL syntax, scheme, hostname, and resolved IP addresses.
    Returns: (is_valid, status_code, message_or_normalized_url)
    """
    if not raw_url or not isinstance(raw_url, str):
        return False, "INVALID_URL", "Please enter a valid URL."

    cleaned_url = raw_url.strip()
    if len(cleaned_url) > 2048:
        return False, "INVALID_URL", "Submitted URL exceeds maximum allowed length."

    parsed = urlparse(cleaned_url)

    # Check scheme (HTTP/HTTPS only)
    if parsed.scheme.lower() not in ALLOWED_SCHEMES:
        return (
            False,
            "INVALID_URL",
            "Unsupported protocol. Only HTTP and HTTPS URLs are permitted.",
        )

    # Check hostname presence
    hostname = parsed.hostname
    if not hostname:
        return False, "INVALID_URL", "URL must contain a valid hostname."

    # Block obvious localhost names before DNS lookup
    if hostname.lower() in {"localhost", "localhost.localdomain"}:
        return False, "BLOCKED_DESTINATION", "Access to local destinations is restricted."

    # If hostname is already a literal IP address, check it directly
    try:
        ipaddress.ip_address(hostname)
        if not is_public_ip(hostname):
            return (
                False,
                "BLOCKED_DESTINATION",
                "Access to private, loopback, or restricted IP ranges is blocked.",
            )
        return True, "VALID", cleaned_url
    except ValueError:
        pass  # Hostname is a domain name; proceed to DNS resolution

    # Resolve all A/AAAA DNS records for the hostname
    try:
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
        addr_info = socket.getaddrinfo(hostname, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        return False, "INVALID_URL", "Domain name could not be resolved."

    resolved_ips = {info[4][0] for info in addr_info}
    if not resolved_ips:
        return False, "INVALID_URL", "No IP addresses resolved for the domain."

    # Every resolved IP must be a public IP
    for ip_str in resolved_ips:
        if not is_public_ip(ip_str):
            return (
                False,
                "BLOCKED_DESTINATION",
                "Destination resolves to a restricted internal or private network address.",
            )

    return True, "VALID", cleaned_url
