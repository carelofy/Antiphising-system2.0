from difflib import SequenceMatcher
import re
from urllib.parse import urlparse
from bs4 import BeautifulSoup

PROTECTED_BRANDS = {
    "GTBank": ["gtbank.com", "gtcoplc.com"],
    "Zenith Bank": ["zenithbank.com"],
    "Access Bank": ["accessbankplc.com"],
    "First Bank": ["firstbanknigeria.com", "firstholdco.com"],
    "UBA": ["ubagroup.com"],
    "OPay": ["opayweb.com", "opaycheckout.com"],
    "PalmPay": ["palmpay.com"],
    "Moniepoint": ["moniepoint.com"],
    "Kuda": ["kuda.com"],
    "Paystack": ["paystack.com"],
    "Flutterwave": ["flutterwave.com"],
    "PayPal": ["paypal.com"],
    "Microsoft": ["microsoft.com", "live.com", "office.com", "microsoftonline.com"],
    "Google": ["google.com", "gmail.com", "://google.com"],
    "Apple": ["apple.com", "icloud.com"],
    "Amazon": ["amazon.com", "amazon.co.uk"],
    "Netflix": ["netflix.com"],
    "Facebook": ["facebook.com", "fb.com"],
}

FEATURE_LABELS = {
    "url_length": "Total URL Length",
    "hostname_length": "Domain Hostname Length",
    "path_length": "URL Path Length",
    "num_dots": "Subdomain / Dot Count",
    "num_hyphens": "Hyphen Count in URL",
    "num_underscores": "Underscore Count in URL",
    "num_slashes": "URL Directory Depth (Slashes)",
    "num_question_marks": "Query String Markers (?)",
    "num_equals": "Query Parameters (=)",
    "has_at_symbol": "Embedded '@' Symbol in URL",
    "has_ip_in_hostname": "Raw IP Address Used as Hostname",
    "is_https": "HTTPS Encryption Status",
    "redirect_count": "HTTP Redirect Hops",
    "has_strict_transport_security": "HSTS Security Header",
    "has_content_security_policy": "Content-Security-Policy Header",
    "has_x_frame_options": "X-Frame-Options Clickjacking Header",
    "has_set_cookie": "Session Cookie Header",
    "html_length": "HTML Document Size",
    "num_forms": "HTML Form Count",
    "has_password_input": "Password Input Field Detected",
    "has_external_form_action": "Form Submits to External Domain",
    "num_iframes": "Embedded Iframe Count",
    "num_scripts": "Script Tag Count",
    "num_links": "Hyperlink Count",
    "external_link_ratio": "External-to-Internal Link Ratio",
    "has_title": "HTML Page Title Presence",
}


def _extract_base_domain(hostname: str) -> str:
    parts = hostname.lower().strip(".").split(".")
    if len(parts) >= 3 and parts[-2] in {"com", "gov", "edu", "org", "net", "co"} and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return hostname.lower()


def detect_brand_impersonation(url: str, html_content: str | None) -> dict:
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower()
    base_domain = _extract_base_domain(hostname)
    domain_label = base_domain.split(".")[0] if base_domain else ""

    page_title = ""
    heading_text = ""
    if html_content:
        try:
            soup = BeautifulSoup(html_content, "html.parser")
            if soup.title and soup.title.string:
                page_title = soup.title.string.strip()
            headings = [h.get_text(" ", strip=True) for h in soup.find_all(["h1", "h2"], limit=3)]
            heading_text = " ".join(headings)
        except Exception:
            pass

    combined_text = f"{page_title} {heading_text}".lower()

    alerts = []
    detected_brand = None
    impersonation_detected = False

    for brand_name, official_domains in PROTECTED_BRANDS.items():
        if any(base_domain == off or hostname.endswith("." + off) for off in official_domains):
            continue

        brand_token = brand_name.lower()
        brand_compact = re.sub(r"[^a-z0-9]", "", brand_token)

        in_page_text = brand_token in combined_text
        in_url_string = brand_compact in hostname.replace(".", "").replace("-", "")

        if in_page_text or in_url_string:
            impersonation_detected = True
            detected_brand = brand_name
            source = "webpage title/headings" if in_page_text else "URL structure"
            alerts.append(
                f"Impersonation Alert: {source.capitalize()} references '{brand_name}', "
                f"but domain '{base_domain}' is not an official {brand_name} domain ({', '.join(official_domains)})."
            )
            break

        for off_domain in official_domains:
            off_root = off_domain.split(".")[0]
            if len(domain_label) >= 4 and len(off_root) >= 4:
                similarity = SequenceMatcher(None, domain_label, off_root).ratio()
                if 0.78 <= similarity < 1.0:
                    impersonation_detected = True
                    detected_brand = brand_name
                    alerts.append(
                        f"Typosquatting Alert: Domain '{base_domain}' closely mimics official "
                        f"{brand_name} domain '{off_domain}' ({int(similarity * 100)}% string similarity)."
                    )
                    break
        if impersonation_detected:
            break

    return {
        "impersonation_detected": impersonation_detected,
        "target_brand": detected_brand,
        "page_title": page_title[:120] if page_title else "No <title> tag found",
        "alerts": alerts,
    }


def explain_prediction(pipeline, feature_columns: list[str], features: dict, is_phishing: bool) -> list[dict]:
    safe_cols = list(feature_columns or [])
    safe_features = features or {}

    importances = None
    if pipeline is not None and hasattr(pipeline, "named_steps"):
        clf = pipeline.named_steps.get("clf")
        raw_imp = getattr(clf, "feature_importances_", None)
        if raw_imp is not None and len(raw_imp) == len(safe_cols):
            importances = list(raw_imp)

    if importances is None:
        n = max(len(safe_cols), 1)
        importances = [1.0 / n] * len(safe_cols)

    risk_heuristics = {
        "is_https": (
            safe_features.get("is_https") == 0,
            "Site uses unencrypted HTTP instead of HTTPS",
            "Site uses encrypted HTTPS connection",
        ),
        "has_ip_in_hostname": (
            safe_features.get("has_ip_in_hostname") == 1,
            "Raw IP address used instead of domain name",
            "Standard registered domain name format",
        ),
        "has_external_form_action": (
            safe_features.get("has_external_form_action") == 1,
            "Form submits user input to an external domain",
            "No external form submission targets",
        ),
        "has_password_input": (
            safe_features.get("has_password_input") == 1,
            "Page requests sensitive password credentials",
            "No password input field present",
        ),
        "has_strict_transport_security": (
            safe_features.get("has_strict_transport_security") == 0,
            "Missing HSTS security header",
            "HSTS security header enabled",
        ),
        "has_content_security_policy": (
            safe_features.get("has_content_security_policy") == 0,
            "Missing Content-Security-Policy header",
            "Content-Security-Policy header present",
        ),
        "url_length": (
            safe_features.get("url_length", 0) > 70,
            f"Long URL structure ({safe_features.get('url_length')} chars)",
            f"Compact URL length ({safe_features.get('url_length')} chars)",
        ),
        "external_link_ratio": (
            safe_features.get("external_link_ratio", 0) > 0.65,
            f"High ratio of external links ({int(safe_features.get('external_link_ratio', 0) * 100)}%)",
            f"Normal external link ratio ({int(safe_features.get('external_link_ratio', 0) * 100)}%)",
        ),
        "num_dots": (
            safe_features.get("num_dots", 0) > 3,
            f"Excessive subdomain dots ({safe_features.get('num_dots')} dots)",
            f"Normal dot count ({safe_features.get('num_dots')} dots)",
        ),
        "redirect_count": (
            safe_features.get("redirect_count", 0) > 1,
            f"Multiple redirect hops ({safe_features.get('redirect_count')})",
            f"Minimal redirects ({safe_features.get('redirect_count')})",
        ),
    }

    scored_factors = []
    for col, imp in zip(safe_cols, importances):
        val = safe_features.get(col, 0)
        label = FEATURE_LABELS.get(col, col)
        weight_pct = round(float(imp) * 100, 1)

        if col in risk_heuristics:
            risky, risk_desc, safe_desc = risk_heuristics[col]
            detail = risk_desc if risky else safe_desc
            direction = "Phishing Risk" if risky else "Legitimate Signal"
            relevance = float(imp) * (1.8 if risky == is_phishing else 0.7)
        else:
            detail = f"Observed value: {val}"
            direction = "Model Feature"
            relevance = float(imp)

        scored_factors.append(
            {
                "feature": label,
                "value": val,
                "importance_pct": weight_pct,
                "direction": direction,
                "detail": detail,
                "_relevance": relevance,
            }
        )

    scored_factors.sort(key=lambda x: x["_relevance"], reverse=True)
    top_5 = scored_factors[:5]
    for item in top_5:
        item.pop("_relevance", None)
    return top_5
