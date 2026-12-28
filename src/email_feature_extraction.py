
import re
import numpy as np
from email import policy
from email.parser import Parser
from email.utils import parseaddr, parsedate_to_datetime
from urllib.parse import urlparse
from datetime import datetime, timezone

try:
    import whois
except ImportError:
    whois = None

try:
    from spellchecker import SpellChecker
except ImportError:
    SpellChecker = None


def get_domain_age_days(domain):
    if not domain or whois is None:
        return np.nan

    try:
        info = whois.whois(domain)
        creation_date = info.creation_date

        if isinstance(creation_date, list):
            creation_date = creation_date[0]

        if creation_date is None:
            return np.nan

        if creation_date.tzinfo is None:
            creation_date = creation_date.replace(
                tzinfo=timezone.utc
            )

        return (datetime.now(timezone.utc) - creation_date).days

    except Exception:
        return np.nan


def extract_email_features(email_text):

    msg = Parser(policy=policy.default).parsestr(email_text)

    sender = msg.get("From", "")
    receiver = msg.get("To", "")
    subject = str(msg.get("Subject", ""))
    reply_to = msg.get("Reply-To", "")

    sender_address = parseaddr(str(sender))[1]
    reply_address = parseaddr(str(reply_to))[1]

    sender_domain = (
        sender_address.split("@")[-1].lower()
        if "@" in sender_address else ""
    )

    # Extract email body
    body = ""

    for part in msg.walk():
        if part.get_content_type() == "text/plain":
            try:
                body += str(part.get_content())
            except Exception:
                pass

    if not body:
        body = subject

    body_lower = body.lower()
    subject_lower = subject.lower()

    # URL extraction
    urls = re.findall(
        r'https?://[^\s<>"\']+',
        body
    )

    num_links = len(urls)
    primary_url = urls[0] if urls else ""

    parsed_url = urlparse(primary_url) if primary_url else None
    hostname = parsed_url.hostname or "" if parsed_url else ""

    # Sender domain features
    sender_tld = (
        "." + sender_domain.split(".")[-1]
        if "." in sender_domain else ""
    )

    free_providers = [
        "gmail.com", "yahoo.com", "outlook.com",
        "hotmail.com", "live.com"
    ]

    is_free_email_provider = int(
        sender_domain in free_providers
    )

    sender_age = get_domain_age_days(sender_domain)

    # Subject features
    urgency_words = [
        "urgent", "immediately", "verify",
        "suspended", "action required", "warning"
    ]

    subject_has_urgency = int(
        any(word in subject_lower for word in urgency_words)
    )

    subject_has_re_fwd = int(
        bool(re.match(r"^\s*(re|fwd?|fw)\s*:", subject_lower))
    )

    letters = [c for c in subject if c.isalpha()]

    subject_all_caps_ratio = (
        sum(c.isupper() for c in letters) / len(letters)
        if letters else 0
    )

    # Header features
    received_headers = msg.get_all("Received", [])
    reply_to_mismatch = int(
        bool(reply_address and sender_address)
        and reply_address.split("@")[-1].lower()
        != sender_domain
    )

    header_anomaly_score = (
        int(not sender)
        + int(bool(reply_address and reply_to_mismatch))
        + int(not msg.get("Return-Path"))
        + int(not received_headers)
    )

    # Attachment and image features
    num_attachments = 0
    num_images = 0
    attachment_has_executable = 0
    html_parts = 0

    executable_extensions = (
        ".exe", ".scr", ".bat", ".cmd", ".js", ".vbs"
    )

    for part in msg.walk():

        content_type = part.get_content_type()
        filename = part.get_filename()

        if content_type.startswith("image/"):
            num_images += 1

        if filename:
            num_attachments += 1

            if filename.lower().endswith(executable_extensions):
                attachment_has_executable = 1

        if content_type == "text/html":
            html_parts += 1

    text_to_html_ratio = (
        len(body) / (len(body) + 1)
        if html_parts == 0
        else len(body) / max(len(body) + len(str(html_parts)), 1)
    )

    # Body features
    credential_words = [
        "password", "login", "credential",
        "verify your account", "account details"
    ]

    contains_credential_request = int(
        any(word in body_lower for word in credential_words)
    )

    financial_words = [
        "bank", "payment", "credit card",
        "refund", "money", "transaction"
    ]

    contains_financial_lure = int(
        any(word in body_lower for word in financial_words)
    )

    brand_names = [
        "paypal", "amazon", "microsoft",
        "google", "apple", "netflix", "facebook"
    ]

    brand_name_in_body = int(
        any(brand in body_lower for brand in brand_names)
    )

    misspelling_count = np.nan

    if SpellChecker is not None:
        spell = SpellChecker()
        words = re.findall(r"\b[a-zA-Z]+\b", body)
        misspelling_count = len(
            spell.unknown([word.lower() for word in words])
        )

    # URL features
    url_length = len(primary_url)
    url_depth = (
        len([p for p in parsed_url.path.split("/") if p])
        if parsed_url else 0
    )

    num_dots_in_url = primary_url.count(".")
    num_hyphens_in_url = primary_url.count("-")

    num_special_chars_in_url = len(
        re.findall(r"[^a-zA-Z0-9]", primary_url)
    )

    url_has_ip_address = 0

    if hostname:
        import ipaddress
        try:
            ipaddress.ip_address(hostname)
            url_has_ip_address = 1
        except ValueError:
            pass

    url_uses_https = int(
        bool(parsed_url and parsed_url.scheme == "https")
    )

    url_tld = (
        hostname.split(".")[-1]
        if "." in hostname else ""
    )

    url_subdomain_count = (
        max(0, len(hostname.split(".")) - 2)
        if hostname else 0
    )

    url_domain_age_days = (
        get_domain_age_days(hostname)
        if hostname else np.nan
    )

    url_contains_brand = int(
        any(brand in url.lower()
            for url in urls for brand in brand_names)
    )

    # External links
    num_external_links = 0

    for url in urls:
        host = (urlparse(url).hostname or "").lower()

        if host.startswith("www."):
            host = host[4:]

        if host and host != sender_domain:
            num_external_links += 1

    external_link_ratio = (
        num_external_links / num_links
        if num_links > 0 else 0
    )

    image_to_link_ratio = (
        num_images / num_links
        if num_links > 0 else 0
    )

    # Authentication features
    auth_results = str(
        msg.get("Authentication-Results", "")
    ).lower()

    def get_auth_result(name):
        if re.search(rf"\b{name}\s*=\s*pass\b", auth_results):
            return 1
        if re.search(rf"\b{name}\s*=\s*fail\b", auth_results):
            return 0
        return np.nan

    # Date features
    time_of_day_hour = np.nan
    day_of_week = np.nan

    try:
        email_date = parsedate_to_datetime(str(msg.get("Date")))
        time_of_day_hour = email_date.hour
        day_of_week = email_date.weekday()
    except Exception:
        pass

    # All 47 required model features
    email_features = {
        "sender_domain": sender_domain,
        "sender_tld": sender_tld,
        "sender_domain_age_days": sender_age,
        "is_free_email_provider": is_free_email_provider,
        "spf_result": get_auth_result("spf"),
        "dkim_result": get_auth_result("dkim"),
        "dmarc_result": get_auth_result("dmarc"),
        "reply_to_mismatch": reply_to_mismatch,
        "num_received_hops": len(received_headers),
        "header_anomaly_score": header_anomaly_score,
        "subject_length": len(subject),
        "subject_has_urgency": subject_has_urgency,
        "subject_has_re_fwd": subject_has_re_fwd,
        "subject_all_caps_ratio": subject_all_caps_ratio,
        "body_length": len(body),
        "num_links": num_links,
        "num_external_links": num_external_links,
        "num_images": num_images,
        "num_attachments": num_attachments,
        "attachment_has_executable": attachment_has_executable,
        "text_to_html_ratio": text_to_html_ratio,
        "contains_credential_request": contains_credential_request,
        "contains_financial_lure": contains_financial_lure,
        "misspelling_count": misspelling_count,
        "brand_name_in_body": brand_name_in_body,
        "url_length": url_length,
        "url_depth": url_depth,
        "num_dots_in_url": num_dots_in_url,
        "num_hyphens_in_url": num_hyphens_in_url,
        "num_special_chars_in_url": num_special_chars_in_url,
        "url_has_ip_address": url_has_ip_address,
        "url_uses_https": url_uses_https,
        "url_domain_age_days": url_domain_age_days,
        "url_domain_alexa_rank": np.nan,
        "url_redirects": np.nan,
        "url_contains_brand": url_contains_brand,
        "url_tld": url_tld,
        "url_subdomain_count": url_subdomain_count,
        "page_has_login_form": np.nan,
        "page_has_favicon_mismatch": np.nan,
        "geographic_origin": np.nan,
        "time_of_day_hour": time_of_day_hour,
        "day_of_week": day_of_week,
        "external_link_ratio": external_link_ratio,
        "image_to_link_ratio": image_to_link_ratio,
        "sender_domain_age_years": (
            sender_age / 365 if not np.isnan(sender_age) else np.nan
        ),
        "is_short_email": int(len(body) < 100)
    }

    return email_features
