# ==========================================================
# REAL-TIME PHISHING EMAIL DETECTION
# 29 FEATURES + PREPROCESSING + FEATURE SELECTION + RANDOM FOREST
# ==========================================================

import re
import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from email.parser import Parser
from email.utils import parseaddr
from urllib.parse import urlparse


# ==========================================================
# 1. LOAD NEW SAVED MODEL FILES
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "domain_model"

preprocessor = joblib.load(
    MODEL_PATH / "preprocessor.pkl"
)

selector = joblib.load(
    MODEL_PATH / "selector.pkl"
)

random_forest = joblib.load(
    MODEL_PATH / "random_forest.pkl"
)

required_features = joblib.load(
    MODEL_PATH / "required_features.pkl"
)

print("New Preprocessor Loaded Successfully!")
print("New Feature Selector Loaded Successfully!")
print("New Random Forest Model Loaded Successfully!")
print("Required Features:", len(required_features))


# ==========================================================
# 2. EMAIL FEATURE EXTRACTION
# ==========================================================

def extract_email_features(email_text):

    msg = Parser().parsestr(email_text)

    # ------------------------------------------------------
    # Extract Email Headers
    # ------------------------------------------------------

    sender = parseaddr(msg.get("From", ""))[1]

    receiver = parseaddr(msg.get("To", ""))[1]

    reply_to = parseaddr(msg.get("Reply-To", ""))[1]

    subject = msg.get("Subject", "") or ""

    sender_domain = (
        sender.split("@")[-1].lower()
        if "@" in sender else "unknown"
    )

    # Sender TLD
    sender_tld = (
        "." + sender_domain.split(".")[-1]
        if "." in sender_domain else "Unknown"
    )

    # ------------------------------------------------------
    # Extract Email Body
    # ------------------------------------------------------

    body_parts = []

    for part in msg.walk():

        if part.get_content_maintype() == "multipart":
            continue

        if part.get_content_disposition() == "attachment":
            continue

        content_type = part.get_content_type()

        if content_type in ["text/plain", "text/html"]:

            try:
                payload = part.get_payload(decode=True)

                if payload is not None:

                    charset = part.get_content_charset() or "utf-8"

                    decoded_body = payload.decode(
                        charset,
                        errors="replace"
                    )

                else:
                    decoded_body = part.get_payload()

                if isinstance(decoded_body, str):
                    body_parts.append(decoded_body)

            except Exception:
                continue

    body = "\n".join(body_parts)

    body_lower = body.lower()

    # ------------------------------------------------------
    # Authentication Features
    # ------------------------------------------------------

    auth_results = " ".join(
        msg.get_all("Authentication-Results", [])
    ).lower()

    def get_auth_result(name):

        if re.search(rf"\b{re.escape(name)}\s*=\s*pass\b", auth_results):
            return "pass"

        elif re.search(rf"\b{re.escape(name)}\s*=\s*fail\b", auth_results):
            return "fail"

        return "none"

    spf_result = get_auth_result("spf")

    dkim_result = get_auth_result("dkim")

    dmarc_result = get_auth_result("dmarc")

    # ------------------------------------------------------
    # Header Features
    # ------------------------------------------------------

    reply_to_mismatch = int(
        bool(sender and reply_to and sender.lower() != reply_to.lower())
    )

    received_headers = msg.get_all("Received", [])

    num_received_hops = len(received_headers)

    # ------------------------------------------------------
    # Subject Features
    # ------------------------------------------------------

    subject_lower = subject.lower()

    subject_length = len(subject)

    urgency_words = [
        "urgent",
        "immediately",
        "alert",
        "suspended",
        "verify",
        "action required",
        "limited time",
        "important"
    ]

    subject_has_urgency = int(
        any(word in subject_lower for word in urgency_words)
    )

    subject_has_re_fwd = int(
        bool(re.search(r"\b(re|fw|fwd)\s*:", subject_lower))
    )

    letters = [
        char for char in subject
        if char.isalpha()
    ]

    subject_all_caps_ratio = (
        sum(char.isupper() for char in letters) / len(letters)
        if letters else 0
    )

    # ------------------------------------------------------
    # URL Features
    # ------------------------------------------------------

    urls = re.findall(
        r'https?://[^\s<>"\']+',
        body,
        flags=re.IGNORECASE
    )

    # Remove common trailing punctuation
    urls = [
        url.rstrip(".,;:!?)]}")
        for url in urls
    ]

    num_links = len(urls)

    external_links = []

    for url in urls:

        hostname = (urlparse(url).hostname or "").lower()

        if hostname and hostname != sender_domain:
            external_links.append(url)

    num_external_links = len(external_links)

    # ------------------------------------------------------
    # Image Features
    # ------------------------------------------------------

    num_images = len(
        re.findall(r"<img\b", body, re.IGNORECASE)
    )

    # ------------------------------------------------------
    # Attachment Features
    # ------------------------------------------------------

    num_attachments = 0

    attachment_has_executable = 0

    executable_extensions = (
        ".exe",
        ".scr",
        ".bat",
        ".cmd",
        ".js",
        ".vbs"
    )

    for part in msg.walk():

        if part.get_content_disposition() == "attachment":

            num_attachments += 1

            filename = part.get_filename() or ""

            if filename.lower().endswith(executable_extensions):
                attachment_has_executable = 1

    # ------------------------------------------------------
    # Body Features
    # ------------------------------------------------------

    body_length = len(body)

    credential_keywords = [
        "password",
        "login",
        "credential",
        "account details",
        "verify your account"
    ]

    contains_credential_request = int(
        any(word in body_lower for word in credential_keywords)
    )

    financial_keywords = [
        "bank",
        "payment",
        "refund",
        "credit card",
        "prize",
        "money",
        "transfer"
    ]

    contains_financial_lure = int(
        any(word in body_lower for word in financial_keywords)
    )

    # ------------------------------------------------------
    # Free Email Provider
    # ------------------------------------------------------

    free_email_providers = [
        "gmail.com",
        "yahoo.com",
        "outlook.com",
        "hotmail.com",
        "icloud.com"
    ]

    is_free_email_provider = int(
        sender_domain in free_email_providers
    )

    # ------------------------------------------------------
    # URL Detailed Features
    # ------------------------------------------------------

    url_length = 0

    url_depth = 0

    num_dots_in_url = 0

    num_hyphens_in_url = 0

    num_special_chars_in_url = 0

    url_has_ip_address = 0

    url_uses_https = 0

    url_tld = "Unknown"

    url_subdomain_count = 0

    if urls:

        primary_url = urls[0]

        parsed_url = urlparse(primary_url)

        url_domain = (parsed_url.hostname or "").lower()

        url_length = len(primary_url)

        url_depth = len([
            segment
            for segment in parsed_url.path.split("/")
            if segment
        ])

        num_dots_in_url = url_domain.count(".")

        num_hyphens_in_url = url_domain.count("-")

        num_special_chars_in_url = sum(
            not char.isalnum()
            for char in primary_url
        )

        url_has_ip_address = int(
            bool(
                re.fullmatch(
                    r"\d{1,3}(?:\.\d{1,3}){3}",
                    url_domain
                )
            )
        )

        url_uses_https = int(
            parsed_url.scheme.lower() == "https"
        )

        domain_parts = url_domain.split(".")

        url_tld = (
            "." + domain_parts[-1]
            if len(domain_parts) > 1 else "Unknown"
        )

        url_subdomain_count = max(
            0,
            len(domain_parts) - 2
        )

    # ------------------------------------------------------
    # Short Email Feature
    # ------------------------------------------------------

    is_short_email = int(body_length < 100)

    # ------------------------------------------------------
    # Final 29 Features
    # ------------------------------------------------------

    features = {

        "sender_tld": sender_tld,

        "is_free_email_provider": is_free_email_provider,

        "spf_result": spf_result,

        "dkim_result": dkim_result,

        "dmarc_result": dmarc_result,

        "reply_to_mismatch": reply_to_mismatch,

        "num_received_hops": num_received_hops,

        "subject_length": subject_length,

        "subject_has_urgency": subject_has_urgency,

        "subject_has_re_fwd": subject_has_re_fwd,

        "subject_all_caps_ratio": subject_all_caps_ratio,

        "body_length": body_length,

        "num_links": num_links,

        "num_external_links": num_external_links,

        "num_images": num_images,

        "num_attachments": num_attachments,

        "attachment_has_executable": attachment_has_executable,

        "contains_credential_request": contains_credential_request,

        "contains_financial_lure": contains_financial_lure,

        "url_length": url_length,

        "url_depth": url_depth,

        "num_dots_in_url": num_dots_in_url,

        "num_hyphens_in_url": num_hyphens_in_url,

        "num_special_chars_in_url": num_special_chars_in_url,

        "url_has_ip_address": url_has_ip_address,

        "url_uses_https": url_uses_https,

        "url_tld": url_tld,

        "url_subdomain_count": url_subdomain_count,

        "is_short_email": is_short_email

    }

    return features


# ==========================================================
# 3. PREDICTION FUNCTION
# ==========================================================

def predict_email(email_text):

    if not isinstance(email_text, str) or not email_text.strip():
        raise ValueError("Please provide a valid email text.")

    # Extract features
    features = extract_email_features(email_text)

    # Create DataFrame in exact training feature order
    email_df = pd.DataFrame([features])

    email_df = email_df.reindex(
        columns=required_features
    )

    print("\n========== FEATURE EXTRACTION CHECK ==========")

    print(email_df.T.to_string())

    print("\nInput Shape:", email_df.shape)

    # ------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------

    X_preprocessed = preprocessor.transform(email_df)

    print("\nPreprocessing Completed!")

    print("Preprocessed Shape:", X_preprocessed.shape)

    # ------------------------------------------------------
    # Feature Selection
    # ------------------------------------------------------

    X_selected = selector.transform(X_preprocessed)

    print("\nFeature Selection Completed!")

    print("Selected Shape:", X_selected.shape)

    # ------------------------------------------------------
    # Random Forest Prediction
    # ------------------------------------------------------

    prediction = random_forest.predict(X_selected)[0]

    probabilities = random_forest.predict_proba(X_selected)[0]

    class_probabilities = dict(
        zip(random_forest.classes_, probabilities)
    )

    legitimate_probability = (
        class_probabilities.get(0, 0) * 100
    )

    phishing_probability = (
        class_probabilities.get(1, 0) * 100
    )

    if prediction == 0:

        final_prediction = "LEGITIMATE EMAIL"

    else:

        final_prediction = "PHISHING EMAIL"

    return {

        "prediction": final_prediction,

        "legitimate_probability": round(
            float(legitimate_probability), 2
        ),

        "phishing_probability": round(
            float(phishing_probability), 2
        )

    }


# ==========================================================
# 4. TEST EMAIL
# ==========================================================

if __name__ == "__main__":

    email_text = """
From: security-alert@suspicious-login.com
To: user@gmail.com
Subject: URGENT! Your Account Will Be Suspended
Reply-To: attacker@unknown-domain.com

Dear Customer,

Your bank account will be permanently suspended today.

We detected unusual activity. You must verify your account
immediately to avoid losing access.

Click this link now:
http://192.168.1.10/verify-account/login

Enter your username, password, credit card number and OTP
to restore your account.

Failure to verify immediately will result in account closure.

Security Department
"""

    result = predict_email(email_text)

    print("\n========== FINAL PREDICTION ==========")

    print(
        "Final Prediction:",
        result["prediction"]
    )

    print(
        "Legitimate Probability:",
        result["legitimate_probability"],
        "%"
    )

    print(
        "Phishing Probability:",
        result["phishing_probability"],
        "%"
    )

    print("======================================")