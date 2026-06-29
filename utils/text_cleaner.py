import re

def remove_urls_emails_phones(text: str) -> str:
    text=re.sub(r"https?://\S+|www\.\S+", " ", text)
    text=re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", " ", text)
    text=re.sub(r"(\+?\d{1,3}[-.\s]?)?\d{10}|\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}", " ", text)
    return text

def remove_special_chars(text: str) -> str:
    text=re.sub(r"[•▪■◦‣·●○]", " ", text)
    text=re.sub(r"[^A-Za-z0-9\s.,;:/()#+\-]", " ", text)
    return text


def normalize_whitespace(text: str) -> str:
    text=re.sub(r"[ \t]+", " ", text)
    text=re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def clean_text(text: str) -> str:
    if not text:
        return ""
    text=remove_urls_emails_phones(text)
    text=remove_special_chars(text)
    text=normalize_whitespace(text)
    return text
