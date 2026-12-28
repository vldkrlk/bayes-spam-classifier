from pathlib import Path 
from email.parser import BytesParser
from email import policy
import re

from bs4 import BeautifulSoup

def get_email(path: Path) -> str | None:
    parser = BytesParser(policy=policy.default).parsebytes(path.read_bytes())
    body = parser.get_body(preferencelist=("plain","html","related"))

    if body is None:
        return None

    email = body.get_content()
     
    if body.get_content_type() == "text/html":
        email = BeautifulSoup(email, "html.parser").get_text(separator=" ")

    return email

def clean_text(text: str) -> str:
    text = text.replace("'", "").replace("’", "")
    text = re.sub(r"[^a-zA-Z]+", " ", text)
    return text.strip().lower()
