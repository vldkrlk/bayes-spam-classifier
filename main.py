from pathlib import Path 
from email.parser import BytesParser
from email import policy
from itertools import chain
import re
import logging

from bs4 import BeautifulSoup 

from transformation import BagOfWords

def get_email(path: Path) -> str | None:
    parser = BytesParser(policy=policy.default).parsebytes(path.read_bytes())
    body = parser.get_body(preferencelist=("plain","html","related"))

    if body is None:
        return None

    email = body.get_content()
     
    if body.get_content_type() == "text/html":
        email = BeautifulSoup(email, "html.parser").get_text()

    email = re.sub(r'[^a-zA-Z\s]', '', email)
    email = re.sub(r'\s+', ' ', email).strip()

    email = email.lower()

    return email

def main():
    ham_dir = Path("data/ham/")
    spam_dir = Path("data/spam/")

    bag = BagOfWords(max_length=40)

    for path in chain(ham_dir.glob("*"), spam_dir.glob("*")):
        try:
            email = get_email(path)
        except Exception:
            logging.warning("Couldn't parse email body %s/%s", path.parent, path.name)
            continue
        
        if email is None:
            logging.warning("Body is empty %s/%s", path.parent, path.name)
            continue
        
        bag.put(email)
                        
    print(bag)

if __name__ == '__main__':
    main()
