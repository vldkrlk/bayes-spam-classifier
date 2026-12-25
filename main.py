from pathlib import Path 
from email.parser import BytesParser
from email import policy
from itertools import chain
import re
import logging

from bs4 import BeautifulSoup 

from classifier import MultinomialNB
from utils.dataset import train_test_split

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
    spam_path = "data/spam/"
    ham_path = "data/ham/"

    ham_dir = Path(ham_path)
    spam_dir = Path(spam_path)

    nb = MultinomialNB([0, 1])

    documents = []
    labels = []

    for path in chain(ham_dir.glob("*"), spam_dir.glob("*")):
        try:
            email = get_email(path)
        except Exception:
            logging.warning("Couldn't parse email body %s/%s", path.parent, path.name)
            continue

        if email is None:
            logging.warning("Body is empty %s/%s", path.parent, path.name)
            continue
        
        label = 1 if path.parent == spam_dir else 0

        documents.append(email)
        labels.append(label)
    
    x_train, x_test, y_train, y_test = train_test_split(documents, labels, 0.2)
    nb.fit(x_train, y_train)
    
    correct = 0
    for doc, label in zip(x_test, y_test):
        predicted, probs = nb.predict(doc)
        if predicted == label:
            correct += 1

    print(f"Correct: {correct}, incorrect: {len(y_test) - correct}, {correct / len(y_test) * 100}%")

if __name__ == '__main__':
    main()
