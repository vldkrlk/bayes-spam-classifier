from pathlib import Path 
from itertools import chain
import logging

from classifier import MultinomialNB
from utils.dataset import train_test_split
from utils.email import get_email, clean_text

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

        documents.append(clean_text(email))
        labels.append(label)
    
    x_train, x_test, y_train, y_test = train_test_split(documents, labels, 0.2)
    nb.fit(x_train, y_train)
    print(nb.score(x_test, y_test))

if __name__ == '__main__':
    main()
