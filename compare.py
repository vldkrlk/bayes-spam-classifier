from pathlib import Path 
from itertools import chain
import logging

from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import classification_report

from utils.dataset import train_test_split
from utils.email import get_email, clean_text
from classifier import MultinomialNB as OwnMultinomialNB

def main():
    spam_path = "data/spam"
    ham_path = "data/ham"

    ham_dir = Path(ham_path)
    spam_dir = Path(spam_path)

    clf = MultinomialNB()
    own_clf = OwnMultinomialNB([0,1]) 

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

    vectorizer = CountVectorizer() 
    x_train, x_test, y_train, y_test = train_test_split(documents, labels, 0.2)
    clf.fit(vectorizer.fit_transform(x_train), y_train)
    predicted = clf.predict(vectorizer.transform(x_test))
    print("scikit:")
    print(classification_report(y_test, predicted))
    print("local implementation:")
    own_clf.fit(x_train, y_train)
    own_clf.report(x_test, y_test)

if __name__ == "__main__":
    main()
