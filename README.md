# Bayes Spam Classifier

An email spam classifier built on a Multinomial Naive Bayes model that is implemented from scratch in Python. 

## Results

Test set: 609 emails (509 ham, 100 spam), 80/20 split, seed 1.

| Implementation | Accuracy | Spam precision | Spam recall |
|----------------|----------|----------------|-------------|
| This project   | 0.992    | 1.00           | 0.95        |
| scikit-learn   | 0.99     | 1.00           | 0.93        |

Confusion matrix of this implementation:

|                 | Predicted ham | Predicted spam |
|-----------------|---------------|----------------|
| **Actual ham**  | 509           | 0              |
| **Actual spam** | 5             | 95             |

No legitimate email was marked as spam, and 5 spam emails were missed.

The scikit-learn model uses the default `CountVectorizer` tokenizer, which differs slightly from the one in this project (for example, it drops one-letter words), so the numbers are not expected to match exactly.

## How it works

1. **Parsing.** The plain-text body is extracted from each email. HTML-only emails are converted to text with BeautifulSoup.
2. **Cleaning.** Apostrophes are removed, every other non-Latin-letter sequence becomes a space, and the text is lowercased.
3. **Bag of words.** Word counts are collected per class. Words longer than 20 characters are ignored.
4. **Classification.** For each class the model computes

   $$\log P(c) + \sum_{w \in d} \log \frac{\text{count}(w, c) + 1}{N_c + |V|}$$

   where `P(c)` is the share of training emails in class `c`, `N_c` is the number of words in that class and `|V|` is the vocabulary size. Words that are not in the vocabulary are skipped.

Adding 1 (Laplace smoothing) prevents zero probabilities, and summing logarithms prevents numerical underflow.

## Getting started

Requires Python 3.12 or newer.

```bash
git clone https://github.com/vldkrlk/bayes-spam-classifier.git
cd bayes-spam-classifier
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Dataset

The project uses the [SpamAssassin public corpus](https://spamassassin.apache.org/old/publiccorpus/): `20021010_easy_ham.tar.bz2` and `20021010_spam.tar.bz2`.

Extract the emails into the following folders, and delete the `cmds` file from each archive if present, as it is not an email:

```
data/
├── ham/
└── spam/
```

Emails that cannot be parsed or have no body are skipped with a warning.

### Run

Train and evaluate the model:

```bash
python main.py
```

Compare with scikit-learn:

```bash
pip install -r requirements-dev.txt
python compare.py
```

## Usage in code

```python
from classifier import MultinomialNB
from utils.email import clean_text

model = MultinomialNB([0, 1])  # 0 = ham, 1 = spam
model.fit(
    [clean_text("See you at the meeting"), clean_text("Win free money now")],
    [0, 1],
)

label, probabilities = model.predict(clean_text("Free money!"))
```

## Limitations

- Only Latin letters are kept, so the model is suited to English emails.
- Email headers, including the subject, are ignored.
- Only single words are used, without n-grams.
- Results come from one split of an old and fairly easy dataset, so real-world performance is likely to be lower.
- Saving and loading a trained model is not implemented yet.

## License

[MIT](LICENSE)
