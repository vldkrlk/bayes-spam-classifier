from collections import Counter

import numpy as np

from transformation import BagOfWords

class MultinomialNB:
    def __init__(self, labels: list[int], *, max_length=20):
        self.labels = labels
        self.labels_map = {label: idx for idx, label in enumerate(self.labels)} 
        self._bag_args = {"max_length": max_length} 

        self.reset_model()

    def reset_model(self):
        self.doc_counts = Counter() 
        self.vocab = set()

        self.is_ready = False
        self.bags = {label: BagOfWords(**self._bag_args) for label in self.labels} 

    def fit(self, documents: list[str], labels: list[int]):
        """Fits the model"""
        self.reset_model()

        for doc, label in zip(documents, labels, strict=True):
            self.partial_fit(doc, label)

    def partial_fit(self, doc: str, label: int):
        if label not in self.labels:
            raise ValueError(f"Invalid label {label}")

        self.is_ready = True

        doc_bag = BagOfWords(**self._bag_args)
        doc_bag.put(doc)
        
        self._update_vocab(doc_bag)
        self.bags[label] += doc_bag

        self.doc_counts[label] += 1

    def predict(self, doc: str):
        """ Returns predicted label and probabilities of each class for the given document. """

        if not self.is_ready:
            raise RuntimeError("Model is not fitted.")

        words = doc.split(" ")
        
        prior = np.zeros(len(self.labels))
        for i, count in self.doc_counts.items():
            prior[self.labels_map[i]] = count
        prior = prior / prior.sum()

        log_probs = prior
        log_probs = np.log(log_probs)
        
        total_words = {label: self.bags[label].total() for label in self.labels} 

        for w in words:
            if w not in self.vocab:
                continue

            for label in self.labels:
                count = self.bags[label].get(w)
                w_prob = (count + 1) / (len(self.vocab) + total_words[label]) # Laplace smoothing
                log_probs[self.labels_map[label]] += np.log(w_prob)

        result = np.exp(log_probs - log_probs.max())
        result = result / result.sum()

        return self.labels[np.argmax(result)], result

    def load(self, path: str):
        """Loads pretrained model"""
        raise NotImplementedError()

    def score(self, x: list[str], y: list[int], *, positive=1):
        predicted = [self.predict(doc)[0] for doc in x]
        counts = Counter((t == positive, p == positive) for t, p in zip(y, predicted, strict=True))

        tp, tn = counts[True, True], counts[False, False]
        fp, fn = counts[False, True], counts[True, False]
        
        accuracy = (tp + tn) / (tp + tn + fp + fn) if tp + fn + fp + tn != 0 else 0
        recall = tp / (tp + fn) if tp + fn != 0 else 0
        precision = tp / (tp + fp) if tp + fp != 0 else 0
 
        return {
                "true_positives": tp,
                "true_negatives": tn,
                "false_positives": fp,
                "false_negatives": fn,
                "accuracy": accuracy,
                "recall": recall,
                "precision": precision
        }
    
    def report(self, x: list[str], y: list[int]):
        print(f"| {"":<2} | {"Accuracy":<9} | {"Recall":<7} | {"Precision":<10} |")
        for label in self.labels:
            s = self.score(x, y, positive=label)
            print(f"| {label:<2} | {s['accuracy']:<9.3f} | {s['recall']:<7.3f} | {s['precision']:<10.3f} |")

    def _update_vocab(self, bag):
        for w, _ in bag:
            self.vocab.add(w)

