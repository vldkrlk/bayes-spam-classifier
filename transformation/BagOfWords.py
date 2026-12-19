from collections import Counter

class BagOfWords():
    def __init__(self, max_length=None):
        self.max_length = max_length
        self._bag = Counter()

    def put(self, text: str):
        words = text.split()
        for w in words:
            if self.max_length is not None and len(w) > self.max_length:
                continue
            self._bag[w] += 1

    def get(self, word: str) -> int:
        return self._bag[word]

    def get_top(self, n: int):
        return self._bag.most_common(n)

    def total(self) -> int:
        return self._bag.total()

    def print_top(self, n: int):
        for word, count in self.get_top(n):
            print(word, count)

    def __repr__(self):
        return f"Total words: {self.total()}\n{"\n".join([f"{word}, {count}" for word, count in self.get_top(10)])}\n..." 
