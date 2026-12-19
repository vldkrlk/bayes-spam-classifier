import numpy as np

class MultinomialNB():

    vocab = []
    prior = np.array()
    classes = np.array()

    is_fit = False

    def __init__(self, classes):
        self.classes = classes
        pass

    def fit(self, x, y, classes):
        """Fits the model, more later...
        """
        pass

    def partial_fit(self, x, y, classes=None):
        pass

    def predict(self, doc):
        """ Predicts the class 
        """
        if not is_fit:
            raise RuntimeError()

    def load(self, path: str):
        """Loads pretrained model
        """
        pass

