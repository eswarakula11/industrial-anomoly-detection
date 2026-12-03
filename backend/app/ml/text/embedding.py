"""Text embedding and classification using sentence-transformers and sklearn."""

import numpy as np
import logging
from typing import Optional

logger = logging.getLogger("industrial_ai.text.embedding")


class TextEmbeddingModel:
    """Sentence-transformers embedding model for text representation."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None
        self.embedding_dim = 384  # MiniLM-L6-v2 dimension

    def _load_model(self):
        """Lazy-load the model on first use."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name)
                self.embedding_dim = self._model.get_sentence_embedding_dimension()
                logger.info(f"Loaded embedding model: {self.model_name} (dim={self.embedding_dim})")
            except ImportError:
                logger.warning("sentence-transformers not installed — using fallback embeddings")
                self._model = None

    def encode(self, texts: list[str]) -> np.ndarray:
        """Generate embeddings for a list of texts.

        Returns:
            embeddings: (n_texts, embedding_dim) numpy array
        """
        self._load_model()

        if self._model is not None:
            embeddings = self._model.encode(texts, show_progress_bar=False)
            return np.array(embeddings)
        else:
            # Fallback: simple bag-of-words hashing
            return self._fallback_encode(texts)

    def encode_single(self, text: str) -> np.ndarray:
        """Generate embedding for a single text."""
        return self.encode([text])[0]

    def _fallback_encode(self, texts: list[str]) -> np.ndarray:
        """Simple fallback: hash-based bag-of-words when sentence-transformers unavailable."""
        dim = self.embedding_dim
        embeddings = np.zeros((len(texts), dim))

        for i, text in enumerate(texts):
            words = text.lower().split()
            for word in words:
                idx = hash(word) % dim
                embeddings[i, idx] += 1.0

        # Normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1
        embeddings = embeddings / norms

        return embeddings


class TextClassifier:
    """Text classifier using embeddings + Logistic Regression (or BERT fine-tuning)."""

    def __init__(self, model_name: str = "logistic"):
        self.model_name = model_name
        self.embedding_model = TextEmbeddingModel()
        self._classifier = None
        self._classes = None

    def fit(self, texts: list[str], labels: list[str]) -> dict:
        """Train classifier on labeled text.

        Returns:
            dict with training metrics
        """
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score

        # Generate embeddings
        embeddings = self.embedding_model.encode(texts)

        # Train classifier
        self._classifier = LogisticRegression(
            max_iter=1000,
            random_state=42,
            C=1.0,
        )
        self._classifier.fit(embeddings, labels)
        self._classes = self._classifier.classes_.tolist()

        # Cross-validation
        cv_scores = cross_val_score(self._classifier, embeddings, labels, cv=min(5, len(set(labels))))

        train_acc = self._classifier.score(embeddings, labels)

        return {
            "train_accuracy": float(train_acc),
            "cv_mean_accuracy": float(cv_scores.mean()),
            "n_classes": len(self._classes),
            "classes": self._classes,
        }

    def predict(self, texts: list[str]) -> tuple[list[str], np.ndarray]:
        """Predict labels and probabilities.

        Returns:
            predictions: list of predicted labels
            probabilities: (n_texts, n_classes) array
        """
        if self._classifier is None:
            raise ValueError("Classifier not trained. Call fit() first.")

        embeddings = self.embedding_model.encode(texts)
        predictions = self._classifier.predict(embeddings)
        probabilities = self._classifier.predict_proba(embeddings)

        return predictions.tolist(), probabilities

    def save(self, path: str) -> None:
        """Save classifier model."""
        import pickle

        with open(path, "wb") as f:
            pickle.dump({"classifier": self._classifier, "classes": self._classes}, f)

    def load(self, path: str) -> None:
        """Load classifier model."""
        import pickle

        with open(path, "rb") as f:
            data = pickle.load(f)
            self._classifier = data["classifier"]
            self._classes = data["classes"]
