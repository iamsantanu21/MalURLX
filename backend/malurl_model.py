"""MalURLX v2 classifier.
Step 1: character n-gram TF-IDF -> 4 linear SVMs (one per class) -> 4 scores
Step 2: 32 lexical features + the 4 scores -> gradient boosting (LightGBM by default)
The SVM scores used to train step 2 are out-of-fold, so step 2 never sees leaked labels."""
import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

from malurl_features import LEXICAL, lexical, normalize_url

CLASSES = ['benign', 'defacement', 'malware', 'phishing']


def default_booster():
    return LGBMClassifier(objective='multiclass', n_estimators=270, learning_rate=0.05,
                          num_leaves=63, colsample_bytree=0.6, min_child_samples=50,
                          random_state=42, n_jobs=-1, verbosity=-1)


class MalURLModel:
    def __init__(self, ngram_range=(2, 6), n_hash=2 ** 20, C=1.0):
        self.ngram_range, self.n_hash, self.C = ngram_range, n_hash, C
        self.hasher = HashingVectorizer(analyzer='char', ngram_range=ngram_range, n_features=n_hash,
                                        alternate_sign=False, norm=None, dtype=np.float32)

    # ---- step 1 ----
    def _tfidf(self, urls):
        return self._weight(self.hasher.transform(urls))

    def _weight(self, H):
        """Sublinear TF x IDF with L2 norm, done in place (fast for a single URL)."""
        H.data = (np.log(H.data) + 1) * self.idf[H.indices]
        return normalize(H, copy=False)

    def _svm(self, A, y):
        ms = [LinearSVC(C=self.C, dual=True, max_iter=60, tol=1e-3, random_state=42).fit(A, y == c)
              for c in range(len(CLASSES))]
        return (np.ascontiguousarray(np.vstack([m.coef_[0] for m in ms]).T, np.float32),
                np.array([m.intercept_[0] for m in ms], np.float32))

    # ---- both steps ----
    def features(self, urls):
        """36 columns for NORMALIZED urls: 32 lexical + 4 SVM scores."""
        L = np.array([lexical(u) for u in urls], np.float32)
        return np.hstack([L, self._tfidf(urls) @ self.W + self.b])

    def fit_step1(self, urls, y, groups=None, folds=5):
        """Fit TF-IDF and SVMs; return the leak-free training matrix for step 2."""
        H = self.hasher.transform(urls)
        df = np.bincount(H.indices, minlength=self.n_hash)
        self.idf = (np.log((1 + H.shape[0]) / (1 + df)) + 1).astype(np.float32)
        A = self._weight(H)
        kf = (StratifiedKFold if groups is None else StratifiedGroupKFold)(folds, shuffle=True, random_state=42)
        oof = np.zeros((len(y), len(CLASSES)), np.float32)
        for a, b in kf.split(np.zeros(len(y)), y, groups):
            W, c = self._svm(A[a], y[a])
            oof[b] = A[b] @ W + c
        self.W, self.b = self._svm(A, y)
        return np.hstack([np.array([lexical(u) for u in urls], np.float32), oof])

    def fit(self, urls, y, groups=None):
        self.booster = default_booster().fit(self.fit_step1(urls, y, groups), y)
        return self

    def predict_proba(self, raw_urls):
        """Accepts raw URLs, exactly as the browser sends them."""
        return self.booster.predict_proba(self.features([normalize_url(u) for u in raw_urls]))

    def predict(self, raw_urls):
        return [CLASSES[i] for i in self.predict_proba(raw_urls).argmax(1)]

    def save(self, path):
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path):
        m = joblib.load(path)
        m.W = np.ascontiguousarray(m.W)  # keeps single-URL prediction fast
        return m
