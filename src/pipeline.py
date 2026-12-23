import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import LOG_FEATURES, LINEAR_FEATURES, RATIO_FEATURES, RANDOM_STATE

ALGORITHMS = ["K-Means", "Gaussian Mixture", "Agglomerative (Ward)"]


def build_preprocessor():
    """
    Log-transform the skewed spend / count / recency features, then put every
    feature on the same scale so no single one dominates the distances.
    """
    log_pipeline = Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
    ])
    ratio_pipeline = Pipeline([
        ("sqrt", FunctionTransformer(np.sqrt, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
    ])
    return ColumnTransformer([
        ("log", log_pipeline, LOG_FEATURES),
        ("linear", StandardScaler(), LINEAR_FEATURES),
        ("ratio", ratio_pipeline, RATIO_FEATURES),
    ])


def build_clusterer(algorithm, k, seed=RANDOM_STATE):
    if algorithm == "K-Means":
        return KMeans(n_clusters=k, n_init=20, random_state=seed)
    if algorithm == "Gaussian Mixture":
        return GaussianMixture(n_components=k, covariance_type="full", n_init=5, random_state=seed)
    if algorithm == "Agglomerative (Ward)":
        return AgglomerativeClustering(n_clusters=k, linkage="ward")
    raise ValueError(f"Unknown algorithm: {algorithm}")


def fit_labels(algorithm, k, scaled, seed=RANDOM_STATE):
    """Fit a clusterer on already-scaled data and return (model, labels)."""
    model = build_clusterer(algorithm, k, seed)
    labels = model.fit_predict(scaled)
    return model, labels


class SegmentModel:
    """
    Preprocessor + a way to assign new customers to a segment.

    K-Means and Gaussian Mixture can assign new points directly.
    Agglomerative clustering cannot, so new customers go to the nearest
    cluster centre instead.
    """

    def __init__(self, algorithm, k):
        self.algorithm = algorithm
        self.k = k

    def fit(self, X, seed=RANDOM_STATE):
        self.preprocessor = build_preprocessor().fit(X)
        scaled = self.preprocessor.transform(X)
        self.clusterer, labels = fit_labels(self.algorithm, self.k, scaled, seed)
        self.assigner = NearestCentroid().fit(scaled, labels)
        self.labels_ = labels
        return self

    def transform(self, X):
        return self.preprocessor.transform(X)

    def predict(self, X):
        scaled = self.transform(X)
        if hasattr(self.clusterer, "predict"):
            return self.clusterer.predict(scaled)
        return self.assigner.predict(scaled)
