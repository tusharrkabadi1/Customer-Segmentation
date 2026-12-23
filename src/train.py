import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from src.config import (
    CUSTOMERS_PATH,
    MODELS_DIR,
    REPORTS_DIR,
    MODEL_FILE,
    SEGMENT_NAMES_FILE,
    COMPARISON_FILE,
    SELECTION_FILE,
    SEGMENTS_FILE,
    PROFILES_FILE,
    FEATURES,
    K_RANGE,
    SELECTABLE_K,
    STABILITY_RUNS,
    STABILITY_SAMPLE,
    RANDOM_STATE,
)
from src.pipeline import ALGORITHMS, SegmentModel, build_preprocessor, fit_labels
from src.segments import centroids_from_labels, name_segments, segment_profiles


def score_clustering(scaled, labels):
    return {
        "Silhouette": silhouette_score(scaled, labels, sample_size=None),
        "Davies-Bouldin": davies_bouldin_score(scaled, labels),
        "Calinski-Harabasz": calinski_harabasz_score(scaled, labels),
        "Smallest Cluster %": np.bincount(labels).min() / len(labels) * 100,
    }


def stability(algorithm, k, scaled, reference_labels):
    """
    Refit on random 80% samples with different seeds and compare the labels
    of the sampled customers to the full-data labels (Adjusted Rand Index).
    1.0 = identical segments every time.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    scores = []
    n = len(scaled)
    for run in range(STABILITY_RUNS):
        idx = rng.choice(n, size=int(n * STABILITY_SAMPLE), replace=False)
        _, labels = fit_labels(algorithm, k, scaled[idx], seed=RANDOM_STATE + run + 1)
        scores.append(adjusted_rand_score(reference_labels[idx], labels))
    return float(np.mean(scores)), float(np.std(scores))


if __name__ == "__main__":

    customers = pd.read_parquet(CUSTOMERS_PATH)
    X = customers[FEATURES]
    print(f"Customers: {len(X):,} | features: {len(FEATURES)}")

    scaled = build_preprocessor().fit_transform(X)

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    # --------------------------------------------------
    # COMPARE ALGORITHMS AND SEGMENT COUNTS
    # --------------------------------------------------
    rows = []
    for algorithm in ALGORITHMS:
        print(f"\nFitting {algorithm}...")
        for k in K_RANGE:
            start = time.time()
            _, labels = fit_labels(algorithm, k, scaled)
            if len(np.unique(labels)) < k:
                print(f"  k={k}: produced fewer clusters than requested, skipped")
                continue
            metrics = score_clustering(scaled, labels)
            rows.append({"Algorithm": algorithm, "k": k, **metrics,
                         "Fit Time (s)": round(time.time() - start, 2)})
            print(f"  k={k}: silhouette {metrics['Silhouette']:.3f} | "
                  f"Davies-Bouldin {metrics['Davies-Bouldin']:.3f}")

    comparison = pd.DataFrame(rows)
    comparison.to_csv(COMPARISON_FILE, index=False)

    # --------------------------------------------------
    # SELECT THE MODEL
    # Highest silhouette among actionable segment counts, ignoring
    # solutions with a tiny cluster (<2% of customers).
    # --------------------------------------------------
    candidates = comparison[
        comparison["k"].isin(list(SELECTABLE_K)) & (comparison["Smallest Cluster %"] >= 2)
    ]
    best = candidates.sort_values("Silhouette", ascending=False).iloc[0]
    algorithm, k = best["Algorithm"], int(best["k"])

    print("\n========== CLUSTERING COMPARISON (actionable k) ==========")
    print(candidates.sort_values("Silhouette", ascending=False).head(8)
          .round(3).to_string(index=False))
    print(f"\nSELECTED: {algorithm} with k={k}")

    # --------------------------------------------------
    # FINAL MODEL, STABILITY AND SEGMENT NAMES
    # --------------------------------------------------
    model = SegmentModel(algorithm, k).fit(X)
    labels = model.labels_

    stab_mean, stab_std = stability(algorithm, k, scaled, labels)
    print(f"Stability (ARI over {STABILITY_RUNS} resamples): {stab_mean:.3f} +/- {stab_std:.3f}")

    centroids = centroids_from_labels(model.transform(X), labels, FEATURES)
    names = name_segments(centroids)
    customers["cluster"] = labels
    customers["segment"] = customers["cluster"].map(names)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(model.transform(X))
    customers["pc1"], customers["pc2"] = coords[:, 0], coords[:, 1]

    profiles = segment_profiles(customers)
    print("\n========== SEGMENT PROFILES ==========")
    print(profiles[["segment", "customers", "customer_share", "revenue_share",
                    "recency_days", "frequency", "monetary"]].round(3).to_string(index=False))

    joblib.dump(model, MODEL_FILE, compress=3)
    with open(SEGMENT_NAMES_FILE, "w") as file:
        json.dump({str(c): n for c, n in names.items()}, file, indent=4)

    customers.drop(columns=["first_purchase", "last_purchase"]).to_csv(SEGMENTS_FILE, index=False)
    profiles.to_csv(PROFILES_FILE, index=False)

    selection = {
        "algorithm": algorithm,
        "k": k,
        "silhouette": float(best["Silhouette"]),
        "davies_bouldin": float(best["Davies-Bouldin"]),
        "calinski_harabasz": float(best["Calinski-Harabasz"]),
        "stability_ari_mean": stab_mean,
        "stability_ari_std": stab_std,
        "pca_explained_variance": [float(v) for v in pca.explained_variance_ratio_],
        "scaled_centroids": {names[c]: centroids.loc[c].round(3).to_dict() for c in centroids.index},
    }
    with open(SELECTION_FILE, "w") as file:
        json.dump(selection, file, indent=4)

    print("\nModel and segment reports saved.")
