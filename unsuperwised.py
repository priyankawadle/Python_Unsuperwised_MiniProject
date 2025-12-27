import argparse
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

try:
    import umap
except Exception:
    umap = None

try:
    import hdbscan
except Exception:
    hdbscan = None


def load_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df


def pick_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    numeric = df.select_dtypes(include=[np.number])
    # Prefer the explicit keyword columns if present; otherwise use numeric set
    keywords = [
        "basketball",
        "football",
        "soccer",
        "softball",
        "volleyball",
        "swimming",
        "cheerleading",
        "baseball",
        "tennis",
        "sports",
        "cute",
        "sexy",
        "hot",
        "hair",
        "dress",
        "blonde",
        "clothes",
        "kissed",
        "dance",
        "band",
        "music",
        "rock",
        "mall",
        "shopping",
        "god",
        "church",
        "jesus",
        "bible",
        "hollister",
        "abercrombie",
        "die",
        "death",
        "drunk",
        "drugs",
        "NumberOffriends",
        "age",
        "gradyear",
    ]

    avail = [c for c in keywords if c in df.columns]
    if avail:
        X = df[avail].copy()
        # include other numeric fields not in keyword list to preserve demographics
        for c in numeric.columns:
            if c not in X.columns:
                X[c] = numeric[c]
    else:
        X = numeric.copy()

    # coerce any non-numeric cells to numeric where possible, fill remaining NA with 0
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(0)
    return X


def preprocess(X: pd.DataFrame) -> np.ndarray:
    X = X.copy()
    # Small log transform for friend counts if present
    if "NumberOffriends" in X.columns:
        X["NumberOffriends"] = np.log1p(X["NumberOffriends"])

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    return Xs


def reduce_dim(Xs: np.ndarray, n_components=10) -> np.ndarray:
    n_components = min(n_components, Xs.shape[1])
    if umap is not None:
        reducer = umap.UMAP(n_components=2, random_state=42)
        return reducer.fit_transform(Xs)
    else:
        pca = PCA(n_components=2, random_state=42)
        return pca.fit_transform(Xs)


def run_kmeans(Xs: np.ndarray, k=4):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(Xs)
    score = None
    try:
        score = silhouette_score(Xs, labels)
    except Exception:
        score = None
    return labels, score


def run_hdbscan(Xs: np.ndarray):
    if hdbscan is None:
        return None
    clusterer = hdbscan.HDBSCAN(min_cluster_size=15)
    labels = clusterer.fit_predict(Xs)
    return labels


def save_outputs(df: pd.DataFrame, out_dir: Path, emb: np.ndarray):
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "clusters_output.csv", index=False)
    # cluster summary
    if "cluster_kmeans" in df.columns:
        summary = df.groupby("cluster_kmeans").mean(numeric_only=True)
        summary["count"] = df.groupby("cluster_kmeans").size()
        summary.to_csv(out_dir / "cluster_summary_kmeans.csv")

    if "cluster_hdbscan" in df.columns:
        summary = df.groupby("cluster_hdbscan").mean(numeric_only=True)
        summary["count"] = df.groupby("cluster_hdbscan").size()
        summary.to_csv(out_dir / "cluster_summary_hdbscan.csv")

    # scatter plot
    plt.figure(figsize=(8, 6))
    palette = sns.color_palette("tab10")
    if "cluster_kmeans" in df.columns:
        sns.scatterplot(x=emb[:, 0], y=emb[:, 1], hue=df["cluster_kmeans"], palette=palette, s=40)
        plt.title("KMeans clusters (2D embedding)")
        plt.legend(title="cluster", bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(out_dir / "kmeans_clusters.png", dpi=150)
        plt.close()

    if "cluster_hdbscan" in df.columns:
        plt.figure(figsize=(8, 6))
        sns.scatterplot(x=emb[:, 0], y=emb[:, 1], hue=df["cluster_hdbscan"], palette=palette, s=40)
        plt.title("HDBSCAN clusters (2D embedding)")
        plt.legend(title="cluster", bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(out_dir / "hdbscan_clusters.png", dpi=150)
        plt.close()


def main():
    p = argparse.ArgumentParser(description="Unsupervised clustering pipeline for student profile keywords")
    p.add_argument("--csv", default="Clustering_Marketing (1).csv", help="Input CSV file")
    p.add_argument("--k", type=int, default=4, help="K for KMeans")
    p.add_argument("--out", default="outputs", help="Output directory")
    args = p.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise SystemExit(f"CSV file not found: {csv_path}")

    df = load_data(csv_path)
    Xdf = pick_feature_matrix(df)
    Xs = preprocess(Xdf)

    # dimensionality reduction for plotting
    emb = reduce_dim(Xs, n_components=2)

    # KMeans
    labels_k, sil = run_kmeans(Xs, k=args.k)
    df["cluster_kmeans"] = labels_k
    if sil is not None:
        print(f"KMeans silhouette score: {sil:.4f}")

    # HDBSCAN (optional)
    if hdbscan is not None:
        labels_h = run_hdbscan(Xs)
        if labels_h is not None:
            df["cluster_hdbscan"] = labels_h
            print(f"HDBSCAN found {len(set(labels_h)) - (1 if -1 in labels_h else 0)} clusters (noise labeled -1)")
    else:
        warnings.warn("hdbscan not installed; skipping HDBSCAN clustering")

    out_dir = Path(args.out)
    save_outputs(df, out_dir, emb)
    print(f"Outputs written to: {out_dir}")


if __name__ == "__main__":
    main()
