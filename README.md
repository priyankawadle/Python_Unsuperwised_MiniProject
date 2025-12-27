# Unsupervised Student Profile Clustering

Run the clustering pipeline to segment students by profile keywords.

Usage

Python 3.8+ recommended. Install dependencies:

```
pip install -r requirements.txt
```

Run the script (default CSV name `Clustering_Marketing (1).csv`):

```
python unsuperwised.py --csv "Clustering_Marketing (1).csv" --k 4 --out outputs
```

Outputs
- `outputs/clusters_output.csv`: original data with appended cluster labels
- `outputs/cluster_summary_kmeans.csv`: per-cluster aggregate stats
- `outputs/kmeans_clusters.png`: 2D embedding colored by cluster

Notes
- `hdbscan` and `umap` are optional; the script falls back to PCA if `umap` is not installed.
- Adjust `--k` to experiment with different KMeans cluster counts.
