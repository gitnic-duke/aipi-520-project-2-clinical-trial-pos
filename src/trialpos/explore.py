"""
Optional unsupervised look: PCA and k-means. Moved from Daniel's notebook, section 10 (unchanged).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from .features import build_features


def pca_kmeans(df, ks=range(2, 9)):
    X_all, num_all, cat_all, _ = build_features(df)
    Xn = X_all[num_all].fillna(X_all[num_all].median())
    Xn = pd.concat([Xn.loc[:, Xn.nunique() > 1], pd.get_dummies(X_all[cat_all], dtype=int)], axis=1)
    Xs_all = StandardScaler().fit_transform(Xn)
    y_all = df.label.values

    pca = PCA().fit(Xs_all)
    cum = np.cumsum(pca.explained_variance_ratio_)
    k90 = int(np.argmax(cum >= 0.90) + 1)
    Z = pca.transform(Xs_all)
    print(f"{Xs_all.shape[1]} features -> {k90} components explain 90% of the variance")

    fig1, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(range(1, len(cum) + 1), cum, "o-", ms=3); ax[0].axhline(0.9, color="k", ls=":")
    ax[0].set(xlabel="number of components", ylabel="cumulative explained variance")
    for lab_, name in [(0, "failure"), (1, "success")]:
        ax[1].scatter(Z[y_all == lab_, 0], Z[y_all == lab_, 1], s=4, alpha=0.4, label=name)
    ax[1].set(xlabel="PC1", ylabel="PC2", title="Trials in PCA space"); ax[1].legend()
    fig1.tight_layout()

    Zk = Z[:, :k90]
    sub = np.random.RandomState(0).choice(len(Zk), min(5000, len(Zk)), replace=False)   # silhouette is O(n^2)
    ks, wcss, sils, km_labels = list(ks), [], [], {}
    for k in ks:
        km = KMeans(n_clusters=k, random_state=0, n_init=10).fit(Zk)
        wcss.append(km.inertia_); km_labels[k] = km.labels_
        sils.append(silhouette_score(Zk[sub], km.labels_[sub]))
    best_k = ks[int(np.argmax(sils))]

    fig2, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(ks, wcss, "o-"); ax[0].set(title="Elbow: WCSS vs k", xlabel="k")
    ax[1].plot(ks, sils, "o-"); ax[1].set(title="Silhouette vs k", xlabel="k")
    fig2.tight_layout()

    cl = km_labels[best_k]
    ari = adjusted_rand_score(y_all, cl)
    print(f"best k by silhouette = {best_k}; ARI(clusters, success labels) = {ari:.3f}")
    clusters = pd.DataFrame({"cluster": cl, "label": y_all, "phase": df.phase}).groupby("cluster").agg(
        n=("label", "size"), success_rate=("label", "mean"),
        most_common_phase=("phase", lambda s: s.mode().iloc[0])).round(3)
    return dict(k90=k90, best_k=best_k, ari=ari, clusters=clusters, figs=(fig1, fig2))
