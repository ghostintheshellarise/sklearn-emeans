"""Minimal e-means example."""

import numpy as np
from sklearn_emeans import EMeans

rng = np.random.default_rng(0)
X = rng.normal(size=(50_000, 64)).astype(np.float32)

model = EMeans(n_clusters=256, n_epochs=5, backend="auto", random_state=0, verbose=True)
labels = model.fit_predict(X)

print("centers:", model.cluster_centers_.shape)
print("inertia:", model.inertia_)
print("backend / batch / alpha0:",
      model.recipe_["backend"], model.recipe_["batch_size"], model.recipe_["alpha0"])
print("label histogram (first 8):", np.bincount(labels)[:8])
