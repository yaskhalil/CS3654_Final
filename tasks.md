# Tasks

## Back end

### Keep (already meets the spec)
- [x] bronze / gold star / gold OBT
- [x] encode / log / scale tools (transform.py)
- [x] normality checks (Q-Q, KS, K²): supports the log step + Q-Q plot
- [x] before/after log pictures

### Light fix
- [x] silver: keep cleaning as is, also save cleaned head + describe() + rows dropped to reports/ (req 1)
- [x] classify.py (MLP) → removed, Predict tab will use the best of the 4 classifiers

### Replace
- [x] regression.py (ElasticNetCV only) → regression/regularization.py: Lasso, Ridge, Elastic Net side by side (req 6)
- [x] pca.py → reduction/pca.py: add singular values + condition number (req 7)
- [x] dbscan.py (outliers) → reduction/outliers.py: IQR detect + remove (req 7)
- [x] dbscan.py (clusters) → clustering/cluster.py: k-means + GMM, pick k by silhouette (req 10)
- [x] rfe.py → remove (not in spec)

### Add
- [x] pipeline/random_bias.py: sample, shuffle, train/test split + bias notes (req 2)
- [x] stats/similarity.py: covariance, Pearson matrix, Euclidean/Manhattan/cosine (req 3)
- [x] stats/acf.py: ACF + correlogram of daily mean arr_delay (req 4)
- [x] stats/stat_test.py: t-test EWR vs JFK delay, F-test across carriers (req 5)
- [x] regression/vif.py: VIF per feature (req 6)
- [x] classification/classify.py: KNN, Tree, Naive Bayes, LDA compared (req 8)
- [x] evaluation/evaluate.py: 5-fold CV scores, ROC/AUC, confusion matrices (req 9)
- [x] all report numbers rounded to 2 decimals
- [x] update run_pipeline.py (last)

## Front end

- [x] make dashboard with tabs
- [x] make carrier, origin, delay filters
- [x] make delay histogram + carrier bar chart
- [x] use silver data, not bronze
- [x] add origin + dest bar charts
- [x] add box plots + scatter plots
- [x] show normality results + Q-Q pictures
- [x] show PCA + DBSCAN pictures
- [x] show MLP confusion matrix + top features
- [x] make Prediction tab (user type flight, MLP guess late or not)
- [x] make "How to Use" pop-up
- [x] test, debug, and style the frontend
- [ ] Dockerize program
- [ ] Deploy on GCP with public URL
