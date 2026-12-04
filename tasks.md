# Tasks

## Back end

- [x] get raw data (bronze)
- [x] clean data (silver)
- [x] make star tables (gold star)
- [x] make big table for models (gold OBT)
- [x] make encode/log/scale tools
- [x] check if data normal (Q-Q, KS, K²)
- [x] make before/after log pictures
- [x] make delay guess brain (MLP)
- [x] make MLP catch more late planes (recall 18% → 62%)
- [x] save MLP results to files so dashboard show them
- [x] make PCA
- [x] make DBSCAN group planes + find weird ones
- [x] make RFE
- [x] make KS line picture
- [x] fill run_pipeline.py so one command run all
- [x] (maybe) Elastic Net
- [x] take venv out of git, fix .gitignore (`*.csv`)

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
