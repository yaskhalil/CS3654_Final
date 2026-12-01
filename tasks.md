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
- [ ] save MLP results to files so dashboard show them
- [x] make PCA
- [x] make DBSCAN group planes + find weird ones
- [ ] make RFE
- [ ] make KS line picture
- [ ] fill run_pipeline.py so one command run all
- [ ] write tests
- [ ] (maybe) Elastic Net
- [ ] take venv out of git, fix .gitignore (`*.csv`)

## Front end

- [x] make dashboard with tabs
- [x] make carrier, origin, delay filters
- [x] make delay histogram + carrier bar chart
- [ ] use silver data, not bronze
- [ ] add origin + dest bar charts
- [ ] add box plots + scatter plots
- [ ] show normality results + Q-Q pictures
- [ ] show PCA + DBSCAN pictures
- [ ] show MLP confusion matrix + top features
- [ ] make Prediction tab (user type flight, MLP guess late or not)
- [ ] make "How to Use" pop-up
- [ ] Dockerize program
- [ ] Deploy on GCP with public URL
