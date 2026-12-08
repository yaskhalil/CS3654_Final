# python3 -m backend.pipeline.run_pipeline
"""
Runs entirety of backend (bronze not included, run it once to download)
"""
import runpy

# in order of what's needed
STEPS = [
    "backend.pipeline.silver",
    "backend.pipeline.gold_star",
    "backend.pipeline.gold_obt",
    "backend.pipeline.random_bias",
    "backend.stats.normality",
    "backend.metrics.log_transform_plots",
    "backend.stats.similarity",
    "backend.stats.acf",
    "backend.stats.stat_test",
    "backend.models.regression.regularization",
    "backend.models.regression.vif",
    "backend.models.reduction.pca",
    "backend.models.reduction.outliers",
    "backend.models.clustering.cluster",
    "backend.models.classification.classify",
    "backend.models.evaluation.evaluate",
]

if __name__ == "__main__":
    for step in STEPS:
        runpy.run_module(step, run_name="__main__")
