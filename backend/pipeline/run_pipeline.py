# python3 -m backend.pipeline.run_pipeline
"""
Runs entirety of backend
"""

import os
import runpy
from backend.logger import logger

BRONZE_PATH = "data/bronze/flights.csv"

# in order of what's needed
STEPS = [
    "backend.pipeline.silver",
    "backend.pipeline.gold_star",
    "backend.pipeline.gold_obt",
    "backend.stats.normality",
    "backend.metrics.log_transform_plots",
    "backend.models.pca",
    "backend.models.dbscan",
    "backend.models.rfe",
    "backend.models.classify",
]

if __name__ == "__main__":
    for step in STEPS:
        logger.info(f"====== Running {step} ======")
        runpy.run_module(step, run_name="__main__")

    logger.info("====== Done ======")
