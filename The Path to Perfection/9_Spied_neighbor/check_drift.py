
import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

ref = pd.DataFrame({"feature_a": [10, 12, 11, 13, 12], "feature_b": [1, 2, 1, 2, 1]})
curr = pd.DataFrame({"feature_a": [50, 55, 52, 60, 58], "feature_b": [1, 2, 1, 2, 1]})

report = Report(metrics=[DataDriftPreset()])
report.run(reference_data=ref, current_data=curr)
report.save_html("drift_report.html")
