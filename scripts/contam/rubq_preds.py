"""released chopper-0.31B on RuBQReranking with per-query predictions saved (for the adamo1139 contamination check, results#870).
usage: python rubq_preds.py <out dir>   (writes <out dir>/predictions/RuBQReranking_predictions.json)"""
import importlib.util, sys
from pathlib import Path
import mteb
spec = importlib.util.spec_from_file_location("cm", Path(__file__).with_name("chopper_models.py"))
cm = importlib.util.module_from_spec(spec); spec.loader.exec_module(cm)
m = cm.ChopperWrapper("wiiiktor/chopper-0.31B", variant="base")
m.mteb_model_meta = cm.chopper_031b.model_copy(update={"name": "wiiiktor/chopper-rubqcheck", "revision": "local"})
O = sys.argv[1] if len(sys.argv) > 1 else "rubq_out"
r = mteb.evaluate(m, mteb.get_task("RuBQReranking"), cache=mteb.ResultCache(O), prediction_folder=O + "/predictions")
print("RUBQ", r[0].scores["test"][0]["main_score"], flush=True)
