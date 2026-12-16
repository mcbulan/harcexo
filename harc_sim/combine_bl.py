"""Aşama çıktılarını birleştirir -> outputs/models_bl.pkl + baseline_train_report.json"""
import os, sys, pickle, json
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baselines import *
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
ld = lambda n: pickle.load(open(os.path.join(OUT, n), "rb"))
a, b0, b1, c, e = ld("bl_gp_pred.pkl"), ld("bl_lstm_pred_tp0.pkl"), ld("bl_lstm_pred_tp1.pkl"), ld("bl_inv_lstm.pkl"), ld("bl_inv_gp.pkl")
rep = {}
for x in (a, c, e): rep.update(x["rep"])
lstm_pred = LSTMPredictor([b0["cell"], b1["cell"]], [b0["head"], b1["head"]])
D = np.load(os.path.join(OUT, "train_data.npz")); FE, TA = D["feats"], D["taus"]; T = FE.shape[1]
S_H, WASH = 20, 400
lv = LSTMPredictor([b0["cell_v"], b1["cell_v"]], [b0["head_v"], b1["head_v"]]); err = []
for s in range(12, 16):
    lv.reset(); out = np.array([lv.step(FE[s][k], 0.1) for k in range(T)]); err.append(out[WASH:T - S_H] - TA[s][WASH + S_H:T])
rep["val_rmse_lstm_Nm"] = float(np.sqrt((np.vstack(err) ** 2).mean()))
rep["lstm_pred_hist"] = {"hip": b0["hist"], "knee": b1["hist"]}; rep["lstm_pred_best_it"] = [b0["best_it"], b1["best_it"]]
gp_pred, lstm_inv, gp_inv = a["pred_gp"], c["inv_lstm"], e["inv_gp"]
rep["macs"] = dict(gp_pred=gp_pred.macs, lstm_pred=lstm_pred.macs, lstm_inv=lstm_inv.macs, gp_inv=gp_inv.macs)
pickle.dump({"pred_gp": gp_pred, "pred_lstm": lstm_pred, "inv_lstm": lstm_inv, "inv_gp": gp_inv}, open(os.path.join(OUT, "models_bl.pkl"), "wb"))
json.dump(rep, open(os.path.join(OUT, "baseline_train_report.json"), "w"), indent=1, default=float)
print(json.dumps(rep, indent=1, default=float))
