L = open("train_baselines.py").read().split("\n")
def seg(a, b): return "\n".join(L[a - 1:b])   # satır a..b dahil
header = seg(1, 63)
torch_part = seg(80, 129)
bench_part = seg(145, 169)
inv_lstm = seg(170, 213).replace("train_lstm_inv(2400, True)", "train_lstm_inv(1600, True)")
gp_inv = seg(214, 237)
open("stage_gp_pred.py", "w").write(header + "\n" + seg(64, 79) + '''
rep["val_rmse_esn_Nm"] = rep.get("val_rmse_esn_Nm")
pickle.dump({"pred_gp": gp_pred, "rep": rep}, open(os.path.join(OUT, "bl_gp_pred.pkl"), "wb")); log("TAMAM gp_pred", time.time() - t0)
''')
open("stage_lstm_pred.py", "w").write(header + "\nt0 = time.time()\n" + torch_part + '''
TP = int(sys.argv[1]); torch.set_num_threads(4)
net, hist = train_lstm_pred(TP, TR, 1600, VA)
cell_v, head_v = net_to_cell(net), head_np(net)
best_it = min(hist, key=lambda z: z[1])[0]; log("best_it", best_it)
net, _ = train_lstm_pred(TP, list(range(16)), best_it, None)
pickle.dump({"tp": TP, "hist": hist, "best_it": best_it, "cell_v": cell_v, "head_v": head_v,
             "cell": net_to_cell(net), "head": head_np(net)}, open(os.path.join(OUT, f"bl_lstm_pred_tp{TP}.pkl"), "wb")); log("TAMAM lstm_pred", TP, time.time() - t0)
''')
open("stage_inv_lstm.py", "w").write(header + "\nt0 = time.time()\n" + seg(80, 84) + "\ntorch.set_num_threads(4)\n" + bench_part + "\n" + inv_lstm + '''
pickle.dump({"inv_lstm": lstm_inv, "rep": rep}, open(os.path.join(OUT, "bl_inv_lstm.pkl"), "wb")); log("TAMAM inv_lstm", time.time() - t0)
''')
open("stage_inv_gp.py", "w").write(header + "\nt0 = time.time()\nimport torch\n" + bench_part + "\n" + gp_inv + '''
pickle.dump({"inv_gp": gp_inv, "rep": rep}, open(os.path.join(OUT, "bl_inv_gp.pkl"), "wb")); log("TAMAM inv_gp", time.time() - t0)
''')
