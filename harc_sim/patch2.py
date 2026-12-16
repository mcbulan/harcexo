import re
p='stage_lstm_pred.py'; s=open(p).read()
s=s.replace("net, hist = train_lstm_pred(TP, TR, 1600, VA)","net, hist = train_lstm_pred(TP, TR, 1200, VA)")
s=s.replace('best_it = min(hist, key=lambda z: z[1])[0]; log("best_it", best_it)',
 'best_it = min(hist, key=lambda z: z[1])[0]; log("best_it", best_it)\npickle.dump({"tp": TP, "hist": hist, "best_it": best_it, "cell_v": cell_v, "head_v": head_v, "cell": cell_v, "head": head_v, "partial": True}, open(os.path.join(OUT, f"bl_lstm_pred_tp{TP}.pkl"), "wb"))')
open(p,'w').write(s)
p='stage_inv_lstm.py'; s=open(p).read()
s=s.replace("train_lstm_inv(1600, True)","train_lstm_inv(1200, True)")
s=s.replace("net, _ = train_lstm_inv(best_it_inv, False); lstm_inv = inv_from_net(net)",
 'pickle.dump({"inv_lstm": inv_chk, "rep": rep, "partial": True}, open(os.path.join(OUT, "bl_inv_lstm.pkl"), "wb"))\nnet, _ = train_lstm_inv(best_it_inv, False); lstm_inv = inv_from_net(net)')
open(p,'w').write(s)
p='stage_gp_pred.py'; s=open(p).read()
s=s.replace("for M in (200, 400, 600):","for M in (600,):")
open(p,'w').write(s)
