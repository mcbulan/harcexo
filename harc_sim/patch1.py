s = open("controllers.py").read()
s = s.replace('''        pb = np.clip(Phi @ self.inv.w0, 0, 1.05)                      # taban (normalize)''',
'''        pb = np.clip(self.inv.base(Phi) if hasattr(self.inv, "base") else Phi @ self.inv.w0, 0, 1.05)   # taban (normalize)''')
old = s[s.index('        self.uses_pred = kind in ("harc"'):s.index('        self.reset()\n\n    def reset(self):\n        self.filt.reset()')]
new = '''        self.uses_pred = kind in ("harc", "harc_norls", "harc_h0", "harc_noinv") or kind in EXT_KINDS
        self.uses_inv = kind in ("harc", "harc_norls", "harc_h0") or kind in EXT_KINDS
        if self.uses_pred:
            self.pred = models[EXT_KINDS[kind][0]] if kind in EXT_KINDS else models["pred"]
        if self.uses_inv:
            inv = models[EXT_KINDS[kind][1]] if kind in EXT_KINDS else models["inv"]
            self.lrn = Learner(inv, self.P, rls=(kind != "harc_norls"))
'''
s = s.replace(old, new)
s = s.replace('class Controller:', '''# ek öğrenme tabanlı baz çizgiler: kind -> (tahminci anahtarı, ters model anahtarı)
EXT_KINDS = {"harc_gp": ("pred_gp", "inv"), "harc_lstm": ("pred_lstm", "inv"),
             "harc_gpinv": ("pred", "inv_gp"), "harc_lstminv": ("pred", "inv_lstm")}


class Controller:''',1)
old = s[s.index('    def macs_per_step(self):'):s.index('    def act(self, obs):')]
new = '''    def macs_per_step(self):
        m = 0
        if self.uses_pred:
            if hasattr(self.pred, "macs"): m += self.pred.macs() if callable(self.pred.macs) else self.pred.macs
            else: m += 200 * 200 * 0.1 * 4 + 200 * NF * 4 + 4 * (200 + NF + 1)
        if self.uses_inv:
            inv = self.lrn.inv
            if hasattr(inv, "macs"): m += inv.macs
            else:
                N = inv.esn.N; m += 8 * (N * N * 0.1 + N * 5) + 8 * inv.nphi
            if self.kind != "harc_norls": m += 8 * 30
        return m

'''
s = s.replace(old, new)
open("controllers.py","w").write(s)

t = open("sim.py").read()
t = t.replace('''nz = {k: v * (3.0 if scenario == "S3" else 1.0) for k, v in NOISE.items()}''','''nz = {k: v * (3.0 if scenario in ("S3", "S3n") else 1.0) for k, v in NOISE.items()}''')
t = t.replace('''    if scenario == "S3":
        drop =''','''    if scenario in ("S3", "S3c"):
        drop =''')
t = t.replace('''        self.bank = PAMBank(self.P, hyst="pi" if scenario == "S2" else "bw", seed=seed + 7)''','''        if scenario == "S5":      # sim-to-sim fizik uyumsuzluğu: eğitimde görülmeyen model parametreleri
            m.geom_friction[:, 0] *= 0.7; m.dof_damping[:] *= 1.5; m.dof_armature[:] *= 1.3
            m.body_mass[:] *= 1.10; m.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
        self.bank = PAMBank(self.P, hyst="pi" if scenario == "S2" else "bw", seed=seed + 7)''')
open("sim.py","w").write(t)
