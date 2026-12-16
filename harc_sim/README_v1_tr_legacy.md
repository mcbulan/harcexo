# HARC-Exo MuJoCo Sim. Pack  (v1)


## Installation

```
pip install mujoco numpy scipy pandas matplotlib imageio imageio-ffmpeg pillow tabulate
# macOS: no additional system package required (apt-get not required; render is run by local OpenGL, MUJOCO_GL not required)
# If linux is used and failed issues: sudo apt-get install -y libosmesa6 libglu1-mesa
#   export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 
```
Tested: Python 3.10, mujoco 3.3, NumPy 1.26. PyTorch is not required; written in ESN and RLS NumPy.

## Running Order

| Step | Command | Output |
|---|---|---|
| 1 | `python train.py` | `outputs/models.pkl` (bench pre-training with inverse reservoir) + estimator; training seeds 100–115) |
| 2 | `NPROC=4 python run_experiments.py` | `results_main.csv`, `results_drift.csv`, `series_seed0.npz` 
| 3 | `python analyze.py` | `table_main_*.csv/md`, `stats_paired.csv`, `table_cost.csv`, `table_drift_summary.csv` |
| 4 | `python make_figures.py` | `fig_drift.png`, `fig_tracking.png`, `fig_hysteresis.png`, `fig_ablation.png` |
| 5 | `python render_video.py` (hızlı test: `python render_video.py hizli`) | `outputs/render/*.mp4`, `*.png` |

Test seeds 0–9 (drift search 0–4); training seeds are sepeate.

## Files

- `config.py`: cosntans (physicas step 1 ms, control 200 Hz), PAM params.
- `gait.py`: Winter (2009) segment oranlarıyla antropometri; parametric foot trajectory + analytic IK and Fourier simplified reference walking referans.
- `model.py`: MuJoCo XML generator — sagittal ,2 leg model, body + backpack, exo mass, PAM tendons, IMU sensors, **visual PAM tendons** (`vis_*`) and 10/20 kg payload (only image; including referance).
- `pam.py`: PAM store — Chou–Hannaford static power, Bouc–Wen histerezis (S2'de Prandtl–Ishlinskii), valve (pure latency + 1. level inflation/deflation +etc.).
- `controllers.py`: ESN, ridge, estimator, inverse reservoir (histerysis-aware pressure command), Safety, error-oriented RLS correction (`Learner`); controllers are `noexo`, `pid`, `pid_ibw`, `pid_lead`, `harc`, `harc_norls`, `harc_h0`, `harc_noinv`.
- `sim.py`: environment (`Plant`), section run (`run_episode`), metrics, scenarios S0–S4b.
- `train.py`, `run_experiments.py`, `analyze.py`, `make_figures.py`, `render_video.py`.


## Limits

1. Walking is referance version, not whole musculo skeletal model. and planar flat foot, Fourier soften reference 
2. sEMG is not from  musculo-skeletal model **generated only from the proxy model**.
3. PAM volume/pressure is simplified; not real valve dynamic. no leak is considered.
4. PAM latency (~100 ms is total) PID creates lose at base lines; base lines use noisy `tau_net_meas`. `pid_lead` (feed forwarding + phase front) intentionally set as a strong base line.
5. No GP/LSTM baselines in the package (PyTorch dependency);  can be added.
6. Help of RLS correction is moderate (error-oriented, limited truest zone); the main gain comes from the reverse reservoid and prediction. Results should be found in file`analyze.py` file.
7. Outputs are not based on real hardware,all are simulation based. 
