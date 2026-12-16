# HARC-Exo MuJoCo Simülasyon Paketi (v1)

Yumuşak (PAM) aktüatörlü alt ekstremite exoskeleton için **Hysteresis-Aware Reservoir Controller (HARC-Exo)** simülasyonu.
Kod identifier'ları İngilizce, açıklamalar Türkçe. Yalnızca simülasyon; gerçek donanım verisi yoktur.

## Kurulum

```
pip install mujoco numpy scipy pandas matplotlib imageio imageio-ffmpeg pillow tabulate
# macOS: ek sistem paketi GEREKMEZ (apt-get yok; render yerel OpenGL ile çalışır, MUJOCO_GL ayarlamayın)
# Yalnızca başsız Linux sunucuda: sudo apt-get install -y libosmesa6 libglu1-mesa
#   export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1       # çok işlemli koşularda önerilir
```
Test edilen: Python 3.10, mujoco 3.3, NumPy 1.26. PyTorch gerekmez; ESN ve RLS NumPy ile yazılmıştır.

## Çalıştırma sırası

| Adım | Komut | Çıktı |
|---|---|---|
| 1 | `python train.py` | `outputs/models.pkl` (ters rezervuar bench ön-eğitimi + tahminci; eğitim tohumları 100–115) |
| 2 | `NPROC=4 python run_experiments.py` | `results_main.csv`, `results_drift.csv`, `series_seed0.npz` (kontrol noktalı; yarıda kesilirse kaldığı yerden sürer) |
| 3 | `python analyze.py` | `table_main_*.csv/md`, `stats_paired.csv`, `table_cost.csv`, `table_drift_summary.csv` |
| 4 | `python make_figures.py` | `fig_drift.png`, `fig_tracking.png`, `fig_hysteresis.png`, `fig_ablation.png` |
| 5 | `python render_video.py` (hızlı test: `python render_video.py hizli`) | `outputs/render/*.mp4`, `*.png` |

Test tohumları 0–9 (drift taraması 0–4); eğitim tohumlarından ayrıdır.

## Dosyalar

- `config.py`: sabitler (fizik adımı 1 ms, kontrol 200 Hz), PAM parametreleri.
- `gait.py`: Winter (2009) segment oranlarıyla antropometri; parametrik ayak yörüngesi + analitik IK ile Fourier yumuşatılmış referans yürüyüş.
- `model.py`: MuJoCo XML üretici — düzlemsel (sagittal) iki bacaklı model, gövde + sırt çantası, exo yapı kütlesi, PAM tendonları, IMU sensörleri, **görsel PAM tendonları** (`vis_*`) ve 10/20 kg yük kutusu (yalnız görsel; kütle referansa dahil).
- `pam.py`: PAM bankası — Chou–Hannaford statik kuvvet, Bouc–Wen histerezis (S2'de Prandtl–Ishlinskii), vana (saf gecikme + 1. mertebe dolum/boşaltım + debi sınırı + tedarik gürültüsü).
- `controllers.py`: ESN, ridge, tahminci, ters rezervuar (histerezis-farkında basınç komutu), Safety, hata-güdümlü RLS düzeltmesi (`Learner`); denetleyiciler `noexo`, `pid`, `pid_ibw`, `pid_lead`, `harc`, `harc_norls`, `harc_h0`, `harc_noinv`.
- `sim.py`: ortam (`Plant`), bölüm koşusu (`run_episode`), metrikler, senaryolar S0–S4b.
- `train.py`, `run_experiments.py`, `analyze.py`, `make_figures.py`, `render_video.py`.

## Senaryolar

S0 nominal; S1 PAM parametre sürüklenmesi (rampa, büyüklük 0.30; 0–0.60 taranır); S2 farklı histerezis yapısı (Prandtl–Ishlinskii); S3 gürültü ×3 + kanal kaybı (sEMG/IMU); S4a/S4b 10/20 kg yük.

## Fiziksel kapsam

- MuJoCo rijit cisim dinamiği (1 ms), ayak–zemin teması (sürtünme), eklem sönümü/armatürü, eklem sınırları.
- İnsan: stiff PD ile referans yürüyüşü izleyen motor model; exo torku insan torkuyla toplanır (`human_rms` insan çabasının azalmasını ölçer).
- PAM: basınç–büzülme–kuvvet bağıntısı, histerezis, saf gecikme (40 ms) + dolum/boşaltım dinamiği, basınç hız sınırı, kuvvet güvenlik sınırı; makara kolu (kalça/diz 0.05 m).
- Sensör gürültüsü: kuvvet, basınç, tork, IMU, sEMG (vekil model).
- Hesap maliyeti: `t_ctrl_ms` (ölçülen), `macs` (analitik), `rls_updates`.

## Sınırlılıklar (makalede de belirtilmeli)

1. Yürüyüş **referans sürümlüdür** (tam kas-iskelet modeli değil); düzlemsel, düz ayak, Fourier yumuşatmalı referans.
2. sEMG kas-iskelet modelinden değil **vekil (proxy) modelden** üretilir.
3. PAM hacim/basınç bağlaşımı basitleştirilmiştir; gerçek vana dinamiği ve sızıntı yoktur.
4. PAM gecikmesi (~100 ms toplam) PID baz çizgilerinde faz kaybı yaratır; baz çizgiler gürültülü `tau_net_meas` kullanır. `pid_lead` (ileri besleme + faz önü) kasıtlı olarak güçlü bir klasik baz çizgidir.
5. GP/LSTM baz çizgileri pakette yoktur (PyTorch bağımlılığı); eklenebilir.
6. RLS düzeltmesinin katkısı **mütevazıdır** (hata-güdümlü, sınırlı güven bölgesi); ana kazanç ters rezervuar ve öngörüden gelir. Sonuçlar `analyze.py` çıktılarından olduğu gibi raporlanmalıdır.
7. Çıktılar gerçek donanım değil **simülatör sonucudur**; makalede "simulation-only" olarak sunulmalıdır.
