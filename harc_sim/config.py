"""HARC-Exo simülasyonu: genel sabitler ve parametre sınıfları."""
from dataclasses import dataclass
import numpy as np

G = 9.81
DT = 0.001            # fizik adımı [s]
CTRL_EVERY = 5        # kontrol periyodu = 5 adım -> 200 Hz
TS = DT * CTRL_EVERY  # kontrol örnekleme süresi [s]
JOINTS = ["hipL", "hipR", "kneeL", "kneeR"]   # exo destekli eklemler
N_PAM = 8             # eklem başına antagonist çift: PAM[2j]=+tork, PAM[2j+1]=-tork


@dataclass
class PAMParams:
    """Nominal PAM + vana parametreleri (denetleyiciler yalnızca bunları bilir)."""
    D0: float = 0.025                 # başlangıç çapı [m]
    L0: float = 0.30                  # başlangıç boyu [m]
    theta0: float = np.deg2rad(25.0)  # örgü açısı
    A: float = 1800.0                 # Bouc-Wen [N]
    beta: float = 12.0
    gamma: float = 8.0
    n: float = 1.0
    p_ref: float = 300.0              # histerezis ölçekleme basıncı [kPa]
    eps_pre: float = 0.12             # referans eklem açısındaki ön büzülme
    p_min: float = 10.0               # [kPa, gösterge]
    p_max: float = 500.0
    F_max: float = 700.0              # [N] güvenlik sınırı
    T_d: float = 0.040                # vana + hat saf gecikmesi [s]
    tau_up: float = 0.050             # dolum zaman sabiti [s]
    tau_down: float = 0.075           # boşaltım zaman sabiti [s]
    pdot_max: float = 6000.0          # vana debi sınırı [kPa/s]
    pi_G: float = 5600.0              # Prandtl-Ishlinskii kazancı [N] (S2)

    @property
    def a(self):
        return 3.0 / np.tan(self.theta0) ** 2

    @property
    def b(self):
        return 1.0 / np.sin(self.theta0) ** 2

    @property
    def area(self):
        return np.pi * self.D0 ** 2 / 4.0

    @property
    def eps_max(self):
        return 1.0 - np.sqrt(self.b / self.a)


@dataclass
class Subject:
    """Denek: antropometri + yürüyüş parametreleri (tohuma bağlı)."""
    mass: float = 75.0
    height: float = 1.78
    stride_ratio: float = 1.0   # adım uzunluğu ölçeği
    T: float = 1.0              # çevrim süresi [s]
    load: float = 0.0           # sırt yükü [kg]
    seed: int = 0


# Eklem yardım oranı (kappa) ve moment kolları
KAPPA = 0.30
R_ARM = {"hip": 0.05, "knee": 0.05}   # [m]
Q0 = {"hip": 0.10, "knee": 0.50}      # eps_pre'nin tanımlandığı eklem açısı [rad]
TAU_CAP = {"hip": 30.0, "knee": 25.0}
