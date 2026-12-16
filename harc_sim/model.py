"""MJCF üretici: planar (sagital) 7 segmentli biped + PAM exo (tendon tahrikli)."""
import numpy as np
from config import R_ARM, Q0
from gait import anthropometry


def _inertia(m, rg):
    return m * rg**2


def build_xml(subject, exo=True, kp=None):
    an = anthropometry(subject)
    Lt, Ls, ha = an["Lt"], an["Ls"], an["ha"]
    heel, toe = an["heel"], an["toe"]
    mt, ms, mf, mh = an["m_thigh"], an["m_shank"], an["m_foot"], an["m_hat"]
    if exo:   # exo yapı kütlesi (dişli/çerçeve) segmentlere eklenir
        mt += 0.6; ms += 0.4
    It, Is = _inertia(mt, an["rg_t"]), _inertia(ms, an["rg_s"])
    If = _inertia(mf, 0.475 * an["foot_len"])
    Ih = _inertia(mh, 0.30 * an["trunk_L"])
    z0 = ha + 0.96 * (Lt + Ls)
    kp = kp or dict(hip=4500.0, knee=4000.0, ank=1500.0)
    kv = dict(hip=170.0, knee=130.0, ank=40.0)
    hat_com = 0.626 * an["trunk_L"]
    ld = float(getattr(subject, "load", 0.0) or 0.0)   # yük kutusu yalnız görsel (kütle gait ref m_hat içinde)
    load_geom = (f'<geom type="box" pos="-{0.17 + 0.0025 * ld} 0 {0.55 * an["trunk_L"]}" size="{0.05 + 0.0025 * ld} 0.14 {0.12 + 0.006 * ld}" rgba="0.85 0.45 0.1 1" contype="0" conaffinity="0"/>' if ld > 0 else "")

    def leg(side, y):
        n = side
        return f"""
      <body name="thigh{n}" pos="0 {y} 0">
        <joint name="hip{n}" type="hinge" axis="0 -1 0" range="-0.9 1.6" damping="0.5" armature="0.02"/>
        <inertial pos="0 0 {-an['com_t']}" mass="{mt}" diaginertia="{It} {It} {It*0.2}"/>
        <geom type="capsule" fromto="0 0 0 0 0 {-Lt}" size="0.055" rgba="0.85 0.7 0.6 1" contype="0" conaffinity="0"/>
        <site name="thighF{n}" pos="0.06 0 {-0.12*Lt/0.43}" size="0.012" rgba="1 0.2 0.2 1"/>
        <site name="thighB{n}" pos="-0.06 0 {-0.12*Lt/0.43}" size="0.012" rgba="0.2 0.2 1 1"/>
        <site name="thighKF{n}" pos="0.06 0 {-0.88*Lt}" size="0.012"/>
        <site name="thighKB{n}" pos="-0.06 0 {-0.88*Lt}" size="0.012"/>
        <site name="imuT{n}" pos="0 0 {-0.5*Lt}" size="0.01"/>
        <body name="shank{n}" pos="0 0 {-Lt}">
          <joint name="knee{n}" type="hinge" axis="0 1 0" range="-0.05 2.4" damping="0.5" armature="0.02"/>
          <inertial pos="0 0 {-an['com_s']}" mass="{ms}" diaginertia="{Is} {Is} {Is*0.2}"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-Ls}" size="0.045" rgba="0.85 0.7 0.6 1" contype="0" conaffinity="0"/>
          <site name="shankF{n}" pos="0.05 0 {-0.12*Ls/0.43}" size="0.012"/>
          <site name="shankB{n}" pos="-0.05 0 {-0.12*Ls/0.43}" size="0.012"/>
          <site name="imuS{n}" pos="0 0 {-0.5*Ls}" size="0.01"/>
          <body name="foot{n}" pos="0 0 {-Ls}">
            <joint name="ank{n}" type="hinge" axis="0 -1 0" range="-0.8 0.8" damping="0.3" armature="0.01"/>
            <inertial pos="{(toe-heel)/2} 0 {-ha/2}" mass="{mf}" diaginertia="{If} {If} {If}"/>
            <geom name="footg{n}" type="box" pos="{(toe-heel)/2} 0 {-ha+0.015}" size="{(toe+heel)/2} 0.04 0.015"
                  rgba="0.2 0.2 0.2 1" friction="1.0 0.01 0.001" contype="1" conaffinity="1" condim="3" solref="0.02 1"/>
            <site name="footS{n}" pos="{(toe-heel)/2} 0 {-ha}" size="0.01"/>
          </body>
        </body>
      </body>"""

    tendons = ""
    acts = ""
    if exo:
        tend, act = [], []
        for n, sd in (("L", 0), ("R", 1)):
            for jt, r in (("hip", R_ARM["hip"]), ("knee", R_ARM["knee"])):
                jn = f"{jt}{n}"
                # i. PAM(+): +tork üretir -> coef=-r ; ii. PAM(-): coef=+r  (kuvvet pozitifken kısalır)
                tend.append(f'<fixed name="pam_{jn}_p"><joint joint="{jn}" coef="{-r}"/></fixed>')
                tend.append(f'<fixed name="pam_{jn}_m"><joint joint="{jn}" coef="{r}"/></fixed>')
                act.append(f'<general name="act_{jn}_p" tendon="pam_{jn}_p" gainprm="-1" biastype="none" ctrllimited="false"/>')
                act.append(f'<general name="act_{jn}_m" tendon="pam_{jn}_m" gainprm="-1" biastype="none" ctrllimited="false"/>')
        # yalnızca görsel (dinamiği etkilemeyen) spatial tendonlar
        vis = []
        for n in ("L", "R"):
            vis.append(f'<spatial name="vis_hip{n}_p" width="0.012" rgba="0.2 0.6 1 1"><site site="pelF{n}"/><site site="thighF{n}"/></spatial>')
            vis.append(f'<spatial name="vis_hip{n}_m" width="0.012" rgba="0.2 0.6 1 1"><site site="pelB{n}"/><site site="thighB{n}"/></spatial>')
            vis.append(f'<spatial name="vis_knee{n}_p" width="0.012" rgba="0.2 0.6 1 1"><site site="thighKB{n}"/><site site="shankB{n}"/></spatial>')
            vis.append(f'<spatial name="vis_knee{n}_m" width="0.012" rgba="0.2 0.6 1 1"><site site="thighKF{n}"/><site site="shankF{n}"/></spatial>')
        tendons = "<tendon>" + "".join(tend) + "".join(vis) + "</tendon>"
        acts = "".join(act)

    human = ""
    for n in ("L", "R"):
        human += (f'<position name="h_hip{n}" joint="hip{n}" kp="{kp["hip"]}" kv="{kv["hip"]}" forcerange="-500 500"/>'
                  f'<position name="h_knee{n}" joint="knee{n}" kp="{kp["knee"]}" kv="{kv["knee"]}" forcerange="-500 500"/>'
                  f'<position name="h_ank{n}" joint="ank{n}" kp="{kp["ank"]}" kv="{kv["ank"]}" forcerange="-300 300"/>')

    xml = f"""
<mujoco model="harc_exo_biped">
  <compiler angle="radian"/>
  <option timestep="0.001" integrator="implicitfast" gravity="0 0 -9.81"/>
  <visual><global offwidth="1280" offheight="720"/><quality shadowsize="2048"/>
          <headlight ambient="0.45 0.45 0.45" diffuse="0.6 0.6 0.6"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.75 0.85 0.95" rgb2="0.95 0.95 0.98" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.82 0.82" rgb2="0.68 0.68 0.7" width="512" height="512" mark="edge" markrgb="0.5 0.5 0.5"/>
    <material name="gridm" texture="grid" texrepeat="40 4" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="0 -3 4" dir="0 0.5 -1" diffuse="0.8 0.8 0.8"/>
    <geom name="ground" type="plane" size="400 4 0.1" material="gridm" friction="1.0 0.01 0.001" contype="1" conaffinity="1"/>
    <body name="pelvis" pos="0 0 {z0}">
      <joint name="px" type="slide" axis="1 0 0" damping="0"/>
      <joint name="pz" type="slide" axis="0 0 1" damping="0"/>
      <joint name="pitch" type="hinge" axis="0 -1 0" damping="0"/>
      <inertial pos="0 0 {hat_com}" mass="{mh}" diaginertia="{Ih} {Ih} {Ih*0.5}"/>
      <geom type="capsule" fromto="0 0 0 0 0 {an['trunk_L']}" size="0.11" rgba="0.3 0.45 0.8 1" contype="0" conaffinity="0"/>
      <geom type="box" pos="-0.12 0 {0.55*an['trunk_L']}" size="0.05 0.12 0.16" rgba="0.15 0.15 0.15 1" contype="0" conaffinity="0"/>
      {load_geom}
      <geom type="sphere" pos="0 0 {an['trunk_L']+0.1}" size="0.095" rgba="0.9 0.75 0.65 1" contype="0" conaffinity="0"/>
      <site name="imuTr" pos="0 0 0.15" size="0.01"/>
      <site name="pelFL" pos="0.08 0.09 0.03" size="0.012" rgba="1 0.2 0.2 1"/>
      <site name="pelBL" pos="-0.08 0.09 0.03" size="0.012" rgba="0.2 0.2 1 1"/>
      <site name="pelFR" pos="0.08 -0.09 0.03" size="0.012" rgba="1 0.2 0.2 1"/>
      <site name="pelBR" pos="-0.08 -0.09 0.03" size="0.012" rgba="0.2 0.2 1 1"/>
      {leg('L', 0.09)}
      {leg('R', -0.09)}
    </body>
  </worldbody>
  {tendons}
  <actuator>
    <velocity name="vx" joint="px" kv="20000" ctrlrange="-3 3"/>
    <position name="hold_pitch" joint="pitch" kp="8000" kv="600"/>
    {human}
    {acts}
  </actuator>
  <sensor>
    <gyro name="gyT_L" site="imuTL"/>
  </sensor>
</mujoco>"""
    # IMU siteleri: imuT{n}, imuS{n}
    sens = "".join(
        f'<gyro name="gyT{n}" site="imuT{n}"/><accelerometer name="acT{n}" site="imuT{n}"/>'
        f'<gyro name="gyS{n}" site="imuS{n}"/><accelerometer name="acS{n}" site="imuS{n}"/>'
        for n in ("L", "R"))
    xml = xml.replace('<gyro name="gyT_L" site="imuTL"/>', sens)
    return xml
