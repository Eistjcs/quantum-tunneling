"""
量子隧穿效应可视化模拟
使用分裂步傅里叶方法 (Split-Step Fourier Method) 求解含时薛定谔方程
"""

import numpy as np
from numpy.fft import fft, ifft, fftfreq
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# ============================================================
# 物理参数
# ============================================================
HBAR = 1.0
MASS = 1.0

# 空间网格
NX = 2048
X_MIN, X_MAX = -30.0, 30.0
dx = (X_MAX - X_MIN) / NX
x = np.linspace(X_MIN, X_MAX, NX)

# 动量空间
k = 2.0 * np.pi * fftfreq(NX, dx)

# 时间参数
DT = 0.005

# 波包参数
X0 = -15.0
SIGMA = 1.5
K0 = 4.0
E_kin = 0.5 * HBAR**2 * K0**2 / MASS

# 势垒参数
V0 = 10.0
BARRIER_LEFT = -2.0
BARRIER_RIGHT = 2.0

print(f"入射动能: {E_kin:.2f}")
print(f"势垒高度: {V0:.2f}")
print(f"隧穿条件: {'经典允许' if E_kin > V0 else '量子隧穿区域'}")

# ============================================================
# 势函数
# ============================================================
def potential(x):
    smoothness = 0.2
    return V0 * 0.5 * (
        np.tanh((x - BARRIER_LEFT) / smoothness)
        - np.tanh((x - BARRIER_RIGHT) / smoothness)
    )

V = potential(x)

# ============================================================
# 初始波函数
# ============================================================
def gaussian_wavepacket(x, x0, k0, sigma):
    psi = np.exp(-(x - x0) ** 2 / (2 * sigma**2)) * np.exp(1j * k0 * x)
    norm = np.sqrt(np.trapz(np.abs(psi) ** 2, x))
    return psi / norm

psi = gaussian_wavepacket(x, X0, K0, SIGMA)

# ============================================================
# 分裂步传播算子 — 预计算不变部分
# ============================================================
half_V_phase = np.exp(-1j * V * DT / (2 * HBAR))
T_phase = np.exp(-1j * HBAR * k**2 * DT / (2 * MASS))


def step_split_operator(psi):
    """对称分裂步傅里叶方法 (Strang splitting), O(dt³)"""
    psi *= half_V_phase
    psi_k = fft(psi)
    psi_k *= T_phase
    psi = ifft(psi_k)
    psi *= half_V_phase
    return psi


# ============================================================
# 透射与反射概率
# ============================================================
def compute_transmission_reflection(psi):
    prob_density = np.abs(psi) ** 2
    T = np.trapz(prob_density[x > BARRIER_RIGHT], x[x > BARRIER_RIGHT])
    R = np.trapz(prob_density[x < BARRIER_LEFT], x[x < BARRIER_LEFT])
    return T, R


# ============================================================
# 可视化
# ============================================================
plt.rcParams["font.size"] = 12
plt.rcParams["figure.dpi"] = 100

fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(14, 9), gridspec_kw={"height_ratios": [3, 1]}
)
fig.subplots_adjust(left=0.08, right=0.95, top=0.92, bottom=0.12, hspace=0.25)

# --- 上图: 概率密度 + 势垒 ---
ax1.set_xlim(X_MIN, X_MAX)
ax1.set_ylim(-0.5, V0 * 1.2)
ax1.set_xlabel("x")
ax1.set_ylabel(r"$|\psi|^2$ / V(x)")
ax1.set_title("量子隧穿 — 波包与势垒", fontsize=14)
ax1.grid(True, alpha=0.3)

ax1.fill_between(x, 0, V, alpha=0.25, color="red", label="势垒 V(x)")
ax1.plot(x, V, "r-", alpha=0.6, linewidth=1.5)

prob_line, = ax1.plot(
    x, np.abs(psi) ** 2, "b-", linewidth=1.8, label=r"$|\psi(x,t)|^2$"
)
phase_line, = ax1.plot(
    x, np.real(psi) * 0.5 + 5, "g-", alpha=0.3, linewidth=0.8, label=r"Re($\psi$)"
)
ax1.axhline(y=E_kin, color="orange", linestyle="--", alpha=0.6, linewidth=1,
            label=f"E = {E_kin:.2f}")
ax1.legend(loc="upper right", fontsize=9)

info_text = ax1.text(
    0.02, 0.95, "", transform=ax1.transAxes, fontsize=10,
    verticalalignment="top", fontfamily="monospace",
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
)

# --- 下图: 波函数实部与虚部 ---
ax2.set_xlim(X_MIN, X_MAX)
ax2.set_ylim(-1.2, 1.2)
ax2.set_xlabel("x")
ax2.set_ylabel(r"$\psi(x,t)$")
ax2.set_title("波函数实部与虚部", fontsize=13)
ax2.grid(True, alpha=0.3)

real_line, = ax2.plot(x, np.real(psi), "b-", linewidth=1.2, label=r"Re($\psi$)")
imag_line, = ax2.plot(x, np.imag(psi), "r-", linewidth=1.2, label=r"Im($\psi$)")
ax2.legend(loc="upper right", fontsize=9)

# ============================================================
# 动画
# ============================================================
psi_current = psi.copy()
t = 0.0
DISPLAY_EVERY = 3
CALC_PROB_EVERY = 10  # 透射/反射计算降频

def animate(frame):
    global psi_current, t

    for _ in range(DISPLAY_EVERY):
        psi_current = step_split_operator(psi_current)
        t += DT

    prob = np.abs(psi_current) ** 2

    prob_line.set_ydata(prob)
    phase_line.set_ydata(np.real(psi_current) * prob * 0.3 + np.max(prob) * 0.3)
    real_line.set_ydata(np.real(psi_current))
    imag_line.set_ydata(np.imag(psi_current))

    if frame % CALC_PROB_EVERY == 0:
        T, R = compute_transmission_reflection(psi_current)
        info_text.set_text(
            f"t = {t:.2f}  |  透射 T = {T:.4f}  |  反射 R = {R:.4f}  |  总概率 = {T+R:.4f}"
        )

    return prob_line, phase_line, real_line, imag_line, info_text


ani = animation.FuncAnimation(
    fig, animate, frames=None, interval=30, blit=True, cache_frame_data=False
)

plt.show()
