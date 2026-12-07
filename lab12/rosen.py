import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("outputs", exist_ok=True)

H = np.array([[4.0, -3.0],
              [-3.0, 4.0]])
B = np.array([15.0, -13.0])

def F(x):
    return 2*x[0]**2 + 2*x[1]**2 - 3*x[0]*x[1] - 15*x[0] + 13*x[1]

def gF(x):
    return np.array([4*x[0] - 3*x[1] - 15, 4*x[1] - 3*x[0] + 13], dtype=float)

A_ALL = np.array([[-2.0, -1.0],
                  [ 0.0,  1.0],
                  [ 0.0, -1.0]])          # стіна 3: x2 >= -4
B_ALL = np.array([-8.0, -1.0, 4.0])

X0_1 = np.array([8.0, 2.0])     # x(0) з таблиці: прогони 1 і 2
X0_2 = np.array([12.0, -2.0])   # x(0)' усередині Omega (другий старт з таблиці)
X0_3 = np.array([6.0, -4.0])    # старт у куті стін 1 і 3 (прогін 3)
EPS = 0.01

X_UNC = np.linalg.solve(H, B)              
X1S = 129.0 / 32.0
X_STAR1 = np.array([X1S, 8.0 - 2.0 * X1S])  
LAM1 = 45.0 - 11.0 * X1S                   
F_STAR1 = F(X_STAR1)

X_STAR2 = np.array([4.5, -1.0])            
LAM2 = np.array([3.0, 7.5])
F_STAR2 = F(X_STAR2)

def fx(x, d=4): return f"({x[0]:.{d}f}; {x[1]:.{d}f})"
def hdr(t):     print("\n" + "=" * 112 + f"\n{t}\n" + "=" * 112)

# ============================================================================
#      ОДНОВИМІРНИЙ ПОШУК З ПАРКАНОМ h_max (СВЕНН + ЗОЛОТИЙ ПЕРЕРІЗ)
# ============================================================================
def line_search_fence(func, h_max, delta0=0.01, tol=1e-6):
    nf = 0
    def phi(h):
        nonlocal nf
        if h < 0.0 or h > h_max:
            return np.inf
        nf += 1
        return func(h)

    f0 = phi(0.0)
    if h_max <= 1e-12:
        return 0.0, nf, "[0; 0]"

    step = min(delta0, h_max / 2.0)
    f1 = phi(step)

    if f1 >= f0:
        a, b = 0.0, step
    else:
        a, h_prev, f_prev = 0.0, step, f1
        while True:
            step *= 2.0
            h_next = h_prev + step
            if h_next >= h_max:
                f_end = phi(h_max)
                if f_end < f_prev:
                    return h_max, nf, f"[{a:.4f}; {h_max:.4f}] (уперлись у паркан)"
                b = h_max
                break
            f_next = phi(h_next)
            if f_next >= f_prev:
                b = h_next
                break
            a, h_prev, f_prev = h_prev, h_next, f_next

    bracket = f"[{a:.4f}; {b:.4f}]"
    tau = (np.sqrt(5.0) - 1.0) / 2.0
    x1 = b - tau * (b - a)
    x2 = a + tau * (b - a)
    fx1, fx2 = phi(x1), phi(x2)

    while (b - a) > tol:
        if fx1 <= fx2:
            b, x2, fx2 = x2, x1, fx1
            x1 = b - tau * (b - a)
            fx1 = phi(x1)
        else:
            a, x1, fx1 = x1, x2, fx2
            x2 = a + tau * (b - a)
            fx2 = phi(x2)

    h_opt = 0.5 * (a + b)
    if np.isfinite(h_max) and abs(h_max - h_opt) < 2.0 * tol:
        if phi(h_max) <= phi(h_opt):
            h_opt = h_max
    return h_opt, nf, bracket

# ============================================================================
#                   МЕТОД ПРОЄКЦІЇ ГРАДІЄНТА РОЗЕНА
# ============================================================================
def rosen(F, gradF, A, b, x0, eps=0.01, max_iter=50):
    x = np.array(x0, dtype=float)
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)

    proj_done = False
    g_init = A @ x - b
    if np.any(g_init > 1e-9):
        j = int(np.argmax(g_init))
        x = x - (g_init[j] / (A[j] @ A[j])) * A[j]
        proj_done = True

    I = [j for j in range(len(b)) if abs(A[j] @ x - b[j]) < 1e-9]
    tot_nf, tot_ng = 0, 0
    protocol = []

    for k in range(max_iter):
        gr = gradF(x)
        tot_ng += 1

        if I:
            AI = A[I]
            P = np.eye(len(x)) - AI.T @ np.linalg.solve(AI @ AI.T, AI)
        else:
            P = np.eye(len(x))

        d = -P @ gr

        if np.linalg.norm(d) <= eps:
            u_raw = np.linalg.solve(AI @ AI.T, AI @ gr) if I else np.array([])
            u = -u_raw if len(u_raw) > 0 else u_raw
            
            if len(u) == 0 or np.all(u >= -1e-5):
                protocol.append({
                    "k": k, "x": x.copy(), "I": list(I), "d": d.copy(),
                    "hmax": np.nan, "h": np.nan, "F": F(x), "nf": 0,
                    "tot_nf": tot_nf, "u": u.copy(), "stop": True, "dropped": None
                })
                return x, u, protocol, tot_nf, tot_ng, proj_done
            else:
                idx_min = int(np.argmin(u))
                dropped = I.pop(idx_min)
                protocol.append({
                    "k": k, "x": x.copy(), "I": list(I), "d": d.copy(),
                    "hmax": np.nan, "h": np.nan, "F": F(x), "nf": 0,
                    "tot_nf": tot_nf, "u": u.copy(), "stop": False, "dropped": dropped
                })
                continue

        hmax, jhit = np.inf, None
        for j in range(len(b)):
            if j not in I:
                denom = A[j] @ d
                if denom > 1e-12:
                    hj = (b[j] - A[j] @ x) / denom
                    if hj < hmax:
                        hmax, jhit = hj, j

        h, nf_step, bracket = line_search_fence(lambda t: F(x + t * d), hmax)
        tot_nf += nf_step
        Fx_curr = F(x)

        protocol.append({
            "k": k, "x": x.copy(), "I": list(I), "d": d.copy(),
            "hmax": hmax, "h": h, "F": Fx_curr, "nf": nf_step,
            "tot_nf": tot_nf, "u": None, "stop": False, "dropped": None,
            "bracket": bracket
        })

        x = x + h * d
        if jhit is not None and abs(h - hmax) < 1e-7:
            x = x - ((A[jhit] @ x - b[jhit]) / (A[jhit] @ A[jhit])) * A[jhit]
            I.append(jhit)

    u_final = -np.linalg.solve(A[I] @ A[I].T, A[I] @ gradF(x)) if I else np.array([])
    return x, u_final, protocol, tot_nf, tot_ng, proj_done


def print_rosen_protocol(prot, ids=None):
    """ids — справжні номери стін (з 0), якщо в rosen передано не всі стіни"""
    if ids is None:
        ids = list(range(len(B_ALL)))
    print(f"{'k':<2} | {'x(k)':<22} | {'I':<8} | {'d = -P*gradF':<22} | {'h_max':<8} | {'h':<8} | {'F(x(k))':<10} | Примітка / N_F")
    for row in prot:
        I_str = "{" + ",".join(str(ids[i] + 1) for i in row["I"]) + "}" if row["I"] else "∅"
        if row["stop"]:
            u_str = ", ".join(f"{val:.4f}" for val in row["u"]) if len(row["u"]) > 0 else "-"
            print(f"{row['k']:<2} | {fx(row['x'],5):<22} | {I_str:<8} | {fx(row['d'],5):<22} | "
                  f"{'-':<8} | {'-':<8} | {row['F']:<10.5f} | u = [{u_str}] >= 0 -> СТОП")
        elif row["dropped"] is not None:
            u_str = ", ".join(f"{val:.4f}" for val in row["u"]) if len(row["u"]) > 0 else "-"
            print(f"{row['k']:<2} | {fx(row['x'],5):<22} | {I_str:<8} | {'d = 0 (кут)':<22} | "
                  f"{'-':<8} | {'-':<8} | {row['F']:<10.5f} | u = [{u_str}], відпустили стіну {ids[row['dropped']]+1}")
        else:
            hm = "inf" if np.isinf(row["hmax"]) else f"{row['hmax']:.4f}"
            print(f"{row['k']:<2} | {fx(row['x'],5):<22} | {I_str:<8} | {fx(row['d'],5):<22} | "
                  f"{hm:<8} | {row['h']:<8.4f} | {row['F']:<10.5f} | N_F = {row['nf']}")

# ============================================================================
#                              П.1. ПОСТАНОВКА ЗАДАЧІ
# ============================================================================
hdr("П.1. Постановка задачі Варіанта № 3 у формі a_j^T x <= b_j та аналітичний контроль")
print("Цільова функція: F(x) = 2x1^2 + 2x2^2 - 3x1x2 - 15x1 + 13x2 -> min")
print("Градієнт:        grad F(x) = (4x1 - 3x2 - 15; 4x2 - 3x1 + 13)")
print("Обмеження 1:     2x1 + x2 >= 8  =>  g1(x) = -2x1 - x2 <= -8  (a1 = (-2; -1), b1 = -8)")
print("Обмеження 2:     x2 <= -1       =>  g2(x) =  0*x1 + x2 <= -1 (a2 = ( 0;  1), b2 = -1)")
print("Обмеження 3:     x2 >= -4       =>  g3(x) =  0*x1 - x2 <= 4  (a3 = ( 0; -1), b3 =  4)")
print(f"Контроль (лише g1):   x* = {fx(X_STAR1,5)}, F* = {F_STAR1:.6f}")
print(f"Контроль (g1 + g2):   x* = {fx(X_STAR2,5)}, F* = {F_STAR2:.6f}, lambda = ({LAM2[0]:.4f}; {LAM2[1]:.4f})")

# ============================================================================
#              П.3. ПРОГІН 1: ОБМЕЖЕННЯ 1 (СТАРТИ УСЕРЕДИНІ ТА ПОЗА OMEGA)
# ============================================================================
hdr("П.3. Прогін 1 (лише g1): основний старт x(0) = (8; 2) — усередині Omega")
xr1, u1, prot1, nf1, ng1, _ = rosen(F, gF, A_ALL[:1], B_ALL[:1], X0_1, eps=EPS)
print_rosen_protocol(prot1)

u1_val = u1[0] if len(u1) > 0 else 0.0
print(f"\nВідповідь: x* = {fx(xr1,5)}, F(x*) = {F(xr1):.6f}, u = {u1_val:.5f}, порушення = {max(0.0, A_ALL[0]@xr1 - B_ALL[0]):.2e}")
print(f"Витрати: кроків = {len(prot1)-1}, N_F = {nf1}, N_gradF = {ng1}")

hdr("П.3 (другий старт). Стіна 1, старт x(0)' = (12; -2) усередині Omega")
xr1_out, u1_out, prot1_out, nf1_out, ng1_out, _ = rosen(F, gF, A_ALL[:1], B_ALL[:1], X0_2, eps=EPS)
print_rosen_protocol(prot1_out)
print(f"Відповідь: x* = {fx(xr1_out,5)}, F(x*) = {F(xr1_out):.6f}, u = {u1_out[0]:.5f}")
print(f"Витрати: кроків = {len(prot1_out)-1}, N_F = {nf1_out}, N_gradF = {ng1_out}  (прогін 1 з (8; 2): кроків = {len(prot1)-1})")

# ============================================================================
#                 П.4. ПРОГІН 2: ДВА ОБМЕЖЕННЯ (g1 + g2)
# ============================================================================
hdr("П.4. Прогін 2 (g1 + g2): старт x(0) = (8; 2)")
xr2, u2, prot2, nf2, ng2, proj2 = rosen(F, gF, A_ALL[:2], B_ALL[:2], X0_1, eps=EPS)
if proj2:
    print(f"Старт {fx(X0_1,1)} порушує стіну 2 (g2 = {A_ALL[1]@X0_1 - B_ALL[1]:+.2f}) -> крок 0 проєктує на неї: {fx(prot2[0]['x'],4)}")
print_rosen_protocol(prot2)
u2_str = ", ".join(f"{v:.4f}" for v in u2) if len(u2) > 0 else "-"
print(f"\nВідповідь у куті: x* = {fx(xr2,5)}, F(x*) = {F(xr2):.6f}, u = [{u2_str}]")
print(f"Витрати: кроків = {len(prot2)-1}, N_F = {nf2}, N_gradF = {ng2}")

hdr("П.4 (другий старт). Прогін 2 (g1 + g2): старт x(0)' = (12; -2) усередині Omega")
xr2b, u2b, prot2b, nf2b, ng2b, _ = rosen(F, gF, A_ALL[:2], B_ALL[:2], X0_2, eps=EPS)
print_rosen_protocol(prot2b)
u2b_str = ", ".join(f"{v:.4f}" for v in u2b) if len(u2b) > 0 else "-"
print(f"\nВідповідь у куті: x* = {fx(xr2b,5)}, F(x*) = {F(xr2b):.6f}, u = [{u2b_str}]")
print(f"Витрати: кроків = {len(prot2b)-1}, N_F = {nf2b}, N_gradF = {ng2b}")

# ============================================================================
#      П.5. ПРОГІН 3: СТІНИ 1 + 3, СТАРТ У КУТІ (6; -4) — ВІДПУСКАННЯ СТІНИ
# ============================================================================
hdr("П.5. Прогін 3 (g1 + g3): старт у куті x(0) = (6; -4), відпускання стіни при u3 < 0")
IDX3 = [0, 2]
xr3, u3, prot3, nf3, ng3, _ = rosen(F, gF, A_ALL[IDX3], B_ALL[IDX3], X0_3, eps=EPS)
print_rosen_protocol(prot3, ids=IDX3)
print(f"\nВідповідь: x* = {fx(xr3,5)}, F(x*) = {F(xr3):.6f}, u1 = {u3[0]:.5f}")
print(f"Збіг з прогоном 1: |x*_3 - x*_1| = {np.linalg.norm(xr3 - xr1):.2e}")
print(f"Витрати: кроків = {len(prot3)-1}, N_F = {nf3}, N_gradF = {ng3}")

# ============================================================================
#                   П.6. ПОРІВНЯННЯ З ЛР 11 (МЕТОД ШТРАФІВ)
# ============================================================================
hdr("П.6. Порівняльна таблиця з ЛР 11 (зовнішній штраф проти методу Розена)")

# ЛР 11 не вписуємо вручну, а проганяємо тим самим кодом із теки lab11
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lab11"))
from penalty2 import run_sumt_general
g1_lr11 = (lambda x: 8.0 - 2*x[0] - x[1], lambda x: np.array([-2.0, -1.0]))
P11 = run_sumt_general(F, gF, X0_1, ineq=[g1_lr11], r0=1.0, c=10.0, eps=EPS)
lr11_iters = len(P11)
lr11_nf = P11[-1]["tot_f"]
lr11_ng = P11[-1]["tot_g"]
lr11_x = P11[-1]["x"]
lr11_F = F(lr11_x)
lr11_viol = P11[-1]["viol"]
lr11_lam = P11[-1]["lam"][0]
lr11_traj = np.vstack([X0_1] + [q["x"] for q in P11])

print(f"{'Показник':<34} | {'Штраф ЛР 11, (8; 2)':<22} | {'Розен, (8; 2)':<22} | {'Розен, (12; -2)':<22}")
print("-" * 108)
print(f"{'Ітерацій (зовнішніх / кроків)':<34} | {lr11_iters:<22} | {len(prot1)-1:<22} | {len(prot1_out)-1:<22}")
print(f"{'N_F (обчислень функції)':<34} | {lr11_nf:<22} | {nf1:<22} | {nf1_out:<22}")
print(f"{'N_gradF (обчислень градієнта)':<34} | {lr11_ng:<22} | {ng1:<22} | {ng1_out:<22}")
print(f"{'Відповідь x*':<34} | {fx(lr11_x,4):<22} | {fx(xr1,4):<22} | {fx(xr1_out,4):<22}")
print(f"{'Значення F(x*)':<34} | {lr11_F:<22.5f} | {F(xr1):<22.5f} | {F(xr1_out):<22.5f}")
print(f"{'Порушення g1(x*)':<34} | {lr11_viol:<22.2e} | {max(0.0, A_ALL[0]@xr1-B_ALL[0]):<22.2e} | {max(0.0, A_ALL[0]@xr1_out-B_ALL[0]):<22.2e}")
print(f"{'Множник Лагранжа lambda':<34} | {lr11_lam:<22.4f} | {u1_val:<22.4f} | {u1_out[0]:<22.4f}")
print(f"{'Усі проміжні точки в Omega?':<34} | {'НІ (усі ззовні)':<22} | {'ТАК':<22} | {'ТАК':<22}")

# ============================================================================
#              П.7. ГРАФІК ЛІНІЙ РІВНЯ, СТІН І ТРАЄКТОРІЙ
# ============================================================================
x1v = np.linspace(1.0, 13.0, 400)
x2v = np.linspace(-4.5, 4.0, 400)
X1, X2 = np.meshgrid(x1v, x2v)
Z = 2*X1**2 + 2*X2**2 - 3*X1*X2 - 15*X1 + 13*X2

plt.figure(figsize=(10, 7.5))
plt.fill_between(x1v, 8 - 2*x1v, 4.0, where=(8 - 2*x1v < 4.0), color="green", alpha=0.13,
                 label=r"$\Omega_1:\ 2x_1+x_2 \geq 8$")
plt.plot(x1v, 8 - 2*x1v, "g-", lw=2, label=r"Стіна 1: $2x_1+x_2=8$")
plt.axhline(-1.0, color="darkgreen", ls="-.", lw=1.5, label=r"Стіна 2: $x_2=-1$")
plt.axhline(-4.0, color="olive", ls=":", lw=1.5, label=r"Стіна 3: $x_2=-4$")

cs = plt.contour(X1, X2, Z, levels=[-29, -28.8, -24.5, -15, 0, 25, 60, 120],
                 colors="gray", linestyles="--", alpha=0.65)
plt.clabel(cs, inline=True, fontsize=8)

plt.plot(*X_UNC, "ro", ms=7, label=r"Безумовний мін $(3;\,-1)$")
plt.plot(*X_STAR1, "g*", ms=13, label=rf"$x^*_1=({X_STAR1[0]:.3f};\,{X_STAR1[1]:.3f})$")
plt.plot(*X_STAR2, "ms", ms=8, label=r"$x^*_{1+2}=(4.5;\,-1)$")

tr1 = np.array([r["x"] for r in prot1])
plt.plot(tr1[:, 0], tr1[:, 1], color="darkorange", marker="o", lw=2.2, ms=6,
         label="ЛР 12: Розен зі старту (8; 2)")

tr_out = np.vstack([np.array([r["x"] for r in prot1_out]), xr1_out])
plt.plot(tr_out[:, 0], tr_out[:, 1], color="crimson", marker="^", lw=1.8, ms=6,
         label="ЛР 12: Розен зі старту (12; -2)")

tr2 = np.vstack([X0_1, np.array([r["x"] for r in prot2]), xr2])
plt.plot(tr2[:, 0], tr2[:, 1], color="purple", marker="D", lw=1.8, ms=5,
         label="ЛР 12: Розен (g1+g2) зі старту (8; 2)")

tr3 = np.vstack([np.array([r["x"] for r in prot3]), xr3])
plt.plot(tr3[:, 0], tr3[:, 1], color="teal", marker="v", lw=1.8, ms=5,
         label="ЛР 12: Розен (g1+g3) зі старту в куті (6; -4)")

plt.plot(lr11_traj[:, 0], lr11_traj[:, 1], color="black", marker="x", ls="--", lw=1.5, ms=7,
         label="ЛР 11: штраф, траєкторія x(r)")

plt.xlim(1.0, 13.0)
plt.ylim(-4.5, 4.0)
plt.xlabel("$x_1$")
plt.ylabel("$x_2$")
plt.title("Метод проєкції градієнта Розена")
plt.legend(loc="upper right", fontsize=8)
plt.grid(alpha=0.3)
plt.savefig("outputs/lab12_var3_rosen.png", dpi=150, bbox_inches="tight")
plt.close()