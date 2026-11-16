import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from penalty import fletcher_reeves_inner
from penalty2 import (penalty_general, run_sumt_general, run_interior, sphere_descent)

os.makedirs("outputs", exist_ok=True)

H = np.array([[4.0, -3.0], [-3.0, 4.0]])
B = np.array([15.0, -13.0])

def F(x):  return 2*x[0]**2 + 2*x[1]**2 - 3*x[0]*x[1] - 15*x[0] + 13*x[1]
def gF(x): return np.array([4*x[0] - 3*x[1] - 15, 4*x[1] - 3*x[0] + 13], dtype=float)

A1 = np.array([-2.0, -1.0])                                
g1 = (lambda x: 8.0 - 2*x[0] - x[1],  lambda x: A1.copy())
g2 = (lambda x: x[1] + 1.0,           lambda x: np.array([0.0, 1.0]))
R = 5.0
gc = (lambda x: R**2 - x[0]**2 - x[1]**2, lambda x: np.array([-2*x[0], -2*x[1]]))
h1 = g1                                                     

X0 = np.array([8.0, 2.0])
R0, C, EPS = 1.0, 10.0, 0.01

X_UNC = np.linalg.solve(H, B) 
X1S = 129.0 / 32.0
X_STAR = np.array([X1S, 8.0 - 2.0 * X1S])                   
LAM = 45.0 - 11.0 * X1S                                      
F_STAR = F(X_STAR)

def exact_r(r):
    """x(r) на порушеній стороні:  (H + 2r a a^T) x = b - 2r c a,  c = 8."""
    M = H + 2.0 * r * np.outer(A1, A1)
    return np.linalg.solve(M, B - 2.0 * r * 8.0 * A1)

def exact_mu(mu):
    """x(mu) лог-бар'єра: x = H^-1 (b - t a), q t^2 - p t - mu = 0."""
    Hi = np.linalg.inv(H)
    q = A1 @ Hi @ A1
    p = 8.0 + A1 @ Hi @ B
    t = (p + np.sqrt(p * p + 4.0 * q * mu)) / (2.0 * q)
    return Hi @ (B - t * A1)

def fx(x, d=4): return f"({x[0]:.{d}f}; {x[1]:.{d}f})"
def hdr(t):     print("\n" + "=" * 112 + f"\n{t}\n" + "=" * 112)

def warn(p):
    bad = [q["k"] for q in p if not q["conv"]]
    if bad:
        print("  !!! внутрішній метод НЕ зійшовся навіть після уточнення, k =", bad)
    rt = [(q["k"], q["retries"]) for q in p if q.get("retries", 0)]
    if rt:
        print("  (знадобилось уточнення золотого перерізу: (k, спроб) =", rt, ")")

summary = []

# ============================================================================
#                              ЧАСТИНА 1
# ============================================================================
hdr("ЧАСТИНА 1, п.1. Постановка і аналітичний розв'язок (для контролю)")
print(f"F(x) = 2x1^2 + 2x2^2 - 3x1x2 - 15x1 + 13x2,  x(0) = {fx(X0,1)},  F(x(0)) = {F(X0):.4f}")
print(f"Безумовний мінімум x_unc = {fx(X_UNC)}, F = {F(X_UNC):.4f};  g1(x_unc) = {g1[0](X_UNC):+.2f} > 0 -> обмеження порушене")
print(f"g1(x) = 8 - 2x1 - x2 <= 0;  g1(x(0)) = {g1[0](X0):.2f} < 0 -> старт ДОПУСТИМИЙ (P(x(0)) = 0)")
print(f"Умовний мінімум (пряма 2x1 + x2 = 8): x* = {fx(X_STAR,5)}, F* = {F_STAR:.6f}, "
      f"grad F(x*) = {gF(X_STAR)} = lambda*(2; 1), lambda = {LAM:.5f}")

hdr("ЧАСТИНА 1, п.3. Протокол зовнішніх ітерацій (r0 = 1, c = 10, eps = 0.01)")
P1 = run_sumt_general(F, gF, X0, ineq=[g1], r0=R0, c=C, eps=EPS)
print(f"{'k':<2} | {'r':<6} | {'старт внутр.':<20} | {'ітер ФР':<7} | {'N_Phi':<6} | {'N_grad':<6} | "
      f"{'x(r)':<22} | {'F(x(r))':<9} | {'g(x(r))':<9} | {'r*P':<9} | {'2r*g':<7} | N_Phi разом")
prev = X0
for q in P1:
    print(f"{q['k']:<2} | {q['r']:<6.0f} | {fx(prev):<20} | {q['iters']:<7} | {q['nf']:<6} | {q['ng']:<6} | "
          f"{fx(q['x'],5):<22} | {q['F']:<9.4f} | {q['s'][0]:<9.5f} | {q['rP']:<9.5f} | {q['lam'][0]:<7.4f} | {q['tot_f']}")
    prev = q["x"]
warn(P1)
print(f"Стоп при r = {P1[-1]['r']:.0f}: N_Phi = {P1[-1]['tot_f']}, N_grad = {P1[-1]['tot_g']}")

hdr("ЧАСТИНА 1, п.3. Повний протокол внутрішньої задачі для r = 1")
print(f"{'k':<3} | {'x_k':<22} | {'Phi':<11} | {'||grad||':<10} | {'d_k':<24} | {'h':<10} | beta")
for h in P1[0]["hist"]:
    xs = fx(h["x"], 5)
    if h["d"] is None:
        print(f"{h['iter']:<3} | {xs:<22} | {h['Phi']:<11.5f} | {h['grad_norm']:<10.5f} | {'-':<24} | {'-':<10} | -")
    else:
        print(f"{h['iter']:<3} | {xs:<22} | {h['Phi']:<11.5f} | {h['grad_norm']:<10.5f} | "
              f"({h['d'][0]:.4f}; {h['d'][1]:.4f})".ljust(24) + f" | {h['h']:<10.6f} | {h['beta']:.4f}")

hdr("ЧАСТИНА 1, п.4. Перевірка: x(r) з системи 2x2, 2r*g -> lambda, порушення ~ lambda/(2r)")
print(f"{'r':<6} | {'x(r) чисельно':<22} | {'x(r) аналіт. (2x2)':<22} | {'|різниця|':<9} | {'g аналіт.':<9} | "
      f"{'g чисельно':<10} | {'lambda/(2r)':<11} | {'2r*g':<8} | F* - F")
for q in P1:
    xe = exact_r(q["r"])
    print(f"{q['r']:<6.0f} | {fx(q['x'],5):<22} | {fx(xe,5):<22} | {np.linalg.norm(q['x']-xe):<9.1e} | "
          f"{g1[0](xe):<9.5f} | {q['s'][0]:<10.5f} | {LAM/(2*q['r']):<11.5f} | {q['lam'][0]:<8.4f} | {F_STAR-q['F']:.5f}")
print(f"lambda = {LAM:.5f}; знак g(x(r)) > 0 на кожному кроці -> аналітична система без зрізки справедлива.")

hdr("ЧАСТИНА 1, п.6. Дошліфовування проєкцією на межу і порівняння з r = 10^6 одразу зі старту")
xl = P1[-1]["x"]
gl = g1[0](xl)
xh = xl - gl * A1 / (A1 @ A1)
print(f"Після r = {P1[-1]['r']:.0f}:  {fx(xl,6)}, g = {gl:.6f}, F = {F(xl):.6f}")
print(f"Після проєкції:   {fx(xh,6)}, g = {g1[0](xh):.2e}, F = {F(xh):.6f}")
print(f"Точно:            {fx(X_STAR,6)}, g = 0, F = {F_STAR:.6f}")
Ph, gPh = penalty_general(F, gF, 1e6, [g1])
xb, itb, nfb, ngb, _, cb = fletcher_reeves_inner(Ph, gPh, X0, eps=0.01, max_iter=2000)
print(f"Одразу r = 10^6 зі старту {fx(X0,1)}: ітер = {itb}, N_Phi = {nfb}, N_grad = {ngb}, "
      f"x = {fx(xb,5)}, g = {g1[0](xb):.2e}, збіжність: {'так' if cb else 'НІ (вичерпано max_iter)'}")
print(f"Для порівняння, SUMT r = 1..{P1[-1]['r']:.0f}: ітер = {sum(q['iters'] for q in P1)}, "
      f"N_Phi = {P1[-1]['tot_f']}, N_grad = {P1[-1]['tot_g']}")

x1v = np.linspace(-1, 10, 400); x2v = np.linspace(-4, 5, 400)
X1, X2 = np.meshgrid(x1v, x2v)
Z = 2*X1**2 + 2*X2**2 - 3*X1*X2 - 15*X1 + 13*X2
plt.figure(figsize=(9, 7))
plt.fill_between(x1v, 8 - 2*x1v, 5.0, where=(8 - 2*x1v < 5.0), color="green", alpha=0.15,
                 label=r"$\Omega:\ 2x_1+x_2\geq 8$")
plt.plot(x1v, 8 - 2*x1v, "g-", lw=2, label=r"Межа $2x_1+x_2=8$")
cs = plt.contour(X1, X2, Z, levels=[-29, -28, -20, 0, 30, 80, 150, 250], colors="gray", linestyles="--", alpha=0.7)
plt.clabel(cs, inline=True, fontsize=8)
plt.plot(*X_UNC, "ro", ms=8, label=r"Безумовний мін $(3;\,-1)$")
plt.plot(*X_STAR, "g*", ms=14, label=rf"Умовний мін $x^*=({X_STAR[0]:.3f};\,{X_STAR[1]:.3f})$")
plt.plot(*X0, "ko", ms=7, label=r"Старт $x_{(0)}=(8;\,2)$")
tx = [X0[0]] + [q["x"][0] for q in P1]; ty = [X0[1]] + [q["x"][1] for q in P1]
plt.plot(tx, ty, "b-o", lw=1.5, ms=5, label=r"Траєкторія $x(r)$")
plt.xlim(-1, 10); plt.ylim(-4, 5); plt.xlabel("$x_1$"); plt.ylabel("$x_2$")
plt.title("Траєкторія методу зовнішніх штрафів")
plt.legend(loc="upper right", fontsize=8); plt.grid(alpha=0.3)
plt.savefig("outputs/lab11_var3_contours_trajectory.png", dpi=150, bbox_inches="tight"); plt.close()

rv = np.array([q["r"] for q in P1]); gv = np.array([q["s"][0] for q in P1])
rr = np.logspace(0, np.log10(rv[-1]) , 60)
plt.figure(figsize=(8, 5))
plt.loglog(rv, gv, "bo-", label=r"Практичне порушення $g(x(r))$")
plt.loglog(rr, [g1[0](exact_r(r)) for r in rr], "r--", label=r"Точне (система $2\times2$)")
plt.loglog(rr, LAM / (2 * rr), "k:", label=rf"Асимптотика $\lambda/(2r)={LAM/2:.3f}/r$")
plt.xlabel("Коефіцієнт штрафу $r$"); plt.ylabel("Порушення $g(x(r))$")
plt.title("Залежність порушення від $r$")
plt.legend(); plt.grid(True, which="both", ls="--", alpha=0.4)
plt.savefig("outputs/lab11_var3_violation_log.png", dpi=150, bbox_inches="tight"); plt.close()
print("\nГрафіки: outputs/lab11_var3_contours_trajectory.png, outputs/lab11_var3_violation_log.png")

q = P1[-1]
summary.append(("Ч1. штраф, g1, c=10", len(P1), q["tot_f"], q["tot_g"], q["x"], q["viol"], q["F"], f"{q['lam'][0]:.4f}"))

# ============================================================================
#                              ЧАСТИНА 2
# ============================================================================
hdr("ЧАСТИНА 2, п.1. Множник c (r0 = 1, eps = 0.01, внутрішній eps = 0.01)")
print(f"{'c':<5} | {'зовн.':<5} | {'кінцевий r':<10} | {'N_Phi':<6} | {'N_grad':<6} | {'порушення':<10} | x")
for c in (2, 4, 10, 100):
    p = run_sumt_general(F, gF, X0, ineq=[g1], r0=R0, c=c, eps=EPS)
    q = p[-1]
    print(f"{c:<5} | {len(p):<5} | {q['r']:<10.0f} | {q['tot_f']:<6} | {q['tot_g']:<6} | {q['viol']:<10.5f} | {fx(q['x'],5)}")
    warn(p)

hdr("ЧАСТИНА 2, п.2. Внутрішній eps (c = 10)")
print(f"{'eps_вн':<7} | {'зовн.':<5} | {'N_Phi':<6} | {'N_grad':<6} | {'x в кінці':<22} | {'|x-x*|':<9} | "
      f"{'порушення':<10} | x1 - x1*")
for e in (0.1, 0.01, 0.001):
    p = run_sumt_general(F, gF, X0, ineq=[g1], r0=R0, c=C, eps=EPS, eps_inner=e)
    q = p[-1]
    print(f"{e:<7} | {len(p):<5} | {q['tot_f']:<6} | {q['tot_g']:<6} | {fx(q['x'],5):<22} | "
          f"{np.linalg.norm(q['x']-X_STAR):<9.5f} | {q['viol']:<10.6f} | {q['x'][0]-X_STAR[0]:+.5f}")
    warn(p)
print("Порушення задається r (≈ lambda/(2r)); положення вздовж межі залежить від внутрішнього eps.")

hdr("ЧАСТИНА 2, п.3. Рівність h(x) = 8 - 2x1 - x2 = 0, штраф r*h^2 (проти нерівності)")
PE = run_sumt_general(F, gF, X0, eq=[h1], r0=R0, c=C, eps=EPS)
print(f"{'r':<6} | {'x(r) рівність':<22} | {'h(x(r))':<9} | {'F':<9} | {'iter/N_Phi':<10} || "
      f"{'x(r) нерівність':<22} | {'g(x(r))':<9} | {'|різниця|':<9}")
for a, b in zip(PE, P1):
    print(f"{a['r']:<6.0f} | {fx(a['x'],5):<22} | {a['h'][0]:<9.5f} | {a['F']:<9.4f} | "
          f"{str(a['iters'])+'/'+str(a['nf']):<10} || {fx(b['x'],5):<22} | {b['s'][0]:<9.5f} | "
          f"{np.linalg.norm(a['x']-b['x']):<9.2e}")
if len(PE) != len(P1):
    print(f"(кількість зовнішніх ітерацій: рівність {len(PE)}, нерівність {len(P1)})")
print(f"Рівність: N_Phi = {PE[-1]['tot_f']}, N_grad = {PE[-1]['tot_g']};  нерівність: N_Phi = {P1[-1]['tot_f']}, N_grad = {P1[-1]['tot_g']}")
warn(PE)
q = PE[-1]
summary.append(("Ч2.3 штраф, рівність h=0", len(PE), q["tot_f"], q["tot_g"], q["x"], q["viol"], q["F"], f"{q['lam'][0]:.4f}"))

hdr("ЧАСТИНА 2, п.4. Лог-бар'єр, старт (8; 2) строго всередині, mu0 = 10, c = 10, стоп mu*m <= 0.01")
print(f"g1(x(0)) = {g1[0](X0):.2f} < 0 ✓ (строго всередині Omega)")
PB = run_interior(F, gF, [g1], X0, mu0=10.0, c=10.0, eps=EPS)
print(f"{'k':<2} | {'mu':<6} | {'x(mu) ФР':<22} | {'x(mu) аналіт.':<22} | {'g':<10} | {'F':<10} | "
      f"{'F-F*':<9} | {'mu/(-g)':<8} | {'iter/N_Phi':<10} | N_Phi разом")
for t in PB:
    print(f"{t['k']:<2} | {t['mu']:<6g} | {fx(t['x'],5):<22} | {fx(exact_mu(t['mu']),5):<22} | {t['g'][0]:<10.6f} | "
          f"{t['F']:<10.5f} | {t['F']-F_STAR:<9.5f} | {t['lam'][0]:<8.4f} | {str(t['iters'])+'/'+str(t['nf']):<10} | {t['tot_f']}")
warn(PB)
tb = PB[-1]
assert all(t["g"][0] < 0 for t in PB), "точка вийшла з Omega!"
print(f"Усі g < 0: жодна точка не вийшла з Omega. N_Phi = {tb['tot_f']}, N_grad = {tb['tot_g']}")
print(f"ДВОСТОРОННЯ ОЦІНКА: F(x(r)) = {P1[-1]['F']:.5f} <= F* <= F(x(mu)) = {tb['F']:.5f}  "
      f"(ширина {tb['F']-P1[-1]['F']:.5f}; точне F* = {F_STAR:.5f})")
summary.append(("Ч2.4 лог-бар'єр, mu=10..0.01", len(PB), tb["tot_f"], tb["tot_g"], tb["x"],
                f"g={tb['g'][0]:.5f}", tb["F"], f"{tb['lam'][0]:.4f}"))

hdr("ЧАСТИНА 2, п.5. Два обмеження: g1 = 8 - 2x1 - x2 <= 0, g2 = x2 + 1 <= 0")
xs2 = np.array([4.5, -1.0])                    
Am = np.array([g1[1](xs2), g2[1](xs2)]).T
lam2 = np.linalg.solve(Am, -gF(xs2))
print(f"Куна-Таккер: обидва активні -> x* = {fx(xs2)}, F* = {F(xs2):.4f}, grad F = {gF(xs2)}, "
      f"lambda = ({lam2[0]:.4f}; {lam2[1]:.4f}) обидва >= 0 ✓")
print(f"Перевірка: безумовний мін {fx(X_UNC)} має x2 = -1 (g2 активне), але g1 = {g1[0](X_UNC):+.0f} > 0 -> без g1 було б неправильно")
P2 = run_sumt_general(F, gF, X0, ineq=[g1, g2], r0=R0, c=C, eps=EPS)
print(f"{'r':<6} | {'x(r)':<22} | {'s1':<9} | {'s2':<9} | {'F':<9} | {'r*P':<8} | {'2r*s1':<8} | {'2r*s2':<8} | iter/N_Phi")
for t in P2:
    print(f"{t['r']:<6.0f} | {fx(t['x'],5):<22} | {t['s'][0]:<9.5f} | {t['s'][1]:<9.5f} | {t['F']:<9.4f} | "
          f"{t['rP']:<8.4f} | {t['lam'][0]:<8.4f} | {t['lam'][1]:<8.4f} | {t['iters']}/{t['nf']}")
warn(P2)
q = P2[-1]
print(f"Зовн. ітерацій {len(P2)}, N_Phi = {q['tot_f']}, N_grad = {q['tot_g']}; "
      f"2r*s_j -> ({q['lam'][0]:.3f}; {q['lam'][1]:.3f}) проти KKT ({lam2[0]:.3f}; {lam2[1]:.3f})")
summary.append(("Ч2.5 два обмеження", len(P2), q["tot_f"], q["tot_g"], q["x"], q["viol"], q["F"],
                f"({q['lam'][0]:.3f}; {q['lam'][1]:.3f})"))

hdr(f"ЧАСТИНА 2, п.6. Крива межа: x1^2 + x2^2 >= {R**2:g} (R = {R:g}), окремо від g1, g2")
th = np.linspace(0, 2*np.pi, 400001)
Xc, Yc = R*np.cos(th), R*np.sin(th)
fc = 2*Xc**2 + 2*Yc**2 - 3*Xc*Yc - 15*Xc + 13*Yc
locs = [i for i in range(1, len(th)-1) if fc[i] < fc[i-1] and fc[i] < fc[i+1]]
print("Локальні мінімуми F на колі (аналітично, сканування кута):")
for i in locs:
    xx = np.array([Xc[i], Yc[i]]); lam_c = (H @ xx - B) @ xx / (2 * xx @ xx)
    print(f"  x = {fx(xx,5)}, F = {fc[i]:.5f}, lambda = {lam_c:.4f}")
print("Безумовний мінімум (3; -1) всередині кола (‖x‖² = 10 < 25): Omega - ЗОВНІ кола, невипукла.")
STARTS = [("старт A (8; 2)", [8.0, 2.0]), ("старт B (0; -8)", [0.0, -8.0])]
circ = {}
for name, x0c in STARTS:
    pc = run_sumt_general(F, gF, x0c, ineq=[gc], r0=R0, c=C, eps=EPS)
    circ[name] = pc
    print(f"\n{name}:")
    print(f"  {'r':<6} | {'x(r)':<22} | {'||x||':<8} | {'s':<9} | {'F':<10} | {'r*P':<8} | {'2r*s':<7} | iter/N_Phi")
    for t in pc:
        print(f"  {t['r']:<6.0f} | {fx(t['x'],5):<22} | {np.linalg.norm(t['x']):<8.5f} | {t['s'][0]:<9.5f} | "
              f"{t['F']:<10.5f} | {t['rP']:<8.5f} | {t['lam'][0]:<7.4f} | {t['iters']}/{t['nf']}")
    warn(pc)
    q = pc[-1]
    print(f"  Зовн. ітерацій {len(pc)}, N_Phi = {q['tot_f']}, N_grad = {q['tot_g']}, F = {q['F']:.5f}")
    summary.append((f"Ч2.6 коло, {name}", len(pc), q["tot_f"], q["tot_g"], q["x"], q["viol"], q["F"],
                    f"{q['lam'][0]:.4f}"))
Fs = [circ[k][-1]["F"] for k in circ]
print(f"\nF з двох стартів: {Fs[0]:.4f} і {Fs[1]:.4f}; глобальний мінімум на колі - менше F; "
      "перший знайдений мінімум не обов'язково кращий.")

hdr("ЧАСТИНА 2, п.7. Внутрішній метод: сферична метрика (ЛР 8) проти Флетчера-Рівса (ЛР 9), зі старту (8; 2)")
print("Сферична метрика - код ЛР 8 (d = -grad/||grad||, h0 = 1, дроблення h/2, h переноситься між ітераціями).")
print(f"{'метод':<18} | {'r':<5} | {'ітер':<6} | {'N_Phi':<7} | {'N_grad':<6} | {'порушення':<10} | збіж.")
for r in (1, 10, 100):
    Phi, gPhi = penalty_general(F, gF, r, [g1])
    for name, fn, kw in (("сферична метрика", sphere_descent, {"max_iter": 2000}),
                         ("Флетчер-Рівс", fletcher_reeves_inner, {"max_iter": 2000})):
        x, k, nf, ng, _, conv = fn(Phi, gPhi, X0, eps=0.01, **kw)
        print(f"{name:<18} | {r:<5} | {k:<6} | {nf:<7} | {ng:<6} | {max(0, g1[0](x)):<10.5f} | {'так' if conv else 'НІ'}")
print(f"Флетчер-Рівс, поступове r=1..{P1[-1]['r']:.0f} (теплий старт): {len(P1)} зовн. ітерацій, "
      f"N_Phi = {P1[-1]['tot_f']}, N_grad = {P1[-1]['tot_g']}")

hdr("ЧАСТИНА 2, п.8. ЗВЕДЕНА ТАБЛИЦЯ")
print(f"{'прогін':<32} | {'зовн.':<5} | {'N_Phi':<6} | {'N_grad':<6} | {'відповідь':<22} | {'порушення':<10} | {'F':<9} | λ")
for name, it, nf, ng, x, viol, Fv, lam in summary:
    vs = f"{viol:.5f}" if not isinstance(viol, str) else viol
    print(f"{name:<32} | {it:<5} | {nf:<6} | {ng:<6} | {fx(x,5):<22} | {vs:<10} | {Fv:<9.4f} | {lam}")
print(f"Точні: g1: x*={fx(X_STAR,5)}, F*={F_STAR:.4f}, λ={LAM:.4f}; g1+g2: x*=(4.5; -1), F*=-24.5, λ=(3; 7.5); "
      "коло: див. п.6.")