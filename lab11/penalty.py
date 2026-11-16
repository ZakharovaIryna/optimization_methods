import numpy as np

def svenn_search(f, x, d, delta0=0.01):
    """Свенн уздовж d; повертає [a, b], що містить мінімум."""
    h0 = 0.0
    f0 = f(x + h0 * d)
    h1 = h0 + delta0
    f1 = f(x + h1 * d)

    if f1 < f0:
        step, h_prev, h_cur, f_cur = delta0, h0, h1, f1
    else:
        step = -delta0
        h_prev = h0
        h_cur = h0 + step
        f_cur = f(x + h_cur * d)
        if f_cur >= f0:
            return -delta0, delta0

    k = 1
    h_new = h_cur
    while k < 50:
        h_new = h_cur + (2.0 ** k) * step
        f_new = f(x + h_new * d)
        if f_new >= f_cur:
            break
        h_prev, h_cur, f_cur = h_cur, h_new, f_new
        k += 1
    return min(h_prev, h_new), max(h_prev, h_new)

def golden_section_search(f, x, d, a, b, eps=1e-4):
    tau = (np.sqrt(5.0) - 1.0) / 2.0
    h1 = b - tau * (b - a)
    h2 = a + tau * (b - a)
    f1 = f(x + h1 * d)
    f2 = f(x + h2 * d)
    while (b - a) > eps:
        if f1 <= f2:
            b = h2
            h2, f2 = h1, f1
            h1 = b - tau * (b - a)
            f1 = f(x + h1 * d)
        else:
            a = h1
            h1, f1 = h2, f2
            h2 = a + tau * (b - a)
            f2 = f(x + h2 * d)
    return (a + b) / 2.0

def fletcher_reeves_inner(Phi, gradPhi, x_start, eps=0.01, max_iter=100, guard_inf=False, eps_line=1e-4):
    """
    Метод Флетчера-Рівса з ЛР 9 для мінімізації Phi.
    Повертає: x, k (число кроків), n_f, n_grad, history, converged
    """
    calls = {"f": 0, "g": 0}

    def f(z):
        calls["f"] += 1
        return Phi(z)

    def grad(z):
        calls["g"] += 1
        return gradPhi(z)

    x = np.array(x_start, dtype=float)
    n = x.size
    g = grad(x)
    d = -g
    history = []
    converged = False
    k = 0

    while True:
        g_norm = np.linalg.norm(g)
        row = {"iter": k, "x": x.copy(), "Phi": f(x), "grad_norm": g_norm,
               "d": None, "h": None, "beta": None}
        history.append(row)

        if g_norm < eps:
            converged = True
            break
        if k >= max_iter:
            break

        a, b = svenn_search(f, x, d, delta0=0.01)
        h = golden_section_search(f, x, d, a, b, eps=eps_line)

        if guard_inf:
            guard = 0
            while not np.isfinite(f(x + h * d)) and guard < 60:
                h /= 2.0
                guard += 1

        x_next = x + h * d
        g_next = grad(x_next)

        if (k + 1) % n == 0:
            beta = 0.0
        else:
            beta = np.dot(g_next, g_next) / np.dot(g, g)
        d_next = -g_next + beta * d

        row["d"], row["h"], row["beta"] = d.copy(), h, beta

        x, g, d = x_next, g_next, d_next
        k += 1

    return x, k, calls["f"], calls["g"], history, converged