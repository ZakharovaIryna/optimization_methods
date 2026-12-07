from Sven import sven_method, x0, delta0_work


def f(x):
    """Цільова функція f(x) = 1.5 * (x + 3) * (x + 1.5) * (x - 1.1)^2 + 1.5"""
    return 1.5 * (x + 3) * (x + 1.5) * ((x - 1.1) ** 2) + 1.5


def fmt(val, dec=4):
    """Безпечне форматування: для чисел додає коми та знаки після коми, рядки залишає без змін."""
    if isinstance(val, (int, float)):
        return f"{val:.{dec}f}".replace('.', ',')
    return str(val)


def bisection_method(f, a0, b0, eps=0.05, max_iter=100):
    """Метод половинного ділення (ділення навпіл). Повертає таблицю і N_f"""
    table = []
    a, b = a0, b0
    L = b - a

    # f(xm) рахуємо один раз, далі воно успадковується з попереднього кроку
    fxm = f((a + b) / 2.0)
    n_f = 1

    table.append({
        'k': 0,
        'x1': '-', 'xm': '-', 'x2': '-',
        'fx1': '-', 'fxm': '-', 'fx2': '-',
        'Lk': L
    })

    k = 1
    while L > eps and k <= max_iter:
        xm = (a + b) / 2.0
        x1 = a + L / 4.0
        x2 = b - L / 4.0

        fx1 = f(x1)
        fx2 = f(x2)
        n_f += 2

        L_new = L / 2.0

        table.append({
            'k': k,
            'x1': x1,
            'xm': xm,
            'x2': x2,
            'fx1': fx1,
            'fxm': fxm,
            'fx2': fx2,
            'Lk': L_new
        })

        if fx1 < fxm:
            b = xm
            fxm = fx1      # нова середина = x1
        elif fx2 < fxm:
            a = xm
            fxm = fx2      # нова середина = x2
        else:              # середина не змінюється, fxm лишається
            a = x1
            b = x2

        L = b - a
        k += 1

    return table, n_f


def print_bisection_table(table):
    """Форматоване виведення таблиці в консоль"""
    print("\nМетод половинного ділення")
    header = f"{'k':^4} | {'x₁':^10} | {'xₘ':^10} | {'x₂':^10} | {'f(x₁)':^10} | {'f(xₘ)':^10} | {'f(x₂)':^10} | {'Lₖ':^8}"
    line = "-" * len(header)

    print(line)
    print(header)
    print(line)

    for row in table:
        print(
            f"{row['k']:^4} | "
            f"{fmt(row['x1']):^10} | "
            f"{fmt(row['xm']):^10} | "
            f"{fmt(row['x2']):^10} | "
            f"{fmt(row['fx1']):^10} | "
            f"{fmt(row['fxm']):^10} | "
            f"{fmt(row['fx2']):^10} | "
            f"{fmt(row['Lk']):^8}"
        )

    print(line)

# Інтервал беремо з методу Свенна (Δ₀ = 0,3), а не вписуємо вручну
_, (a0, b0) = sven_method(f, x0, delta0_work)
eps = 0.01

if __name__ == "__main__":
    from Dichotomy import dichotomy_method, delta

    table_data, n_f = bisection_method(f, a0, b0, eps=eps)

    print_bisection_table(table_data)

    # Порівняння методів при однаковому інтервалі [a0, b0] і однаковому ε
    dich_table, dich_nf = dichotomy_method(f, a0, b0, delta=delta, eps=eps)
    print(f"\nПорівняння методів: [a0 ; b0] = [{fmt(a0)} ; {fmt(b0)}], ε = {fmt(eps, 2)}")
    print(f"{'Метод':<20} | {'ітерацій':^9} | {'N_f':^5} | {'L кінцеве':^10}")
    print("-" * 52)
    print(f"{'Дихотомія':<20} | {len(dich_table) - 1:^9} | {dich_nf:^5} | {fmt(dich_table[-1]['L']):^10}")
    print(f"{'Половинний поділ':<20} | {len(table_data) - 1:^9} | {n_f:^5} | {fmt(table_data[-1]['Lk']):^10}")