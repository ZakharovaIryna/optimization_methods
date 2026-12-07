import itertools
import matplotlib.pyplot as plt
from fractions import Fraction as F

# ==========================================
# ВИВЕДЕННЯ СИМПЛЕКС-ТАБЛИЦЬ
# ==========================================

def fmt(x):
    x = F(x)
    if x.denominator == 1:
        return str(x.numerator)
    return f"{x.numerator}/{x.denominator}"


def print_table(T, basis, names, iteration):
    print(f"\n{'=' * 70}")
    print(f"СИМПЛЕКС-ТАБЛИЦЯ {iteration}")
    print("=" * 70)

    print("Базис |", " | ".join(names), "| b")

    for i in range(len(basis)):
        row = T[i]
        print(
            f"{names[basis[i]]:>5} | "
            + " | ".join(fmt(v) for v in row[:-1])
            + " | "
            + fmt(row[-1])
        )

    print(
        "    Z | "
        + " | ".join(fmt(v) for v in T[-1][:-1])
        + " | "
        + fmt(T[-1][-1])
    )

# ==========================================
# ПЕРЕРАХУНОК ТАБЛИЦИ
# ==========================================

def pivot(T, basis, row, col):
    pivot_element = T[row][col]

    T[row] = [v / pivot_element for v in T[row]]

    for i in range(len(T)):
        if i == row:
            continue

        factor = T[i][col]

        if factor != 0:
            T[i] = [
                a - factor * b
            for a, b in zip(T[i], T[row])
            ]

    basis[row] = col

# ==========================================
# ФОРМУВАННЯ РЯДКА ЦІЛЬОВОЇ ФУНКЦІЇ
# ==========================================

def set_objective(T, basis, costs):
    T[-1] = [-F(c) for c in costs] + [F(0)]

    for i, bi in enumerate(basis):
        cb = F(costs[bi])

        if cb != 0:
            T[-1] = [
                a + cb * b
                for a, b in zip(T[-1], T[i])
            ]

# ==========================================
# СИМПЛЕКС-МЕТОД
# ==========================================

def simplex(T, basis, names, costs, rule="dantzig",
            label="", path=None):

    set_objective(T, basis, costs)
    iteration = 0

    while True:

        print_table(
            T, basis, names,
            f"{label}{iteration}"
        )

        # вершина (x1; x2), у якій стоїть ця таблиця — для шляху на графіку
        if path is not None:
            path.append(tuple(get_solution(T, basis, 2)))

        negative = [
            j for j in range(len(names))
            if T[-1][j] < 0
        ]

        if not negative:
            print("Оптимум досягнуто.")
            break

        if rule == "bland":
            col = min(negative)
        else:
            col = min(
                negative,
                key=lambda j: T[-1][j]
            )

        ratios = []

        for i in range(len(basis)):
            if T[i][col] > 0:
                ratios.append(
                    (T[i][-1] / T[i][col], i)
                )

        if not ratios:
            raise ValueError(
                "Задача необмежена!"
            )

        ratio, row = min(ratios)

        print(
            f"Ведучий стовпець: {names[col]}, "
            f"ведучий рядок: {names[basis[row]]}"
        )
        print(
            f"Мінімальне відношення: {fmt(ratio)}"
        )
        print(
            f"Ведучий елемент: {fmt(T[row][col])}"
        )

        pivot(T, basis, row, col)
        iteration += 1

    return T, basis

# ==========================================
# ПОБУДОВА ПОЧАТКОВОЇ ТАБЛИЦІ
# ==========================================

def create_table(A, b, n):
    T = [
        [F(v) for v in row] + [F(rhs)]
        for row, rhs in zip(A, b)
    ]

    T.append([F(0)] * (n + 1))

    return T


def get_solution(T, basis, n):
    x = [F(0)] * n

    for i, bi in enumerate(basis):
        if bi < n:
            x[bi] = T[i][-1]

    return x

# ==========================================
# ЧАСТИНА 1
# Z = 9x1 + 5x2 -> MAX
# ==========================================

def part1(rule="dantzig", path=None):

    print("\n" + "=" * 70)
    print("ЧАСТИНА 1. МАКСИМІЗАЦІЯ")
    print("=" * 70)

    names = ["x1", "x2", "s1", "s2", "s3"]

    A = [
        [1, 0, 1, 0, 0],
        [0, 1, 0, 1, 0],
        [1, 1, 0, 0, 1]
    ]

    b = [8, 8, 12]

    T = create_table(A, b, len(names))

    basis = [2, 3, 4]

    costs = [9, 5, 0, 0, 0]

    T, basis = simplex(
        T, basis, names, costs,
        rule=rule,
        label="Частина 1 - ",
        path=path
    )

    x = get_solution(T, basis, 2)

    Z = 9 * x[0] + 5 * x[1]

    print("\nРЕЗУЛЬТАТ ЧАСТИНИ 1")
    print(f"x1 = {fmt(x[0])}")
    print(f"x2 = {fmt(x[1])}")
    print(f"Zmax = {fmt(Z)}")

    return x, Z, T

# ==========================================
# ТІНЬОВІ ЦІНИ І ДВОЇСТА ЗАДАЧА (ЧАСТИНА 1)
# ==========================================

def shadow_prices(T, x, Z):

    print("\n" + "=" * 70)
    print("ТІНЬОВІ ЦІНИ І ДВОЇСТА ЗАДАЧА")
    print("=" * 70)

    c = [F(9), F(5)]
    a = [[F(1), F(0)], [F(0), F(1)], [F(1), F(1)]]   # рядки обмежень
    b = [F(8), F(8), F(12)]

    # тіньові ціни — коефіцієнти рядка Z при s1, s2, s3 у кінцевій таблиці
    y = [T[-1][2 + j] for j in range(3)]
    print(f"y = ({'; '.join(fmt(v) for v in y)})")

    # перевірка grad Z = sum y_j a_j по активних стінах
    active = [j for j in range(3) if a[j][0] * x[0] + a[j][1] * x[1] == b[j]]
    print("Активні стіни:", ", ".join(f"{j + 1}" for j in active))
    rhs = [sum(y[j] * a[j][i] for j in active) for i in range(2)]
    print(
        f"grad Z = ({fmt(c[0])}; {fmt(c[1])}),  "
        + " + ".join(f"{fmt(y[j])}*({fmt(a[j][0])}; {fmt(a[j][1])})" for j in active)
        + f" = ({fmt(rhs[0])}; {fmt(rhs[1])})"
    )
    print("Перевірка grad Z = sum y_j a_j:", "виконується" if rhs == c else "НЕ виконується")

    # двоїста задача
    print("\nДвоїста задача:")
    print("W = 8y1 + 8y2 + 12y3 -> min")
    print("y1 + y3 >= 9")
    print("y2 + y3 >= 5")
    print("y1, y2, y3 >= 0")
    feasible = all(sum(a[j][i] * y[j] for j in range(3)) >= c[i] for i in range(2)) and all(v >= 0 for v in y)
    print("y допустимий для двоїстої задачі:", "так" if feasible else "ні")

    W = sum(b[j] * y[j] for j in range(3))
    print(f"W* = 8*{fmt(y[0])} + 8*{fmt(y[1])} + 12*{fmt(y[2])} = {fmt(W)}")
    print(f"Z* = {fmt(Z)}")
    print("W* = Z*:", "так" if W == Z else "НІ")

    return y

def part2():

    print("\n" + "=" * 70)
    print("ЧАСТИНА 2. МІНІМІЗАЦІЯ")
    print("=" * 70)


    names = [
        "x1", "x2",
        "s1", "s2", "s3",
        "a1"
    ]

    A = [
    [3, 2, -1, 0, 0, 1],
    [1, 0,  0, 1, 0, 0],
    [0, 1,  0, 0, 1, 0]
    ]

    b = [7, 4, 2]

    T = create_table(A, b, len(names))

    basis = [5, 3, 4]

    print("\nФАЗА 1: ВИЛУЧЕННЯ ШТУЧНОЇ ЗМІННОЇ")

    costs1 = [0, 0, 0, 0, 0, -1]

    T, basis = simplex(
        T, basis, names, costs1,
        rule="dantzig",
        label="Фаза 1 - "
    )

    if T[-1][-1] != 0:
        raise ValueError(
            "Задача не має допустимого розв'язку!"
        )

    print("\nФаза 1 завершена.")
    print("Штучна змінна дорівнює нулю.")

    art_col = names.index("a1")

    if art_col in basis:

        row = basis.index(art_col)

        candidates = [
            j for j in range(art_col)
            if T[row][j] != 0
        ]

        if candidates:
            pivot(T, basis, row, candidates[0])
        else:
            raise ValueError(
                "Не вдалося вилучити штучну змінну."
            )

    keep = [
        j for j in range(len(names))
        if j != art_col
    ]

    names2 = [names[j] for j in keep]

    T = [
        [row[j] for j in keep] + [row[-1]]
        for row in T
    ]

    basis = [
        keep.index(j) for j in basis
    ]

    print("\nФАЗА 2: ОПТИМІЗАЦІЯ")

    costs2 = [-5, -1, 0, 0, 0]

    T, basis = simplex(
        T, basis, names2, costs2,
        rule="dantzig",
        label="Фаза 2 - "
    )

    x = get_solution(T, basis, 2)

    W = 5 * x[0] + x[1]

    print("\nРЕЗУЛЬТАТ ЧАСТИНИ 2")
    print(f"x1 = {fmt(x[0])}")
    print(f"x2 = {fmt(x[1])}")
    print(f"Wmin = {fmt(W)}")

    return x, W


def check_part2_vertices():
    """Перевірка частини 2 перебором вершин області"""

    print("\n" + "=" * 70)
    print("ЧАСТИНА 2. ПЕРЕВІРКА ПЕРЕБОРОМ ВЕРШИН")
    print("=" * 70)

    # усі межі області у вигляді p*x1 + q*x2 = r
    lines = [
        (F(3), F(2), F(7)),   # 3x1 + 2x2 = 7
        (F(1), F(0), F(4)),   # x1 = 4
        (F(0), F(1), F(2)),   # x2 = 2
        (F(1), F(0), F(0)),   # x1 = 0
        (F(0), F(1), F(0)),   # x2 = 0
    ]

    def feasible(x1, x2):
        return 3 * x1 + 2 * x2 >= 7 and x1 <= 4 and x2 <= 2 and x1 >= 0 and x2 >= 0

    vertices = []
    for (p1, q1, r1), (p2, q2, r2) in itertools.combinations(lines, 2):
        det = p1 * q2 - p2 * q1
        if det == 0:
            continue
        x1 = (r1 * q2 - r2 * q1) / det
        x2 = (p1 * r2 - p2 * r1) / det
        if feasible(x1, x2) and (x1, x2) not in vertices:
            vertices.append((x1, x2))

    for x1, x2 in vertices:
        print(f"({fmt(x1)}; {fmt(x2)}): W = {fmt(5 * x1 + x2)}")

    best = min(vertices, key=lambda v: 5 * v[0] + v[1])
    print(f"Мінімум перебором: ({fmt(best[0])}; {fmt(best[1])}), W = {fmt(5 * best[0] + best[1])}")

    return vertices


def compare_rules():

    print("\n" + "=" * 70)
    print("ПОРІВНЯННЯ ПРАВИЛ")
    print("=" * 70)

    print("\nПРАВИЛО ДАНЦИГА")
    path_d = []
    x_d, z_d, T_d = part1("dantzig", path_d)

    print("\nПРАВИЛО БЛЕНДА")
    path_b = []
    x_b, z_b, T_b = part1("bland", path_b)

    print("\nПОРІВНЯННЯ")
    print(f"Данциг: x = {tuple(map(fmt, x_d))}, Z = {fmt(z_d)}")
    print(f"Бленд:   x = {tuple(map(fmt, x_b))}, Z = {fmt(z_b)}")

    if x_d == x_b and z_d == z_b:
        print("Результати збігаються.")

    show = lambda path: " -> ".join(f"({fmt(p[0])}; {fmt(p[1])})" for p in path)
    print(f"Шлях Данцига: {show(path_d)}")
    print(f"Шлях Бленда:  {show(path_b)}")
    print("Шляхи збігаються." if path_d == path_b else "Шляхи різні.")

    shadow_prices(T_d, x_d, z_d)

    return path_d, path_b

# ==========================================
# ПОБУДОВА ГРАФІКІВ
# ==========================================

def graph_part1(path_d, path_b):

    print("\nПобудова графіка першої задачі...")

    fig, ax = plt.subplots(figsize=(9, 7))

    vertices = [
        (0, 0),
        (8, 0),
        (8, 4),
        (4, 8),
        (0, 8)
    ]

    polygon_x = [p[0] for p in vertices]
    polygon_y = [p[1] for p in vertices]

    polygon_x.append(polygon_x[0])
    polygon_y.append(polygon_y[0])

    ax.fill(
        polygon_x,
        polygon_y,
        alpha=0.25,
        label="Допустима область"
    )

    x = list(range(0, 13))

    ax.plot(
        [8] * 9,
        range(0, 9),
        linestyle="--",
        label="x1 = 8"
    )

    ax.plot(
        range(0, 9),
        [8] * 9,
        linestyle="--",
        label="x2 = 8"
    )

    ax.plot(
        x,
        [12 - i for i in x],
        linestyle="--",
        label="x1 + x2 = 12"
    )

    for vx, vy in vertices:

        z = 9 * vx + 5 * vy

        ax.scatter(vx, vy, s=50)

        ax.annotate(
            f"({vx}; {vy})\nZ={z}",
            (vx, vy),
            xytext=(5, 7),
            textcoords="offset points"
        )

    # шляхи беруться з прогонів програми, а не задаються вручну
    ax.plot(
        [float(p[0]) for p in path_d],
        [float(p[1]) for p in path_d],
        marker="o",
        linewidth=4,
        alpha=0.6,
        label="Шлях Данцига"
    )

    ax.plot(
        [float(p[0]) for p in path_b],
        [float(p[1]) for p in path_b],
        marker="s",
        linewidth=1.5,
        linestyle="--",
        label="Шлях Бленда"
    )

    ax.scatter(
        8, 4,
        color="red",
        s=120,
        marker="*",
        label="Оптимум (8; 4)"
    )

    x_values = range(0, 11)

    ax.plot(
        x_values,
        [(92 - 9 * i) / 5 for i in x_values],
        color="black",
        linestyle=":",
        label="Z = 92"
    )

    ax.set_title(
        "Графічний розв'язок задачі максимізації"
    )

    ax.set_xlabel("x1")
    ax.set_ylabel("x2")

    ax.set_xlim(-0.5, 10)
    ax.set_ylim(-0.5, 10)

    ax.grid(True)
    ax.legend()
    ax.set_aspect("equal", adjustable="box")

    plt.tight_layout()
    plt.show()

# ==========================================
# ГРАФІК ДРУГОЇ ЗАДАЧІ
# ==========================================

def graph_part2():

    print("\nПобудова графіка другої задачі...")

    fig, ax = plt.subplots(figsize=(9, 7))

    vertices = [
        (F(7, 3), 0),
        (4, 0),
        (4, 2),
        (1, 2)
    ]

    polygon_x = [float(p[0]) for p in vertices]
    polygon_y = [float(p[1]) for p in vertices]

    polygon_x.append(polygon_x[0])
    polygon_y.append(polygon_y[0])

    ax.fill(
        polygon_x,
        polygon_y,
        alpha=0.3,
        label="Допустима область"
    )

    x = [i / 10 for i in range(0, 51)]

    ax.plot(
        x,
        [(7 - 3 * i) / 2 for i in x],
        linestyle="--",
        label="3x1 + 2x2 = 7"
    )

    ax.axvline(
        x=4,
        linestyle="--",
        label="x1 = 4"
    )

    ax.axhline(
        y=2,
        linestyle="--",
        label="x2 = 2"
    )

    for vx, vy in vertices:

        w = 5 * vx + vy

        ax.scatter(float(vx), float(vy), s=60)

        ax.annotate(
            f"({fmt(vx)}; {fmt(vy)})\nW={fmt(w)}",
            (vx, vy),
            xytext=(7, 7),
            textcoords="offset points"
        )

    ax.scatter(
        1, 2,
        color="red",
        s=150,
        marker="*",
        label="Оптимум (1; 2)"
    )

    x_values = [i / 10 for i in range(0, 51)]

    ax.plot(
        x_values,
        [7 - 5 * i for i in x_values],
        color="black",
        linestyle=":",
        label="W = 7"
    )

    ax.set_title(
        "Графічний розв'язок задачі мінімізації"
    )

    ax.set_xlabel("x1")
    ax.set_ylabel("x2")

    ax.set_xlim(-0.2, 5)
    ax.set_ylim(-0.2, 3)

    ax.grid(True)
    ax.legend()
    ax.set_aspect("equal", adjustable="box")

    plt.tight_layout()
    plt.show()

# ==========================================
# ГОЛОВНА ПРОГРАМА
# ==========================================

if __name__ == "__main__":

    path_d, path_b = compare_rules()

    part2()
    check_part2_vertices()

    graph_part1(path_d, path_b)
    graph_part2()
