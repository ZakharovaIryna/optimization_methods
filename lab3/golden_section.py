import math
import os
import sys

# Інтервал зі Свенна і методи ЛБ 2 для порівняння беремо з теки lab1-2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lab1-2"))
from Sven import sven_method, x0, delta0_work
from Dichotomy import dichotomy_method, delta as dich_delta
from Bisection import bisection_method

def f(x):
    return 1.5 * (x + 3) * (x + 1.5) * ((x - 1.1) ** 2) + 1.5 

x = x0
# Той самий інтервал, що й у ЛБ 2: Свенн з Δ₀ = 0,3 -> [-2,7; -2,1]
_, (a, b) = sven_method(f, x0, delta0_work)
eps = 0.01

a0 = a
b0 = b

tau = (math.sqrt(5) - 1) / 2
k = 0
L = b - a

x1 = a + (1 - tau) * L
x2 = a + tau * L

f1 = f(x1)
f2 = f(x2)
n_f = 2 

print(f"{'k':<3} | {'a':<8} | {'b':<8} | {'x1':<8} | {'x2':<8} | {'f(x1)':<9} | {'f(x2)':<9} | {'L_k':<8} | {'Рішення'}")
print("-" * 90)

while True:
    L_k = b - a

    decision = f"b = x2" if f1 <= f2 else f"a = x1"
    print(f"{k:<3} | {a:<8.4f} | {b:<8.4f} | {x1:<8.4f} | {x2:<8.4f} | {f1:<9.4f} | {f2:<9.4f} | {L_k:<8.4f} | {decision}")
  
    if L_k <= eps:
        break
        
    k += 1

    if f1 <= f2:
        b = x2
        x2 = x1
        f2 = f1
        L = b - a
        x1 = a + (1 - tau) * L
        f1 = f(x1)
        n_f += 1  
    else:
        a = x1
        x1 = x2
        f1 = f2
        L = b - a
        x2 = a + tau * L
        f2 = f(x2)
        n_f += 1  

x_star = (a + b) / 2
f_star = f(x_star)
# Ефективність за курсом: η = (L_n / L_0)^(1/N_f)
L_n = b - a
eta = (L_n / (b0 - a0)) ** (1 / n_f)

print("-" * 90)
print(f"Мінімум x* = {x_star:.4f}")
print(f"Кількість ітерацій k = {k}")
print(f"Кількість обчислень функції N_f = {n_f}")
print(f"Коефіцієнт ефективності η = (L_n/L_0)^(1/N_f) = {eta:.4f}")

# Порівняння з ЛБ 2 при однаковому інтервалі і однаковому ε
dich_table, dich_nf = dichotomy_method(f, a0, b0, delta=dich_delta, eps=eps)
bis_table, bis_nf = bisection_method(f, a0, b0, eps=eps)
L_dich = dich_table[-1]['L']
L_bis = bis_table[-1]['Lk']

print()
print(f"Порівняння методів: [a0; b0] = [{a0:.4f}; {b0:.4f}], ε = {eps}")
print(f"{'Метод':<20} | {'N_f':<4} | {'L_n':<8} | {'η':<6}")
print("-" * 48)
print(f"{'Дихотомія':<20} | {dich_nf:<4} | {L_dich:<8.4f} | {(L_dich / (b0 - a0)) ** (1 / dich_nf):<6.4f}")
print(f"{'Половинний поділ':<20} | {bis_nf:<4} | {L_bis:<8.4f} | {(L_bis / (b0 - a0)) ** (1 / bis_nf):<6.4f}")
print(f"{'Золотий переріз':<20} | {n_f:<4} | {L_n:<8.4f} | {eta:<6.4f}")