import numpy as np
import matplotlib.pyplot as plt

# =========================
# Euler and Heun methods
# =========================

def euler(f, t0, y0, h, t_end):
    N = int(np.round((t_end - t0) / h))
    t = np.linspace(t0, t_end, N + 1)
    y = np.zeros(N + 1)
    y[0] = y0

    for n in range(N):
        y[n+1] = y[n] + h * f(t[n], y[n])

    return t, y


def heun(f, t0, y0, h, t_end):
    N = int(np.round((t_end - t0) / h))
    t = np.linspace(t0, t_end, N + 1)
    y = np.zeros(N + 1)
    y[0] = y0

    for n in range(N):
        y_pred = y[n] + h * f(t[n], y[n])  # predictor
        y[n+1] = y[n] + (h/2) * (f(t[n], y[n]) + f(t[n+1], y_pred))  # corrector

    return t, y


# =========================
# ODE definitions f(t, y)
# =========================

# ODE 6: 10y' - y = t, [0,1], y(0) = 2
# => y' = (y + t)/10
def f6(t, y):
    return (y + t) / 10.0

# ODE 11: y' - y = 10, [0,3], y(0) = 1
# => y' = y + 10
def f11(t, y):
    return y + 10.0

# ODE 13: y' + y = 0.5 t^2 + 2t, [0,1], y(0) = 2
# => y' = -y + 0.5 t^2 + 2t
def f13(t, y):
    return -y + 0.5 * t**2 + 2* t


# =========================
# Analytical solutions
# =========================

# From your Part A work:

# ODE 6: y(t) = 12 e^{t/10} - t - 10
def y6_exact(t):
    return 12.0 * np.exp(t / 10.0) - t - 10.0
.0
# ODE 11: y(t) = 11 e^{t} - 10
def y11_exact(t):
    return 11.0 * np.exp(t) - 10.0

# ODE 13: y(t) = 3 e^{-t} + 0.5 t^2 + t - 1
def y13_exact(t):
    return 3.0 * np.exp(-t) + 0.5 * t**2 + t - 1.0


# =========================
# Helper: run one ODE with all h
# =========================

def run_ode(f, y_exact, t0, y0, t_end, step_sizes, ode_label):
    errors_euler = []
    errors_heun = []

    plt.figure(figsize=(8, 5))

    # Fine grid for smooth analytical curve
    t_fine = np.linspace(t0, t_end, 1000)
    y_fine = y_exact(t_fine)
    plt.plot(t_fine, y_fine, 'k-', label=f'Exact {ode_label}')

    for h in step_sizes:
        t_e, y_e = euler(f, t0, y0, h, t_end)
        t_h, y_h = heun(f, t0, y0, h, t_end)

        y_true_e = y_exact(t_e)

        # Global errors at final point
        global_error_euler = abs(y_e[-1] - y_true_e[-1])
        global_error_heun = abs(y_h[-1] - y_true_e[-1])

        errors_euler.append(global_error_euler)
        errors_heun.append(global_error_heun)

        # Plot numerical solutions
        plt.plot(t_e, y_e, 'o-', markersize=3, label=f'Euler h={h:.5f}')
        plt.plot(t_h, y_h, 's--', markersize=3, label=f'Heun h={h:.5f}')

    plt.title(f'Solutions for {ode_label}')
    plt.xlabel('t')
    plt.ylabel('y(t)')
    plt.legend(fontsize=7)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Convergence plot (log-log)
    plt.figure(figsize=(6, 4))
    plt.loglog(step_sizes, errors_euler, 'o-', label='Euler global error')
    plt.loglog(step_sizes, errors_heun, 's--', label='Heun global error')
    plt.gca().invert_xaxis()  # smaller h to the right if you like, optional
    plt.xlabel('h')
    plt.ylabel('Global error at t_end')
    plt.title(f'Convergence for {ode_label}')
    plt.grid(True, which='both')
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Print error table
    print(f'\nError table for {ode_label}:')
    print('h\t\tEuler_error\t\tHeun_error')
    for h, e_e, e_h in zip(step_sizes, errors_euler, errors_heun):
        print(f'{h:.5f}\t{e_e:.6e}\t{e_h:.6e}')


# =========================
# Main script
# =========================

if __name__ == "__main__":
    # From project: L is interval length, L' = L/10
    # ODE 6: [0,1] -> L = 1, L' = 0.1
    step_sizes_6 = [0.1, 0.05, 0.025, 0.0125, 0.00625]

    # ODE 11: [0,3] -> L = 3, L' = 0.3
    step_sizes_11 = [0.3, 0.15, 0.075, 0.0375, 0.01875]

    # ODE 13: [0,1] -> L = 1, L' = 0.1
    step_sizes_13 = [0.1, 0.05, 0.025, 0.0125, 0.00625]

    # Run each ODE
    run_ode(f6,  y6_exact,  t0=0.0, y0=2.0, t_end=1.0, step_sizes=step_sizes_6,  ode_label='ODE 6')
    run_ode(f11, y11_exact, t0=0.0, y0=1.0, t_end=3.0, step_sizes=step_sizes_11, ode_label='ODE 11')
    run_ode(f13, y13_exact, t0=0.0, y0=2.0, t_end=1.0, step_sizes=step_sizes_13, ode_label='ODE 13')
