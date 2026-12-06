import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

datasets = {
    "Outlier": "outlier.csv",
    "Poly": "poly.csv",
    "Linear": "linear.csv"
}

def closed_form_solution(X, y):
    theta = np.linalg.solve(X.T @ X, X.T @ y)

    return theta


def polynomial_design_matrix(x, order, x_min, x_max):

    x_scaled = 2 * (x - x_min) / (x_max - x_min) - 1

    X = np.column_stack([
        x_scaled ** i for i in range(order + 1)
    ])

    return X


for name, filename in datasets.items():

    df = pd.read_csv(filename)

    x = df["x:"].to_numpy()
    y = df["y"].to_numpy()

    X = np.column_stack([np.ones_like(x), x])
    theta = closed_form_solution(X, y)

    x_line = np.linspace(np.min(x), np.max(x), 200)
    y_line = theta[0] + theta[1] * x_line

    print(
        f"{name}: y = {theta[0]:.4f} + {theta[1]:.4f} x"
    )

    plt.figure(figsize=(6, 4))
    plt.scatter(x, y, color="blue", s=20, label="Data")
    plt.plot(x_line, y_line, color="red", label="Least squares line")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"Least Squares Regression Line - {name}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()



n_folds = 5
polynomial_orders = range(1, 9)

rng = np.random.default_rng(42)


for name, filename in datasets.items():

    print("\n" + "=" * 65)
    print(f"DATASET: {name}")
    print("=" * 65)

    df = pd.read_csv(filename)

    x = df["x:"].to_numpy()
    y = df["y"].to_numpy()

    n = len(x)

    indices = rng.permutation(n)

    folds = np.array_split(indices, n_folds)

    average_train_mse = []
    average_val_mse = []


    for order in polynomial_orders:

        fold_train_mse = []
        fold_val_mse = []

        print(f"\nPolynomial Order: {order}")

        for fold in range(n_folds):

            val_indices = folds[fold]

            train_indices = np.concatenate([
                folds[i]
                for i in range(n_folds)
                if i != fold
            ])

            x_train = x[train_indices]
            y_train = y[train_indices]

            x_val = x[val_indices]
            y_val = y[val_indices]

            x_min = np.min(x_train)
            x_max = np.max(x_train)

            X_train = polynomial_design_matrix(
                x_train, order, x_min, x_max
            )

            X_val = polynomial_design_matrix(
                x_val, order, x_min, x_max
            )

            theta = closed_form_solution(X_train, y_train)

            y_train_pred = X_train @ theta
            y_val_pred = X_val @ theta

            train_mse = np.mean((y_train - y_train_pred) ** 2)
            val_mse = np.mean((y_val - y_val_pred) ** 2)

            fold_train_mse.append(train_mse)
            fold_val_mse.append(val_mse)

            print(
                f"  Fold {fold + 1}: "
                f"Training MSE = {train_mse:.6f}, "
                f"Validation MSE = {val_mse:.6f}"
            )

        mean_train_mse = np.mean(fold_train_mse)
        mean_val_mse = np.mean(fold_val_mse)

        average_train_mse.append(mean_train_mse)
        average_val_mse.append(mean_val_mse)

        print(f"  Average Training MSE = {mean_train_mse:.6f}")
        print(f"  Average Validation MSE = {mean_val_mse:.6f}")


    plt.figure(figsize=(8, 5))

    plt.plot(
        list(polynomial_orders),
        average_train_mse,
        color="blue",
        marker="o",
        label="Training"
    )

    plt.plot(
        list(polynomial_orders),
        average_val_mse,
        color="red",
        linestyle=":",
        marker="o",
        label="Validation"
    )

    plt.xlabel("Polynomial Order")
    plt.ylabel("Average MSE")
    plt.title(f"Error vs Polynomial Order - {name}")

    plt.xticks(list(polynomial_orders))
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()