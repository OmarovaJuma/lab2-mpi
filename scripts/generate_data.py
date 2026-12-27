"""Генерация тестовых данных для ЛР2."""

import numpy as np
import os


def generate_test_data(M, N, seed, output_dir):
    """Генерация тестовых данных для умножения транспонированной матрицы на вектор."""
    np.random.seed(seed)

    A = np.random.rand(M, N)
    x = np.random.rand(M)

    os.makedirs(output_dir, exist_ok=True)

    np.savetxt(os.path.join(output_dir, "AData.dat"), A)
    np.savetxt(os.path.join(output_dir, "xData.dat"), x)

    with open(os.path.join(output_dir, "in.dat"), "w") as f:
        f.write("{}\n{}\n".format(N, M))


if __name__ == "__main__":
    generate_test_data(100, 50, 42, "data")