import numpy as np
from mpi4py import MPI
from pathlib import Path

from mpi_common import auxiliary_arrays_determination


def get_data_path(filename):
    path = Path(filename)
    if not path.exists() and not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    return path


def read_params(filename="data/in.dat"):
    content = get_data_path(filename).read_text(encoding="utf-8")
    values = content.split()
    if len(values) != 2:
        raise ValueError("Файл должен содержать ровно 2 числа")
    N, M = int(values[0]), int(values[1])
    if N <= 0 or M <= 0:
        raise ValueError("Размеры должны быть положительными")
    return N, M


def read_matrix(filename="data/AData.dat", M=None, N=None):
    if M is None or N is None:
        raise ValueError("Необходимо задать M и N")
    flat = np.loadtxt(get_data_path(filename), dtype=np.float64).reshape(-1)
    if flat.size != M * N:
        raise ValueError("Количество элементов матрицы не совпадает с M*N")
    return flat.reshape(M, N)


def read_vector(filename="data/xData.dat"):
    return np.loadtxt(get_data_path(filename), dtype=np.float64).reshape(-1)


def parallel_transpose_matvec(A, x, comm):
    rank = comm.Get_rank()
    size = comm.Get_size()

    dims = np.zeros(2, dtype=np.int64)
    if rank == 0:
        dims[0], dims[1] = A.shape
    comm.Bcast(dims, root=0)
    M, N = int(dims[0]), int(dims[1])

    rcounts, displs = auxiliary_arrays_determination(M, size)
    local_rows = int(rcounts[rank])

    local_A = np.empty((local_rows, N), dtype=np.float64)
    local_x = np.empty(local_rows, dtype=np.float64)

    if rank == 0:
        sendbuf_A = [A, rcounts * N, displs * N, MPI.DOUBLE]
    else:
        sendbuf_A = None
    comm.Scatterv(sendbuf_A, local_A, root=0)

    if rank == 0:
        sendbuf_x = [x, rcounts, displs, MPI.DOUBLE]
    else:
        sendbuf_x = None
    comm.Scatterv(sendbuf_x, local_x, root=0)

    local_b = np.dot(local_A.T, local_x)

    b = np.empty(N, dtype=np.float64) if rank == 0 else None
    comm.Reduce([local_b, N, MPI.DOUBLE],
                [b, N, MPI.DOUBLE] if rank == 0 else None,
                op=MPI.SUM, root=0)

    return b


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    A, x = None, None
    if rank == 0:
        N, M = read_params()
        A = read_matrix(M=M, N=N)
        x = read_vector()
        print("Часть 2: Умножение транспонированной матрицы на вектор")
        print("Размер матрицы: {}x{}, вектор: длина {}".format(M, N, len(x)))

    comm.Barrier()
    start_time = MPI.Wtime()

    parallel_result = parallel_transpose_matvec(A, x, comm)

    end_time = MPI.Wtime()
    elapsed = comm.reduce(end_time - start_time, op=MPI.MAX, root=0)

    if rank == 0:
        sequential_result = np.dot(A.T, x)
        error = np.max(np.abs(parallel_result - sequential_result))

        print("Максимальная ошибка: {:.6e}".format(error))
        print("Время выполнения: {:.6f} сек".format(elapsed))

        if error < 1e-10:
            print("Результат ВЕРНЫЙ")
        else:
            print("ОШИБКА: результаты не совпадают")


if __name__ == "__main__":
    main()