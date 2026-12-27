import numpy as np
from mpi4py import MPI

from mpi_common import auxiliary_arrays_determination


def parallel_dot_product(a, comm):
    """Параллельное вычисление скалярного произведения a · a."""
    rank = comm.Get_rank()
    size = comm.Get_size()

    M = np.array([0], dtype=np.int64)
    if rank == 0:
        M[0] = len(a)
    comm.Bcast(M, root=0)
    M = int(M[0])

    rcounts, displs = auxiliary_arrays_determination(M, size)
    local_size = int(rcounts[rank])

    local_a = np.empty(local_size, dtype=np.float64)

    if rank == 0:
        sendbuf = [a, rcounts, displs, MPI.DOUBLE]
    else:
        sendbuf = None
    comm.Scatterv(sendbuf, local_a, root=0)

    local_dot = np.dot(local_a, local_a)

    global_dot = np.array([0.0], dtype=np.float64)
    comm.Reduce([local_dot, 1, MPI.DOUBLE],
                [global_dot, 1, MPI.DOUBLE],
                op=MPI.SUM, root=0)

    return global_dot[0] if rank == 0 else None


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    M = 50_000_000

    a = np.arange(1, M + 1, dtype=np.float64)

    comm.Barrier()
    start_time = MPI.Wtime()

    parallel_result = parallel_dot_product(a, comm)

    end_time = MPI.Wtime()
    elapsed = comm.reduce(end_time - start_time, op=MPI.MAX, root=0)

    if rank == 0:
        sequential_result = np.dot(a, a)
        error = abs(parallel_result - sequential_result)
        rel_error = error / abs(sequential_result) if sequential_result != 0 else error

        print("Часть 1: Скалярное произведение")
        print("Размер вектора: {}".format(M))
        print("Последовательный результат: {:.6e}".format(sequential_result))
        print("Параллельный результат: {:.6e}".format(parallel_result))
        print("Относительная ошибка: {:.6e}".format(rel_error))
        print("Время выполнения: {:.6f} сек".format(elapsed))

        if rel_error < 1e-10:
            print("Результат ВЕРНЫЙ")
        else:
            print("ОШИБКА: результаты не совпадают")


if __name__ == "__main__":
    main()