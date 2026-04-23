#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>
#include <omp.h>

#define N 10000
#define K 3000
#define ITER 5

struct Point {
    float x, y;
};

float dist(struct Point a, struct Point b) {
    return (a.x - b.x)*(a.x - b.x) + (a.y - b.y)*(a.y - b.y);
}

int main() {
    MPI_Init(NULL, NULL);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    srand(42 + rank);

    int local_N = N / size;

    struct Point *points = NULL;
    struct Point local_points[local_N];
    struct Point centroids[K];
    int cluster[local_N];

    if (rank == 0) {
        points = (struct Point*) malloc(N * sizeof(struct Point));

        for (int i = 0; i < N; i++) {
            points[i].x = rand() % 100;
            points[i].y = rand() % 100;
        }

        for (int i = 0; i < K; i++) {
            centroids[i] = points[i];
        }
    }

    MPI_Bcast(centroids, K * sizeof(struct Point), MPI_BYTE, 0, MPI_COMM_WORLD);

    MPI_Scatter(points, local_N * sizeof(struct Point), MPI_BYTE,
                local_points, local_N * sizeof(struct Point), MPI_BYTE,
                0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);

    double start = MPI_Wtime();

    for (int iter = 0; iter < ITER; iter++) {

        #pragma omp parallel for
        for (int i = 0; i < local_N; i++) {
            float bestDist = 1e9;
            int best = 0;

            for (int j = 0; j < K; j++) {
                float d = dist(local_points[i], centroids[j]);
                if (d < bestDist) {
                    bestDist = d;
                    best = j;
                }
            }
            cluster[i] = best;
        }

        float local_sumX[K], local_sumY[K];
        int local_count[K];

        for (int j = 0; j < K; j++) {
            local_sumX[j] = 0;
            local_sumY[j] = 0;
            local_count[j] = 0;
        }

        for (int i = 0; i < local_N; i++) {
            int c = cluster[i];
            local_sumX[c] += local_points[i].x;
            local_sumY[c] += local_points[i].y;
            local_count[c]++;
        }

        float sumX[K], sumY[K];
        int count[K];

        MPI_Allreduce(local_sumX, sumX, K, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(local_sumY, sumY, K, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(local_count, count, K, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

        for (int j = 0; j < K; j++) {
            if (count[j] > 0) {
                centroids[j].x = sumX[j] / count[j];
                centroids[j].y = sumY[j] / count[j];
            }
        }

        MPI_Bcast(centroids, K * sizeof(struct Point), MPI_BYTE, 0, MPI_COMM_WORLD);
    }

    MPI_Barrier(MPI_COMM_WORLD);

    double end = MPI_Wtime();
    double local_time = end - start;
    double max_time;

    MPI_Reduce(&local_time, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    float local_ssd = 0;

    for (int i = 0; i < local_N; i++) {
        int c = cluster[i];
        float d = dist(local_points[i], centroids[c]);
        local_ssd += d;
    }

    float total_ssd;
    MPI_Allreduce(&local_ssd, &total_ssd, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);

    if (rank == 0) {
        for (int i = 0; i < K; i++) {
            printf("centroids %d: %f %f\n", i + 1, centroids[i].x, centroids[i].y);
        }

        printf("Iterations: %d\n", ITER);
        printf("Total Time: %f seconds\n", max_time);
        printf("SSD (Clustering Error): %f\n", total_ssd / 1000000);

        free(points);
    }

    MPI_Finalize();
    return 0;
}