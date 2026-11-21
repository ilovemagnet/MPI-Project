
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <mpi.h>

// Heart bounding box
#define X_MIN -1.13903
#define X_MAX  1.13903
#define Y_MIN -1.0
#define Y_MAX  1.23666

// Reference heart area
#define TRUE_AREA 3.66197

#define REPEATS 30


// SplitMix64 random number generator
unsigned long long random_uint64(unsigned long long *state)
{
    unsigned long long z =
        (*state += 0x9E3779B97F4A7C15ULL);

    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;

    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;

    return z ^ (z >> 31);
}


// Generate uniform random number in [0,1)
double random_double(unsigned long long *state)
{
    return (random_uint64(state) >> 11) *
           (1.0 / 9007199254740992.0);
}


// Check whether a point is inside the heart
int inside_heart(double x, double y)
{
    double x2 = x * x;
    double y2 = y * y;

    double term = x2 + y2 - 1.0;

    double val = (term * term * term)
                 - (x2 * y2 * y);

    return val <= 0.0;
}


int main(int argc, char *argv[])
{
    int rank, size;

    MPI_Init(&argc, &argv);

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);


    // Read number of points per processor
    if (argc != 2)
    {
        if (rank == 0)
            printf("Usage: mpirun -np P ./method3 n\n");

        MPI_Finalize();
        return 1;
    }

    unsigned long long n = strtoull(argv[1], NULL, 10);

    if (n == 0)
    {
        if (rank == 0)
            printf("Number of points must be positive.\n");

        MPI_Finalize();
        return 1;
    }


    // Check that processor count is a perfect square
    int q = (int)(sqrt((double)size) + 0.5);

    if (q * q != size)
    {
        if (rank == 0)
            printf("Number of processors must be a perfect square.\n");

        MPI_Finalize();
        return 1;
    }


    // Calculate bounding box dimensions
    double width = X_MAX - X_MIN;
    double height = Y_MAX - Y_MIN;


    // Divide bounding box into a q x q grid
    double cell_width = width / q;
    double cell_height = height / q;

    double cell_area = cell_width * cell_height;


    // Determine this processor's grid position
    int row = rank / q;
    int col = rank % q;


    // Determine this processor's assigned cell
    double x_left = X_MIN + col * cell_width;
    double x_right = x_left + cell_width;

    double y_bottom = Y_MIN + row * cell_height;
    double y_top = y_bottom + cell_height;


    // Total points per repetition
    unsigned long long total_points =
        (unsigned long long)size * n;


    // Generate a common base seed on rank 0
    unsigned long long base_seed = 0;

    if (rank == 0)
        base_seed = (unsigned long long)time(NULL);

    MPI_Bcast(&base_seed, 1,
              MPI_UNSIGNED_LONG_LONG, 0,
              MPI_COMM_WORLD);


    // Create output CSV file on rank 0
    char filename[100];
    FILE *file = NULL;

    if (rank == 0)
    {
        snprintf(filename, sizeof(filename),
                 "method3_p%d_n%llu.csv", size, n);

        file = fopen(filename, "w");

        if (file == NULL)
        {
            printf("Error creating output file.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        fprintf(file,
                "repeat,p,n_per_core,total_points,"
                "total_hits,estimated_area,relative_error\n");
    }


    // Perform 30 independent repetitions
    for (int rep = 0; rep < REPEATS; rep++)
    {
        unsigned long long local_hits = 0;
        unsigned long long global_hits = 0;

        double local_area_estimate = 0.0;
        double global_area_estimate = 0.0;


        // Different random stream for each rank and repetition
        unsigned long long state =
            base_seed
            + 0x9E3779B97F4A7C15ULL * (rank + 1)
            + 0xBF58476D1CE4E5B9ULL * (rep + 1);


        // Each processor samples ONLY its assigned grid cell
        for (unsigned long long i = 0; i < n; i++)
        {
            double ux = random_double(&state);
            double uy = random_double(&state);

            // Scale random numbers into this processor's cell
            double x = x_left + ux * (x_right - x_left);
            double y = y_bottom + uy * (y_top - y_bottom);

            // Test whether the point is inside the heart
            if (inside_heart(x, y))
            {
                local_hits++;
            }
        }


        // Estimate the heart area within this cell
        local_area_estimate =
            cell_area * ((double)local_hits / (double)n);


        // Combine individual cell estimates
        MPI_Reduce(&local_area_estimate,
                   &global_area_estimate,
                   1, MPI_DOUBLE, MPI_SUM,
                   0, MPI_COMM_WORLD);


        // Also combine hits for reporting
        MPI_Reduce(&local_hits,
                   &global_hits,
                   1, MPI_UNSIGNED_LONG_LONG,
                   MPI_SUM, 0, MPI_COMM_WORLD);


        // Calculate relative error on rank 0
        if (rank == 0)
        {
            double estimated_area = global_area_estimate;

            double relative_error =
                fabs(estimated_area - TRUE_AREA) /
                TRUE_AREA;


            // Save results
            fprintf(file,
                    "%d,%d,%llu,%llu,%llu,%.10f,%.10e\n",
                    rep + 1,
                    size,
                    n,
                    total_points,
                    global_hits,
                    estimated_area,
                    relative_error);


            printf("Repetition %2d | Hits: %llu | "
                   "Area: %.8f | Error: %.8e\n",
                   rep + 1,
                   global_hits,
                   estimated_area,
                   relative_error);
        }
    }


    // Close output file
    if (rank == 0)
    {
        fclose(file);

        printf("\nMethod 3 completed successfully.\n");
        printf("Processors: %d\n", size);
        printf("Points per processor: %llu\n", n);
        printf("Total points per repetition: %llu\n",
               total_points);
        printf("Grid dimensions: %d x %d\n", q, q);
        printf("Cell width: %.10f\n", cell_width);
        printf("Cell height: %.10f\n", cell_height);
        printf("Output file: %s\n", filename);
    }


    MPI_Finalize();

    return 0;
}

