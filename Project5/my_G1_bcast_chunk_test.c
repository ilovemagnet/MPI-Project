
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define N 64
#define DEGREE 4
#define DATA_SIZE 1048576
#define REPEATS 10
#define TAG 100

/* --------------------------------------------------
   Build the G1: 8 x 8 two-dimensional torus
   -------------------------------------------------- */
void build_G1(int index[], int edges[])
{
    int position = 0;

    for (int x = 0; x < 8; x++) {
        for (int y = 0; y < 8; y++) {

            int rank = 8 * x + y;

            int right = 8 * x + (y + 1) % 8;
            int left  = 8 * x + (y + 7) % 8;
            int down  = 8 * ((x + 1) % 8) + y;
            int up    = 8 * ((x + 7) % 8) + y;

            edges[position++] = right;
            edges[position++] = left;
            edges[position++] = down;
            edges[position++] = up;

            index[rank] = position;
        }
    }
}

/* --------------------------------------------------
   Build a BFS spanning tree rooted at process 0
   -------------------------------------------------- */
void build_BFS_tree(int index[], int edges[], int parent[])
{
    int visited[N] = {0};
    int queue[N];

    for (int i = 0; i < N; i++)
        parent[i] = -1;

    int front = 0;
    int rear = 0;

    queue[rear++] = 0;
    visited[0] = 1;

    while (front < rear) {

        int current = queue[front++];

        int start = (current == 0) ? 0 : index[current - 1];
        int end = index[current];

        for (int i = start; i < end; i++) {

            int neighbor = edges[i];

            if (!visited[neighbor]) {

                visited[neighbor] = 1;
                parent[neighbor] = current;

                queue[rear++] = neighbor;
            }
        }
    }
}

/* --------------------------------------------------
   Custom broadcast: send the entire message
   -------------------------------------------------- */
void My_Bcast(double data[], int count, int root,
              int parent[], MPI_Comm comm)
{
    int rank;
    MPI_Comm_rank(comm, &rank);

    /* Receive from parent */
    if (rank != root) {
        MPI_Recv(data, count, MPI_DOUBLE,
                 parent[rank], TAG, comm,
                 MPI_STATUS_IGNORE);
    }

    /* Forward to children */
    for (int child = 0; child < N; child++) {

        if (parent[child] == rank) {

            MPI_Send(data, count, MPI_DOUBLE,
                     child, TAG, comm);
        }
    }
}

/* --------------------------------------------------
   Chunked broadcast: send the message in pieces
   -------------------------------------------------- */
void My_Bcast_Pipeline(double data[], int count, int root,
                       int parent[], MPI_Comm comm,
                       int chunk_size)
{
    int rank;
    MPI_Comm_rank(comm, &rank);

    for (int offset = 0; offset < count; offset += chunk_size) {

        int current_count = count - offset;

        if (current_count > chunk_size)
            current_count = chunk_size;

        /* Receive this chunk from parent */
        if (rank != root) {

            MPI_Recv(data + offset, current_count,
                     MPI_DOUBLE, parent[rank],
                     TAG + 1, comm,
                     MPI_STATUS_IGNORE);
        }

        /* Forward this chunk to children */
        for (int child = 0; child < N; child++) {

            if (parent[child] == rank) {

                MPI_Send(data + offset, current_count,
                         MPI_DOUBLE, child,
                         TAG + 1, comm);
            }
        }
    }
}

/* --------------------------------------------------
   Verify that every process received the correct data
   -------------------------------------------------- */
int verify_data(double data[], int count)
{
    int errors = 0;

    for (int i = 0; i < count; i++) {

        double expected = i * 1.5 + 10.0;

        if (data[i] != expected)
            errors++;
    }

    return errors;
}

/* --------------------------------------------------
   Run the three broadcast methods on G1
   -------------------------------------------------- */
void test_G1(int rank, int parent[],
             MPI_Comm comm, int chunk_size)
{
    double *data = malloc(DATA_SIZE * sizeof(double));

    if (data == NULL) {
        fprintf(stderr, "Memory allocation failed on rank %d\n", rank);
        MPI_Abort(comm, 1);
    }

    /* Initialize data on root */
    if (rank == 0) {

        for (int i = 0; i < DATA_SIZE; i++)
            data[i] = i * 1.5 + 10.0;
    }

    double start, end;
    double local_time, max_time;
    int local_errors, total_errors;

    if (rank == 0) {
        printf("\nG1: 8 x 8 Torus\n");
        printf("Number of processes: %d\n", N);
        printf("Message size: %d doubles (%.2f MiB)\n",
               DATA_SIZE,
               DATA_SIZE * sizeof(double) / (1024.0 * 1024.0));
        printf("Number of repetitions: %d\n", REPEATS);
        printf("Chunk size: %d doubles\n", chunk_size);
    }

    /* ==============================================
       METHOD 1: Custom My_Bcast
       ============================================== */

    MPI_Barrier(comm);

    start = MPI_Wtime();

    for (int r = 0; r < REPEATS; r++) {
        My_Bcast(data, DATA_SIZE, 0, parent, comm);
    }

    end = MPI_Wtime();

    local_time = (end - start) / REPEATS;

    MPI_Reduce(&local_time, &max_time, 1,
               MPI_DOUBLE, MPI_MAX, 0, comm);

    local_errors = verify_data(data, DATA_SIZE);

    MPI_Allreduce(&local_errors, &total_errors, 1,
                  MPI_INT, MPI_SUM, comm);

    if (rank == 0) {
        printf("\nCustom My_Bcast():\n");
        printf("Verification errors: %d\n", total_errors);
        printf("Average time: %.9f seconds\n", max_time);
    }

    /* ==============================================
       METHOD 2: Chunked My_Bcast_Pipeline
       ============================================== */

    MPI_Barrier(comm);

    start = MPI_Wtime();

    for (int r = 0; r < REPEATS; r++) {
        My_Bcast_Pipeline(data, DATA_SIZE, 0,
                          parent, comm, chunk_size);
    }

    end = MPI_Wtime();

    local_time = (end - start) / REPEATS;

    MPI_Reduce(&local_time, &max_time, 1,
               MPI_DOUBLE, MPI_MAX, 0, comm);

    local_errors = verify_data(data, DATA_SIZE);

    MPI_Allreduce(&local_errors, &total_errors, 1,
                  MPI_INT, MPI_SUM, comm);

    if (rank == 0) {
        printf("\nChunked My_Bcast_Pipeline():\n");
        printf("Verification errors: %d\n", total_errors);
        printf("Average time: %.9f seconds\n", max_time);
    }

    /* ==============================================
       METHOD 3: Built-in MPI_Bcast
       ============================================== */

    MPI_Barrier(comm);

    start = MPI_Wtime();

    for (int r = 0; r < REPEATS; r++) {
        MPI_Bcast(data, DATA_SIZE, MPI_DOUBLE, 0, comm);
    }

    end = MPI_Wtime();

    local_time = (end - start) / REPEATS;

    MPI_Reduce(&local_time, &max_time, 1,
               MPI_DOUBLE, MPI_MAX, 0, comm);

    local_errors = verify_data(data, DATA_SIZE);

    MPI_Allreduce(&local_errors, &total_errors, 1,
                  MPI_INT, MPI_SUM, comm);

    if (rank == 0) {
        printf("\nBuilt-in MPI_Bcast():\n");
        printf("Verification errors: %d\n", total_errors);
        printf("Average time: %.9f seconds\n", max_time);
    }

    free(data);
}

/* --------------------------------------------------
   Main program
   -------------------------------------------------- */
int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size != N) {

        if (rank == 0)
            printf("Error: This program requires exactly 64 processes.\n");

        MPI_Finalize();
        return 1;
    }

    /* Default chunk size */
    int chunk_size = 4096;

    /* Allow chunk size to be supplied at runtime */
    if (argc > 1)
        chunk_size = atoi(argv[1]);

    if (chunk_size <= 0 || chunk_size > DATA_SIZE) {

        if (rank == 0)
            printf("Invalid chunk size.\n");

        MPI_Finalize();
        return 1;
    }

    int index[N];
    int edges[DEGREE * N];
    int parent[N];

    build_G1(index, edges);
    build_BFS_tree(index, edges, parent);

    /* Create the G1 graph communicator */
    MPI_Comm graph_comm;

    MPI_Graph_create(MPI_COMM_WORLD, N, index, edges,
                     0, &graph_comm);

    test_G1(rank, parent, graph_comm, chunk_size);

    MPI_Comm_free(&graph_comm);

    MPI_Finalize();

    return 0;
}

