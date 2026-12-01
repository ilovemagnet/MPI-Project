
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define N 64
#define MAX_DEGREE 6
#define DATA_SIZE 1048576
#define TAG 100
#define REPEATS 10
#define CHUNK_SIZE 4096

/* ---------------------------------
   G1: 8 x 8 two-dimensional torus
   --------------------------------- */
void build_G1(int adj[N][N])
{
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            adj[i][j] = 0;

    for (int x = 0; x < 8; x++) {
        for (int y = 0; y < 8; y++) {

            int u = 8 * x + y;

            int right = 8 * x + (y + 1) % 8;
            int left  = 8 * x + (y + 7) % 8;
            int down  = 8 * ((x + 1) % 8) + y;
            int up    = 8 * ((x + 7) % 8) + y;

            adj[u][right] = 1;
            adj[u][left]  = 1;
            adj[u][down]  = 1;
            adj[u][up]    = 1;
        }
    }
}


/* ---------------------------------
   Build BFS tree rooted at root
   --------------------------------- */
void build_BFS_tree(int adj[N][N], int parent[N], int root)
{
    int visited[N] = {0};
    int queue[N];

    int front = 0;
    int rear = 0;

    for (int i = 0; i < N; i++)
        parent[i] = -1;

    visited[root] = 1;
    queue[rear++] = root;

    while (front < rear) {

        int u = queue[front++];

        for (int v = 0; v < N; v++) {

            if (adj[u][v] && !visited[v]) {

                visited[v] = 1;
                parent[v] = u;
                queue[rear++] = v;
            }
        }
    }
}

/* ---------------------------------
   Create MPI graph communicator
   --------------------------------- */
void create_graph(int adj[N][N], MPI_Comm *graph_comm)
{
    int index[N];
    int edges[MAX_DEGREE * N];

    int edge_count = 0;

    for (int i = 0; i < N; i++) {

        for (int j = 0; j < N; j++) {

            if (adj[i][j])
                edges[edge_count++] = j;
        }

        index[i] = edge_count;
    }

    MPI_Graph_create(MPI_COMM_WORLD, N, index, edges,
                     0, graph_comm);
}

/* ---------------------------------
   custom broadcast algorithm
   --------------------------------- */
void My_Bcast(double data[], int count, int root,
              int parent[N], MPI_Comm graph_comm)
{
    int rank;

    MPI_Comm_rank(graph_comm, &rank);

    /* Receive from parent */
    if (rank != root) {

        MPI_Request recv_request;

        MPI_Irecv(data, count, MPI_DOUBLE,
                  parent[rank], TAG, graph_comm,
                  &recv_request);

        MPI_Wait(&recv_request, MPI_STATUS_IGNORE);
    }

    /* Find and send to children */
    MPI_Request send_requests[MAX_DEGREE];

    int num_children = 0;

    for (int child = 0; child < N; child++) {

        if (parent[child] == rank) {

            MPI_Isend(data, count, MPI_DOUBLE,
                      child, TAG, graph_comm,
                      &send_requests[num_children]);

            num_children++;
        }
    }

    /* Wait for all outgoing sends */
    MPI_Status send_statuses[MAX_DEGREE];

    if (num_children > 0) {
        MPI_Waitall(num_children, send_requests,
                    send_statuses);
    }
}



/* Chunked pipelined broadcast */
void My_Bcast_Pipeline(double data[], int count, int root,
                       int parent[N], MPI_Comm graph_comm,
                       int chunk_size)
{
    int rank;
    MPI_Comm_rank(graph_comm, &rank);

    MPI_Request send_requests[MAX_DEGREE];
    MPI_Status send_statuses[MAX_DEGREE];

    /* Process the message one chunk at a time */
    for (int offset = 0; offset < count; offset += chunk_size) {

        int current_count = count - offset;

        if (current_count > chunk_size)
            current_count = chunk_size;

        /* Receive this chunk from the parent */
        if (rank != root) {

            MPI_Request recv_request;

            MPI_Irecv(data + offset, current_count,
                      MPI_DOUBLE, parent[rank], TAG,
                      graph_comm, &recv_request);

            MPI_Wait(&recv_request, MPI_STATUS_IGNORE);
        }

        /* Forward this chunk to all children */
        int num_children = 0;

        for (int child = 0; child < N; child++) {

            if (parent[child] == rank) {

                MPI_Isend(data + offset, current_count,
                          MPI_DOUBLE, child, TAG,
                          graph_comm,
                          &send_requests[num_children]);

                num_children++;
            }
        }

        /* Wait until this chunk has been sent */
        if (num_children > 0) {
            MPI_Waitall(num_children, send_requests,
                        send_statuses);
        }
    }
}




/* ---------------------------------
   Test one graph
   --------------------------------- */


void test_graph(int adj[N][N], const char *name,
                int rank, int size)
{
    MPI_Comm graph_comm;

    create_graph(adj, &graph_comm);

    int parent[N];
    build_BFS_tree(adj, parent, 0);

    double *data = malloc(DATA_SIZE * sizeof(double));

    if (data == NULL) {
        fprintf(stderr, "Memory allocation failed on rank %d\n", rank);
        MPI_Abort(graph_comm, 1);
    }

    /* Initialize message */
    for (int i = 0; i < DATA_SIZE; i++) {
        if (rank == 0)
            data[i] = i * 1.5 + 10.0;
        else
            data[i] = -999.0;
    }

    /* =================================
       1. CUSTOM My_Bcast()
       ================================= */

    MPI_Barrier(graph_comm);

    double start = MPI_Wtime();

    for (int r = 0; r < REPEATS; r++) {
        My_Bcast(data, DATA_SIZE, 0, parent, graph_comm);
    }

    double end = MPI_Wtime();

    double custom_local = (end - start) / REPEATS;
    double custom_time;

    MPI_Reduce(&custom_local, &custom_time, 1,
               MPI_DOUBLE, MPI_MAX, 0, graph_comm);

    int custom_errors = 0;

    for (int i = 0; i < DATA_SIZE; i++) {
        double expected = i * 1.5 + 10.0;

        if (data[i] != expected)
            custom_errors++;
    }

    int total_custom_errors;

    MPI_Allreduce(&custom_errors, &total_custom_errors, 1,
                  MPI_INT, MPI_SUM, graph_comm);

    /* =================================
       2. CHUNKED PIPELINED BROADCAST
       ================================= */

    for (int i = 0; i < DATA_SIZE; i++) {
        if (rank == 0)
            data[i] = i * 1.5 + 10.0;
        else
            data[i] = -999.0;
    }

    MPI_Barrier(graph_comm);

    start = MPI_Wtime();

    for (int r = 0; r < REPEATS; r++) {
        My_Bcast_Pipeline(data, DATA_SIZE, 0,
                          parent, graph_comm, CHUNK_SIZE);
    }

    end = MPI_Wtime();

    double pipeline_local = (end - start) / REPEATS;
    double pipeline_time;

    MPI_Reduce(&pipeline_local, &pipeline_time, 1,
               MPI_DOUBLE, MPI_MAX, 0, graph_comm);

    int pipeline_errors = 0;

    for (int i = 0; i < DATA_SIZE; i++) {
        double expected = i * 1.5 + 10.0;

        if (data[i] != expected)
            pipeline_errors++;
    }

    int total_pipeline_errors;

    MPI_Allreduce(&pipeline_errors, &total_pipeline_errors, 1,
                  MPI_INT, MPI_SUM, graph_comm);

    /* =================================
       3. BUILT-IN MPI_Bcast()
       ================================= */

    for (int i = 0; i < DATA_SIZE; i++) {
        if (rank == 0)
            data[i] = i * 1.5 + 10.0;
        else
            data[i] = -999.0;
    }

    MPI_Barrier(graph_comm);

    start = MPI_Wtime();

    for (int r = 0; r < REPEATS; r++) {
        MPI_Bcast(data, DATA_SIZE, MPI_DOUBLE,
                  0, graph_comm);
    }

    end = MPI_Wtime();

    double mpi_local = (end - start) / REPEATS;
    double mpi_time;

    MPI_Reduce(&mpi_local, &mpi_time, 1,
               MPI_DOUBLE, MPI_MAX, 0, graph_comm);

    int mpi_errors = 0;

    for (int i = 0; i < DATA_SIZE; i++) {
        double expected = i * 1.5 + 10.0;

        if (data[i] != expected)
            mpi_errors++;
    }

    int total_mpi_errors;

    MPI_Allreduce(&mpi_errors, &total_mpi_errors, 1,
                  MPI_INT, MPI_SUM, graph_comm);

    /* =================================
       DISPLAY RESULTS
       ================================= */

    if (rank == 0) {

        printf("\n%s\n", name);
        printf("Number of processes: %d\n", size);
        printf("Message size: %d doubles (%.2f MiB)\n",
               DATA_SIZE,
               (double)(DATA_SIZE * sizeof(double)) / (1024.0 * 1024.0));
        printf("Number of repetitions: %d\n", REPEATS);
        printf("Chunk size: %d doubles\n", CHUNK_SIZE);

        printf("\nCustom My_Bcast():\n");
        printf("Verification errors: %d\n", total_custom_errors);
        printf("Average time: %.9f seconds\n", custom_time);

        printf("\nChunked My_Bcast_Pipeline():\n");
        printf("Verification errors: %d\n", total_pipeline_errors);
        printf("Average time: %.9f seconds\n", pipeline_time);

        printf("\nBuilt-in MPI_Bcast():\n");
        printf("Verification errors: %d\n", total_mpi_errors);
        printf("Average time: %.9f seconds\n", mpi_time);

        if (total_custom_errors == 0 &&
            total_pipeline_errors == 0 &&
            total_mpi_errors == 0)
            printf("\nRESULT: ALL BROADCAST TESTS PASS\n");
        else
            printf("\nRESULT: VERIFICATION FAILED\n");
    }

    free(data);
    MPI_Comm_free(&graph_comm);
}


/* ---------------------------------
   Main program
   --------------------------------- */
int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size != N) {

        if (rank == 0)
            printf("ERROR: Run with exactly 64 processes.\n");

        MPI_Finalize();
        return 1;
    }

    int adj[N][N];

    /* Test G1 */
    build_G1(adj);
    test_graph(adj, "G1: 8 x 8 Torus", rank, size);

    MPI_Finalize();

    return 0;
}
