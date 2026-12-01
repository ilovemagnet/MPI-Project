
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define N 64
#define MAX_DEGREE 6
#define DATA_SIZE 100000000
#define TAG 100
#define REPEATS 10
#define TAKE_CHUNK 65536


/* ---------------------------------
   G2: 4 x 4 x 4 three-dimensional torus
   --------------------------------- */
void build_G2(int adj[N][N])
{
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            adj[i][j] = 0;

    for (int x = 0; x < 4; x++) {
        for (int y = 0; y < 4; y++) {
            for (int z = 0; z < 4; z++) {

                int u = 16 * x + 4 * y + z;

                int xp = 16 * ((x + 1) % 4) + 4 * y + z;
                int xm = 16 * ((x + 3) % 4) + 4 * y + z;

                int yp = 16 * x + 4 * ((y + 1) % 4) + z;
                int ym = 16 * x + 4 * ((y + 3) % 4) + z;

                int zp = 16 * x + 4 * y + (z + 1) % 4;
                int zm = 16 * x + 4 * y + (z + 3) % 4;

                adj[u][xp] = 1;
                adj[u][xm] = 1;
                adj[u][yp] = 1;
                adj[u][ym] = 1;
                adj[u][zp] = 1;
                adj[u][zm] = 1;
            }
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
   Our custom broadcast algorithm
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



/* ---------------------------------
   Chunked broadcast using nonblocking MPI
   --------------------------------- */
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

        /* Receive the current chunk from the parent */
        if (rank != root) {

            MPI_Request recv_request;

            MPI_Irecv(data + offset, current_count,
                      MPI_DOUBLE, parent[rank],
                      TAG + 1, graph_comm,
                      &recv_request);

            MPI_Wait(&recv_request, MPI_STATUS_IGNORE);
        }

        /* Forward the current chunk to all children */
        int num_children = 0;

        for (int child = 0; child < N; child++) {

            if (parent[child] == rank) {

                MPI_Isend(data + offset, current_count,
                          MPI_DOUBLE, child,
                          TAG + 1, graph_comm,
                          &send_requests[num_children]);

                num_children++;
            }
        }

        /* Wait until all outgoing chunks are sent */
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

    //double data[DATA_SIZE];
    double *data = malloc(DATA_SIZE * sizeof(double));

    if (data == NULL) {
    	fprintf(stderr, "Memory allocation failed\n");
    	MPI_Abort(graph_comm, 1);
     }

    /* Initialize data for custom broadcast */
    for (int i = 0; i < DATA_SIZE; i++) {
        if (rank == 0)
            data[i] = i * 1.5 + 10.0;
        else
            data[i] = -999.0;
    }

    /* -----------------------------
       Test our custom broadcast
       ----------------------------- */

    MPI_Barrier(graph_comm);

    double start = MPI_Wtime();

    for (int r = 0; r < REPEATS; r++) {
        My_Bcast(data, DATA_SIZE, 0, parent, graph_comm);
    }

    double end = MPI_Wtime();

    double custom_local_time = (end - start) / REPEATS;
    double custom_max_time;

    MPI_Reduce(&custom_local_time, &custom_max_time, 1,
               MPI_DOUBLE, MPI_MAX, 0, graph_comm);

    /* Verify custom broadcast */
    int custom_errors = 0;

    for (int i = 0; i < DATA_SIZE; i++) {
        double expected = i * 1.5 + 10.0;

        if (data[i] != expected)
            custom_errors++;
    }

    int total_custom_errors;

    MPI_Allreduce(&custom_errors, &total_custom_errors, 1,
                  MPI_INT, MPI_SUM, graph_comm);

    
    
    /* -----------------------------
    Test chunked pipeline broadcast
    ----------------------------- */

    int chunk_size = TAKE_CHUNK;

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
                        parent, graph_comm, chunk_size);
    }

    end = MPI_Wtime();

    double pipeline_local_time = (end - start) / REPEATS;
    double pipeline_max_time;

    MPI_Reduce(&pipeline_local_time, &pipeline_max_time, 1,
            MPI_DOUBLE, MPI_MAX, 0, graph_comm);

    /* Verify pipeline broadcast */
    int pipeline_errors = 0;

    for (int i = 0; i < DATA_SIZE; i++) {
        double expected = i * 1.5 + 10.0;

        if (data[i] != expected)
            pipeline_errors++;
    }

    int total_pipeline_errors;

    MPI_Allreduce(&pipeline_errors, &total_pipeline_errors, 1,
                MPI_INT, MPI_SUM, graph_comm);

    if (rank == 0) {
        printf("\nChunked My_Bcast_Pipeline():\n");
        printf("Chunk size: %d doubles\n", chunk_size);
        printf("Verification errors: %d\n", total_pipeline_errors);
        printf("Average time: %.9f seconds\n", pipeline_max_time);
    }


    /* -----------------------------
       Prepare for MPI_Bcast
       ----------------------------- */

    for (int i = 0; i < DATA_SIZE; i++) {
        if (rank == 0)
            data[i] = i * 1.5 + 10.0;
        else
            data[i] = -999.0;
    }

    /* -----------------------------
       Test built-in MPI_Bcast
       ----------------------------- */

    MPI_Barrier(graph_comm);

    start = MPI_Wtime();

    for (int r = 0; r < REPEATS; r++) {
        MPI_Bcast(data, DATA_SIZE, MPI_DOUBLE,
                  0, graph_comm);
    }

    end = MPI_Wtime();

    double mpi_local_time = (end - start) / REPEATS;
    double mpi_max_time;

    MPI_Reduce(&mpi_local_time, &mpi_max_time, 1,
               MPI_DOUBLE, MPI_MAX, 0, graph_comm);

    /* Verify MPI_Bcast */
    int mpi_errors = 0;

    for (int i = 0; i < DATA_SIZE; i++) {
        double expected = i * 1.5 + 10.0;

        if (data[i] != expected)
            mpi_errors++;
    }

    int total_mpi_errors;

    MPI_Allreduce(&mpi_errors, &total_mpi_errors, 1,
                  MPI_INT, MPI_SUM, graph_comm);

    /* -----------------------------
       Display results
       ----------------------------- */

    if (rank == 0) {

        printf("\n%s\n", name);
        printf("Number of processes: %d\n", size);
        printf("Message size: %d doubles\n", DATA_SIZE);
        printf("Number of repetitions: %d\n", REPEATS);

        printf("\nCustom My_Bcast():\n");
        printf("Verification errors: %d\n", total_custom_errors);
        printf("Average time: %.9f seconds\n", custom_max_time);

        printf("\nBuilt-in MPI_Bcast():\n");
        printf("Verification errors: %d\n", total_mpi_errors);
        printf("Average time: %.9f seconds\n", mpi_max_time);

        printf("\n");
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


    /* Test G2 */
    build_G2(adj);
    test_graph(adj, "G2: 4 x 4 x 4 Torus", rank, size);


    MPI_Finalize();

    return 0;
}
