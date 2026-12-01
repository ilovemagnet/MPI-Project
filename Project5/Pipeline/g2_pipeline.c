
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define N 64
#define MAX_DEGREE 6

#define DATA_SIZE 10000000
#define REPEATS 10
#define CHUNK_SIZE 1024

#define TAG_CUSTOM 100
#define TAG_CHUNKED 200
#define TAG_PIPELINE 1000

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

/* -------------------------------------------------
   Build BFS tree rooted at root
   parent[v] = process that sends data to v
   ------------------------------------------------- */

void build_BFS_tree(int adj[N][N], int parent[N], int root)
{
    int visited[N] = {0};
    int queue[N];

    int front = 0;
    int rear = 0;

    for (int i = 0; i < N; i++) {
        parent[i] = -1;
    }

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


/* -------------------------------------------------
   Create MPI graph communicator
   ------------------------------------------------- */

void create_graph(int adj[N][N], MPI_Comm *graph_comm)
{
    int index[N];
    int edges[MAX_DEGREE * N];

    int edge_count = 0;

    for (int i = 0; i < N; i++) {

        for (int j = 0; j < N; j++) {

            if (adj[i][j]) {
                edges[edge_count++] = j;
            }
        }

        index[i] = edge_count;
    }

    MPI_Graph_create(
        MPI_COMM_WORLD,
        N,
        index,
        edges,
        0,
        graph_comm
    );
}


/* -------------------------------------------------
   Helper: calculate number of elements in a chunk
   ------------------------------------------------- */

int get_chunk_count(int total_count, int offset, int chunk_size)
{
    int remaining = total_count - offset;

    if (remaining > chunk_size) {
        return chunk_size;
    }

    return remaining;
}


/* -------------------------------------------------
   Original custom broadcast
   Sends the entire message to each child
   ------------------------------------------------- */

void My_Bcast(double data[], int count, int root,
              int parent[N], MPI_Comm comm)
{
    int rank;

    MPI_Comm_rank(comm, &rank);

    /* Receive the complete message from parent */

    if (rank != root) {

        MPI_Request recv_request;

        MPI_Irecv(
            data,
            count,
            MPI_DOUBLE,
            parent[rank],
            TAG_CUSTOM,
            comm,
            &recv_request
        );

        MPI_Wait(&recv_request, MPI_STATUS_IGNORE);
    }

    /* Send the complete message to children */

    MPI_Request send_requests[MAX_DEGREE];
    MPI_Status send_statuses[MAX_DEGREE];

    int send_count = 0;

    for (int child = 0; child < N; child++) {

        if (parent[child] == rank) {

            MPI_Isend(
                data,
                count,
                MPI_DOUBLE,
                child,
                TAG_CUSTOM,
                comm,
                &send_requests[send_count]
            );

            send_count++;
        }
    }

    if (send_count > 0) {
        MPI_Waitall(
            send_count,
            send_requests,
            send_statuses
        );
    }
}


/* -------------------------------------------------
   Chunked broadcast

   Sends one chunk at a time.
   Each chunk must finish forwarding before
   the next chunk is processed.

   This is chunking, not true pipelining.
   ------------------------------------------------- */

void My_Bcast_Chunked(double data[], int count, int root,
                      int parent[N], MPI_Comm comm,
                      int chunk_size)
{
    int rank;

    MPI_Comm_rank(comm, &rank);

    MPI_Request send_requests[MAX_DEGREE];
    MPI_Status send_statuses[MAX_DEGREE];

    for (int offset = 0; offset < count; offset += chunk_size) {

        int current_count =
            get_chunk_count(count, offset, chunk_size);

        /* Receive current chunk */

        if (rank != root) {

            MPI_Request recv_request;

            MPI_Irecv(
                data + offset,
                current_count,
                MPI_DOUBLE,
                parent[rank],
                TAG_CHUNKED,
                comm,
                &recv_request
            );

            MPI_Wait(&recv_request, MPI_STATUS_IGNORE);
        }

        /* Forward current chunk to children */

        int send_count = 0;

        for (int child = 0; child < N; child++) {

            if (parent[child] == rank) {

                MPI_Isend(
                    data + offset,
                    current_count,
                    MPI_DOUBLE,
                    child,
                    TAG_CHUNKED,
                    comm,
                    &send_requests[send_count]
                );

                send_count++;
            }
        }

        /* Wait before processing next chunk */

        if (send_count > 0) {

            MPI_Waitall(
                send_count,
                send_requests,
                send_statuses
            );
        }
    }
}


/* -------------------------------------------------
   TRUE PIPELINE BROADCAST

   All chunk receives are posted in advance.

   When a chunk arrives:
       1. Identify which chunk arrived.
       2. Forward that chunk immediately.
       3. Continue receiving the remaining chunks.

   Each chunk has a unique MPI tag. This allows
   chunks to arrive out of order safely.

   Multiple chunks can be in flight simultaneously.
   ------------------------------------------------- */

void My_Bcast_TruePipeline(double data[], int count, int root,
                           int parent[N], MPI_Comm comm,
                           int chunk_size)
{
    int rank;

    MPI_Comm_rank(comm, &rank);

    int num_chunks =
        (count + chunk_size - 1) / chunk_size;

    /* Check that all chunk tags are supported */

    int *tag_ub = NULL;
    int flag = 0;

    MPI_Comm_get_attr(
        comm,
        MPI_TAG_UB,
        &tag_ub,
        &flag
    );

    if (!flag || tag_ub == NULL ||
        TAG_PIPELINE + num_chunks - 1 > *tag_ub) {

        if (rank == root) {
            fprintf(stderr, "Pipeline chunk tags exceed MPI_TAG_UB.\n");
        }

        MPI_Abort(comm, 1);
    }

    /*
       Each process can have at most MAX_DEGREE
       children, and forwards every chunk to them.
    */

    int max_send_requests = num_chunks * MAX_DEGREE;

    MPI_Request *send_requests =
        malloc((size_t)max_send_requests * sizeof(MPI_Request));

    MPI_Status *send_statuses =
        malloc((size_t)max_send_requests * sizeof(MPI_Status));

    if (send_requests == NULL || send_statuses == NULL) {

        fprintf(stderr, "Rank %d: pipeline allocation failed.\n", rank);

        free(send_requests);
        free(send_statuses);

        MPI_Abort(comm, 1);
    }

    int send_count = 0;

    /* ---------------------------------------------
       ROOT PROCESS
       --------------------------------------------- */

    if (rank == root) {

        /*
           Root sends every chunk to its children.
           Different chunks use different tags.
        */

        for (int c = 0; c < num_chunks; c++) {

            int offset = c * chunk_size;

            int current_count =
                get_chunk_count(count, offset, chunk_size);

            int chunk_tag = TAG_PIPELINE + c;

            for (int child = 0; child < N; child++) {

                if (parent[child] == rank) {

                    MPI_Isend(
                        data + offset,
                        current_count,
                        MPI_DOUBLE,
                        child,
                        chunk_tag,
                        comm,
                        &send_requests[send_count]
                    );

                    send_count++;
                }
            }
        }
    }

    /* ---------------------------------------------
       NON-ROOT PROCESSES
       --------------------------------------------- */

    else {

        /*
           Post receives for ALL chunks before waiting
           for any individual chunk.
        */

        MPI_Request *recv_requests =
            malloc((size_t)num_chunks * sizeof(MPI_Request));

        if (recv_requests == NULL) {

            fprintf(stderr, "Rank %d: receive allocation failed.\n", rank);

            free(send_requests);
            free(send_statuses);

            MPI_Abort(comm, 1);
        }

        for (int c = 0; c < num_chunks; c++) {

            int offset = c * chunk_size;

            int current_count =
                get_chunk_count(count, offset, chunk_size);

            int chunk_tag = TAG_PIPELINE + c;

            MPI_Irecv(
                data + offset,
                current_count,
                MPI_DOUBLE,
                parent[rank],
                chunk_tag,
                comm,
                &recv_requests[c]
            );
        }

        /*
           Wait for whichever chunk arrives first.

           MPI_Waitany returns the index of the
           completed receive. That index identifies
           the correct chunk.
        */

        for (int received = 0; received < num_chunks; received++) {

            int completed_chunk;

            MPI_Waitany(
                num_chunks,
                recv_requests,
                &completed_chunk,
                MPI_STATUS_IGNORE
            );

            if (completed_chunk == MPI_UNDEFINED) {

                fprintf(stderr,
                        "Rank %d: no pending receive found.\n",
                        rank);

                free(recv_requests);
                free(send_requests);
                free(send_statuses);

                MPI_Abort(comm, 1);
            }

            /*
               Forward the chunk that just arrived.
               Do not wait for all other chunks first.
            */

            int offset = completed_chunk * chunk_size;

            int current_count =
                get_chunk_count(count, offset, chunk_size);

            int chunk_tag = TAG_PIPELINE + completed_chunk;

            for (int child = 0; child < N; child++) {

                if (parent[child] == rank) {

                    MPI_Isend(
                        data + offset,
                        current_count,
                        MPI_DOUBLE,
                        child,
                        chunk_tag,
                        comm,
                        &send_requests[send_count]
                    );

                    send_count++;
                }
            }
        }

        free(recv_requests);
    }

    /*
       Complete all outgoing sends before returning.
       This ensures that the data buffers remain valid
       until MPI has finished using them.
    */

    if (send_count > 0) {

        MPI_Waitall(
            send_count,
            send_requests,
            send_statuses
        );
    }

    free(send_requests);
    free(send_statuses);
}


/* -------------------------------------------------
   Initialize data before each broadcast test
   ------------------------------------------------- */

void initialize_data(double data[], int count, int rank)
{
    for (int i = 0; i < count; i++) {

        if (rank == 0) {
            data[i] = i * 1.5 + 10.0;
        }
        else {
            data[i] = -999.0;
        }
    }
}


/* -------------------------------------------------
   Verify broadcast result
   ------------------------------------------------- */

int verify_data(double data[], int count)
{
    int errors = 0;

    for (int i = 0; i < count; i++) {

        double expected = i * 1.5 + 10.0;

        if (data[i] != expected) {
            errors++;
        }
    }

    return errors;
}


/* -------------------------------------------------
   Test one broadcast method

   Timing is the maximum average time across ranks.
   ------------------------------------------------- */

void report_test(const char *name,
                 double data[],
                 int rank,
                 MPI_Comm comm,
                 double local_time)
{
    double max_time = 0.0;

    MPI_Reduce(
        &local_time,
        &max_time,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        comm
    );

    int local_errors = verify_data(data, DATA_SIZE);
    int total_errors = 0;

    MPI_Allreduce(
        &local_errors,
        &total_errors,
        1,
        MPI_INT,
        MPI_SUM,
        comm
    );

    if (rank == 0) {

        printf("\n%s\n", name);
        printf("Verification errors: %d\n", total_errors);
        printf("Average time: %.9f seconds\n", max_time);
    }
}


/* -------------------------------------------------
   Test G2
   ------------------------------------------------- */

void test_G2(int adj[N][N], int rank, int size)
{
    MPI_Comm graph_comm;

    create_graph(adj, &graph_comm);

    int parent[N];

    build_BFS_tree(adj, parent, 0);

    double *data =
        malloc((size_t)DATA_SIZE * sizeof(double));

    if (data == NULL) {

        fprintf(stderr, "Rank %d: data allocation failed.\n", rank);

        MPI_Abort(graph_comm, 1);
    }

    int chunk_size = CHUNK_SIZE;

    if (rank == 0) {

        printf("\nG1: 4 x 4 x 4 TORUS\n");
        printf("Number of processes: %d\n", size);
        printf("Message size: %d doubles\n", DATA_SIZE);
        printf("Chunk size: %d doubles\n", chunk_size);
        printf("Number of repetitions: %d\n", REPEATS);
    }


    /* =============================================
       TEST 1: ORIGINAL CUSTOM BROADCAST
       ============================================= */

    initialize_data(data, DATA_SIZE, rank);

    MPI_Barrier(graph_comm);

    double start = MPI_Wtime();

    for (int r = 0; r < REPEATS; r++) {

        My_Bcast(
            data,
            DATA_SIZE,
            0,
            parent,
            graph_comm
        );
    }

    double end = MPI_Wtime();

    double local_time = (end - start) / REPEATS;

    report_test(
        "Original My_Bcast()",
        data,
        rank,
        graph_comm,
        local_time
    );


    /* =============================================
       TEST 2: CHUNKED BROADCAST
       ============================================= */

    initialize_data(data, DATA_SIZE, rank);

    MPI_Barrier(graph_comm);

    start = MPI_Wtime();

    for (int r = 0; r < REPEATS; r++) {

        My_Bcast_Chunked(
            data,
            DATA_SIZE,
            0,
            parent,
            graph_comm,
            chunk_size
        );
    }

    end = MPI_Wtime();

    local_time = (end - start) / REPEATS;

    report_test(
        "Chunked My_Bcast_Chunked()",
        data,
        rank,
        graph_comm,
        local_time
    );


    /* =============================================
       TEST 3: TRUE PIPELINE BROADCAST
       ============================================= */

    initialize_data(data, DATA_SIZE, rank);

    MPI_Barrier(graph_comm);

    start = MPI_Wtime();

    for (int r = 0; r < REPEATS; r++) {

        My_Bcast_TruePipeline(
            data,
            DATA_SIZE,
            0,
            parent,
            graph_comm,
            chunk_size
        );
    }

    end = MPI_Wtime();

    local_time = (end - start) / REPEATS;

    report_test(
        "True Pipeline My_Bcast_TruePipeline()",
        data,
        rank,
        graph_comm,
        local_time
    );


    /* =============================================
       TEST 4: BUILT-IN MPI_Bcast
       ============================================= */

    initialize_data(data, DATA_SIZE, rank);

    MPI_Barrier(graph_comm);

    start = MPI_Wtime();

    for (int r = 0; r < REPEATS; r++) {

        MPI_Bcast(
            data,
            DATA_SIZE,
            MPI_DOUBLE,
            0,
            graph_comm
        );
    }

    end = MPI_Wtime();

    local_time = (end - start) / REPEATS;

    report_test(
        "Built-in MPI_Bcast()",
        data,
        rank,
        graph_comm,
        local_time
    );


    free(data);

    MPI_Comm_free(&graph_comm);
}


/* -------------------------------------------------
   MAIN
   ------------------------------------------------- */

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size != N) {

        if (rank == 0) {
            printf("ERROR: Run with exactly 64 processes.\n");
        }

        MPI_Finalize();
        return 1;
    }

    int adj[N][N];

    build_G2(adj);

    test_G2(adj, rank, size);

    MPI_Finalize();

    return 0;
}

