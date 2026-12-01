
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N 64

/* Three adjacency matrices */
int A1[N][N];

/* Add an undirected edge */
void add_edge(int A[N][N], int u, int v)
{
    A[u][v] = 1;
    A[v][u] = 1;
}

/* Build G1: 8 x 8 torus */
void build_G1(int A[N][N])
{
    for (int x = 0; x < 8; x++)
    {
        for (int y = 0; y < 8; y++)
        {
            int u = 8*x + y;

            int right = 8*x + (y+1)%8;
            int down  = 8*((x+1)%8) + y;

            add_edge(A, u, right);
            add_edge(A, u, down);
        }
    }
}



/* Verify graph properties */
void verify_graph(int A[N][N], int expected_degree,
                  const char *name)
{
    int errors = 0;
    int total_ones = 0;

    for (int i = 0; i < N; i++)
    {
        int degree = 0;

        for (int j = 0; j < N; j++)
        {
            degree += A[i][j];
            total_ones += A[i][j];

            if (A[i][j] != A[j][i])
                errors++;
        }

        if (A[i][i] != 0)
            errors++;

        if (degree != expected_degree)
            errors++;
    }

    printf("\n%s\n", name);
    printf("Expected degree: %d\n", expected_degree);
    printf("Total ones: %d\n", total_ones);
    printf("Number of edges: %d\n", total_ones/2);
    printf("Verification errors: %d\n", errors);

    if (errors == 0)
        printf("RESULT: PASS\n");
    else
        printf("RESULT: FAIL\n");
}

/* Save adjacency matrix as CSV */
void save_matrix(int A[N][N], const char *filename)
{
    FILE *fp = fopen(filename, "w");

    if (fp == NULL)
    {
        printf("Error opening %s\n", filename);
        return;
    }

    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < N; j++)
        {
            fprintf(fp, "%d", A[i][j]);

            if (j < N-1)
                fprintf(fp, ",");
        }

        fprintf(fp, "\n");
    }

    fclose(fp);

    printf("Saved: %s\n", filename);
}

/* Gray code mapping */
int gray_code(int x)
{
    int gray[4] = {0, 1, 3, 2};
    return gray[x];
}


/* Calculate shortest-path distances using BFS */
void bfs(int A[N][N], int source, int dist[N])
{
    int queue[N];
    int front = 0;
    int rear = 0;

    /* Mark every vertex as unvisited */
    for (int i = 0; i < N; i++) {
        dist[i] = -1;
    }

    /* Start BFS from the source vertex */
    dist[source] = 0;
    queue[rear++] = source;

    /* Continue while the queue is not empty */
    while (front < rear) {

        int u = queue[front++];

        /* Examine all possible neighbors of u */
        for (int v = 0; v < N; v++) {

            /* An edge exists and v has not been visited */
            if (A[u][v] == 1 && dist[v] == -1) {

                dist[v] = dist[u] + 1;

                queue[rear++] = v;
            }
        }
    }
}

/* Run BFS from every vertex to build the distance matrix */
void calculate_distance_matrix(int A[N][N], int D[N][N])
{
    int dist[N];

    for (int source = 0; source < N; source++) {

        bfs(A, source, dist);

        for (int target = 0; target < N; target++) {
            D[source][target] = dist[target];
        }
    }
}

/* Calculate diameter and average distances */
void analyze_distances(int D[N][N], const char *name)
{
    int diameter = 0;
    double total_distance = 0.0;

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {

            if (D[i][j] > diameter) {
                diameter = D[i][j];
            }

            total_distance += D[i][j];
        }
    }

    double average_including_self =
        total_distance / (N * N);

    double average_distinct =
        total_distance / (N * (N - 1));

    printf("\n%s\n", name);
    printf("Diameter: %d\n", diameter);
    printf("Average distance (including self-pairs): %.6f\n",
           average_including_self);
    printf("Average distance (distinct vertices only): %.6f\n",
           average_distinct);
}

/* Save a distance matrix as a CSV file */
void save_distance_matrix(int D[N][N], const char *filename)
{
    FILE *file = fopen(filename, "w");

    if (file == NULL) {
        printf("Error creating %s\n", filename);
        return;
    }

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            fprintf(file, "%d", D[i][j]);

            if (j < N - 1) {
                fprintf(file, ",");
            }
        }
        fprintf(file, "\n");
    }

    fclose(file);
}



/* Main function */
int main(void)
{
    /* Initialize all matrices to zero */
    memset(A1, 0, sizeof(A1));


    /* Construct the three graphs */
    build_G1(A1);


    /* Verify graph properties */
    verify_graph(A1, 4, "G1: 8 x 8 Torus");
//-------------------------------------------------------------------
    int D1[N][N];
    calculate_distance_matrix(A1, D1);
    analyze_distances(D1, "G1: 8 x 8 Torus");
    save_distance_matrix(D1, "G1_distances_2.csv");

//---------------------------------------------------------------------

    /* Save adjacency matrices */
    printf("\nSaving adjacency matrices...\n");

    save_matrix(A1, "G1_adjacency_2.csv");


    printf("\nAll operations completed.\n");

    return 0;
}
