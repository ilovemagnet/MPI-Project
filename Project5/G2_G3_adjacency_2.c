
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N 64

/* Three adjacency matrices */
int A2[N][N];
int A3[N][N];

/* Add an undirected edge */
void add_edge(int A[N][N], int u, int v)
{
    A[u][v] = 1;
    A[v][u] = 1;
}


/* Build G2: 4 x 4 x 4 torus */
void build_G2(int A[N][N])
{
    for (int x = 0; x < 4; x++)
    {
        for (int y = 0; y < 4; y++)
        {
            for (int z = 0; z < 4; z++)
            {
                int u = 16*x + 4*y + z;

                int xp = 16*((x+1)%4) + 4*y + z;
                int yp = 16*x + 4*((y+1)%4) + z;
                int zp = 16*x + 4*y + (z+1)%4;

                add_edge(A, u, xp);
                add_edge(A, u, yp);
                add_edge(A, u, zp);
            }
        }
    }
}

/* Build G3: 6-dimensional hypercube */
void build_G3(int A[N][N])
{
    for (int u = 0; u < 64; u++)
    {
        for (int k = 0; k < 6; k++)
        {
            int v = u ^ (1 << k);

            if (u < v)
            {
                add_edge(A, u, v);
            }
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

/* Map G2 coordinates to G3 binary vertex */
int map_G2_to_G3(int x, int y, int z)
{
    int gx = gray_code(x);
    int gy = gray_code(y);
    int gz = gray_code(z);

    return (gx << 4) | (gy << 2) | gz;
}

/* Verify G2 and G3 isomorphism */
void verify_isomorphism(int A2[N][N], int A3[N][N])
{
    int errors = 0;

    for (int x = 0; x < 4; x++)
    {
        for (int y = 0; y < 4; y++)
        {
            for (int z = 0; z < 4; z++)
            {
                int u = 16*x + 4*y + z;
                int fu = map_G2_to_G3(x, y, z);

                for (int a = 0; a < 4; a++)
                {
                    for (int b = 0; b < 4; b++)
                    {
                        for (int c = 0; c < 4; c++)
                        {
                            int v = 16*a + 4*b + c;
                            int fv = map_G2_to_G3(a, b, c);

                            if (A2[u][v] != A3[fu][fv])
                                errors++;
                        }
                    }
                }
            }
        }
    }

    printf("\nG2 and G3 isomorphism check\n");
    printf("Mismatched adjacency entries: %d\n", errors);

    if (errors == 0)
        printf("RESULT: ISOMORPHISM VERIFIED\n");
    else
        printf("RESULT: ISOMORPHISM FAILED\n");
}

//-----------------------------------------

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
//--------------------------------------------------------------------------------

/* Main function */
int main(void)
{
    /* Initialize all matrices to zero */
    memset(A2, 0, sizeof(A2));
    memset(A3, 0, sizeof(A3));

    /* Construct the three graphs */
    build_G2(A2);
    build_G3(A3);

    /* Verify graph properties */
    verify_graph(A2, 6, "G2: 4 x 4 x 4 Torus");
    verify_graph(A3, 6, "G3: 6D Hypercube");

    /* Verify graph isomorphism */
    verify_isomorphism(A2, A3);

    //-----------------------------
    /* Distance matrices */
    int D2[N][N];
    int D3[N][N];

    /* Calculate all-pairs shortest-path distances */
    calculate_distance_matrix(A2, D2);
    calculate_distance_matrix(A3, D3);

    /* Analyze each graph */
    analyze_distances(D2, "G2: 4 x 4 x 4 Torus");
    analyze_distances(D3, "G3: 6D Hypercube");

    /* Save distance matrices */
    save_distance_matrix(D2, "G2_distances_2.csv");
    save_distance_matrix(D3, "G3_distances_2.csv");

    /* Save adjacency matrices */
    printf("\nSaving adjacency matrices...\n");

    save_matrix(A2, "G2_adjacency_2.csv");
    save_matrix(A3, "G3_adjacency_2.csv");

    printf("\nAll operations completed.\n");

    return 0;
}
