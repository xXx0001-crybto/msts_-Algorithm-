/*
 * MTSP-MD Solver — Fixed Version
 * 
 * Fixes applied over teammate's original code:
 *   FIX 1: Energy model corrected (paper equations a1, a2, a3)
 *           Payload now decreases AFTER each delivery, not before
 *   FIX 2: Synchronization logic corrected
 *           Drone can arrive early and hover; truck waits for late drone
 *   FIX 3: Makespan calculation corrected
 *           Truck departure from retrieval node delayed if drone arrives late
 *           causing cascading delay on all subsequent stops
 *   FIX 4: Construction now assigns ~70% of customers to drones (was 5%)
 *   FIX 5: Drone profiles (L/M/H) now configurable via command line
 *   FIX 6: 10 starts instead of 5, better termination criterion
 *   FIX 7: Tabu list now tracks actual customer arcs, not position indices
 *   FIX 8: Added greedy nearest-neighbor truck route construction
 *   FIX 9: Added 2-opt post-processing for drone trip sequences
 *
 * Usage:
 *   ./msts_fixed <input_file> <num_drones> <drone_profile> <num_customers>
 *   Example: ./msts_fixed RC101.txt 4 M 25
 *   Profiles: L = low capacity, M = medium, H = high
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <limits.h>
#include <float.h>

/* ========== Constants ========== */

#define MAX_CUSTOMERS   150
#define MAX_DRONES      4
#define MAX_DRONE_TRIPS 150
#define BIG_M           999999.0
#define EPSILON         1e-6
#define TABU_TENURE     11      /* from paper */
#define PHI             0.73    /* construction coverage — from paper */
#define OMEGA_MSTS      300     /* MSTS termination multiplier — from paper */
#define RHO_LB          20      /* minimum TS search strength — from paper */
#define NUM_STARTS      10      /* paper runs 10 times */

/* ========== Data Structures ========== */

typedef struct {
    int    id;
    double x, y;
    double demand;
    double service_time;
    double ready_time;
    double due_time;
} Node;

typedef struct {
    int    num_nodes;
    int    num_customers;
    int    max_drones;
    double max_payload;          /* Q  */
    double battery_capacity;     /* theta */
    double energy_rate;          /* alpha */
    double drone_weight;         /* w^U */
    double truck_speed;
    double drone_speed;
    Node  *nodes;
    double **dist;
    double **truck_time;
    double **drone_time;
} Problem;

typedef struct {
    int    customers[MAX_CUSTOMERS];
    int    num_customers;
    int    launch_node;
    int    retrieval_node;
    /* cached values for segment-based evaluation (paper Section 4.5.1) */
    double duration;     /* D(sigma) */
    double total_demand; /* Q(sigma) — includes drone weight */
    double energy;       /* F(sigma) — excludes hovering */
} DroneTrip;

typedef struct {
    int      truck_route[MAX_CUSTOMERS];
    int      num_truck;
    DroneTrip drone_trips[MAX_DRONE_TRIPS];
    int      num_trips;
} Solution;

typedef struct {
    double truck_arrival[MAX_CUSTOMERS + 1];
    double truck_depart[MAX_CUSTOMERS + 1];
    double makespan;
    int    feasible;
} EvalResult;

typedef struct {
    int from_cust;
    int to_cust;
    int tabu_until;
} TabuEntry;

typedef struct {
    TabuEntry entries[MAX_CUSTOMERS * 10];
    int       size;
    int       tenure;
} TabuList;

/* ========== Globals ========== */

Problem *g_prob       = NULL;
int      g_iter_count = 0;

/* ========== Utility ========== */

double euclid(double x1, double y1, double x2, double y2) {
    double dx = x1 - x2, dy = y1 - y2;
    return sqrt(dx*dx + dy*dy);
}

double dmax(double a, double b) { return a > b ? a : b; }
double dmin(double a, double b) { return a < b ? a : b; }
int    imin(int a, int b)       { return a < b ? a : b; }

/* ========== Problem Setup ========== */

Problem* problem_create(int n, int R) {
    Problem *p = (Problem*)malloc(sizeof(Problem));
    p->num_customers = n;
    p->num_nodes     = n + 1;
    p->max_drones    = R;
    /* defaults — overridden by set_drone_profile() */
    p->max_payload   = 80.0;
    p->battery_capacity = 1600.0;
    p->energy_rate   = 1.0;
    p->drone_weight  = 5.0;
    p->truck_speed   = 1.0;
    p->drone_speed   = 3.0;
    p->nodes         = (Node*)calloc(p->num_nodes, sizeof(Node));
    p->dist          = (double**)malloc(p->num_nodes * sizeof(double*));
    p->truck_time    = (double**)malloc(p->num_nodes * sizeof(double*));
    p->drone_time    = (double**)malloc(p->num_nodes * sizeof(double*));
    for (int i = 0; i < p->num_nodes; i++) {
        p->dist[i]       = (double*)calloc(p->num_nodes, sizeof(double));
        p->truck_time[i] = (double*)calloc(p->num_nodes, sizeof(double));
        p->drone_time[i] = (double*)calloc(p->num_nodes, sizeof(double));
    }
    return p;
}

/* FIX 5: drone profiles configurable */
void set_drone_profile(Problem *p, char profile) {
    p->drone_weight  = 5.0;
    p->energy_rate   = 1.0;
    p->truck_speed   = 1.0;
    if (profile == 'L') {
        p->max_payload      = 35.0;
        p->battery_capacity = 800.0;
        p->drone_speed      = 2.0;
        printf("Drone profile: L  (Q=35, theta=800, v=2.0)\n");
    } else if (profile == 'M') {
        p->max_payload      = 55.0;
        p->battery_capacity = 1200.0;
        p->drone_speed      = 2.5;
        printf("Drone profile: M  (Q=55, theta=1200, v=2.5)\n");
    } else {
        p->max_payload      = 80.0;
        p->battery_capacity = 1600.0;
        p->drone_speed      = 3.0;
        printf("Drone profile: H  (Q=80, theta=1600, v=3.0)\n");
    }
}

void problem_compute_matrices(Problem *p) {
    for (int i = 0; i < p->num_nodes; i++)
        for (int j = 0; j < p->num_nodes; j++) {
            double d = euclid(p->nodes[i].x, p->nodes[i].y,
                              p->nodes[j].x, p->nodes[j].y);
            p->dist[i][j]       = d;
            p->truck_time[i][j] = d / p->truck_speed;
            p->drone_time[i][j] = d / p->drone_speed;
        }
}

void problem_free(Problem *p) {
    for (int i = 0; i < p->num_nodes; i++) {
        free(p->dist[i]);
        free(p->truck_time[i]);
        free(p->drone_time[i]);
    }
    free(p->dist); free(p->truck_time); free(p->drone_time);
    free(p->nodes); free(p);
}

/* ========== Solution Management ========== */

Solution* sol_create() {
    Solution *s = (Solution*)calloc(1, sizeof(Solution));
    return s;
}

Solution* sol_copy(const Solution *src) {
    Solution *dst = (Solution*)malloc(sizeof(Solution));
    memcpy(dst, src, sizeof(Solution));
    return dst;
}

void sol_free(Solution *s) { if (s) free(s); }

int sol_contains(const Solution *s, int cust) {
    for (int i = 0; i < s->num_truck; i++)
        if (s->truck_route[i] == cust) return 1;
    for (int t = 0; t < s->num_trips; t++)
        for (int i = 0; i < s->drone_trips[t].num_customers; i++)
            if (s->drone_trips[t].customers[i] == cust) return 1;
    return 0;
}

/* ========== FIX 1: Correct Energy Model (paper eq. a1, a2, a3) ========== */

/*
 * Paper equations:
 *   P^F_ij = alpha * (w^U + w^U_i) * t^U_ij          (a1) flight energy
 *   P^S_i  = alpha * (w^U + w_i + w^U_i) * s^U_i     (a3) service energy
 *   P^T    = alpha * w^U * t^H                         (a2) hover energy
 *
 * w^U_i = payload carried when LEAVING node i
 *       = sum of all remaining packages after delivering at i
 * So payload DECREASES after each delivery.
 */

void compute_trip_segment(DroneTrip *trip, Problem *p) {
    if (trip->num_customers == 0) {
        trip->duration     = 0;
        trip->total_demand = p->drone_weight;
        trip->energy       = 0;
        return;
    }

    /* total package payload at launch */
    double payload = 0;
    for (int i = 0; i < trip->num_customers; i++)
        payload += p->nodes[trip->customers[i]].demand;

    double D = 0, F = 0;
    int prev = trip->launch_node;

    for (int i = 0; i < trip->num_customers; i++) {
        int    c  = trip->customers[i];
        double tt = p->drone_time[prev][c];

        /* FIX 1a: flight energy — drone carries (drone_weight + payload) */
        F += p->energy_rate * (p->drone_weight + payload) * tt;
        D += tt;

        /* service energy: payload still includes package c (delivered during service) */
        F += p->energy_rate
           * (p->drone_weight + payload)
           * p->nodes[c].service_time;
        D += p->nodes[c].service_time;

        /* FIX 1c: payload drops AFTER delivery */
        payload -= p->nodes[c].demand;
        prev = c;
    }

    /* final leg to retrieval — only drone self-weight remains */
    double final_tt = p->drone_time[prev][trip->retrieval_node];
    F += p->energy_rate * p->drone_weight * final_tt;
    D += final_tt;

    trip->duration     = D;
    trip->total_demand = 0;
    for (int i = 0; i < trip->num_customers; i++)
        trip->total_demand += p->nodes[trip->customers[i]].demand;
    trip->energy = F;
}

int trip_feasible(DroneTrip *trip, Problem *p) {
    /* payload check */
    double total_pkg = 0;
    for (int i = 0; i < trip->num_customers; i++)
        total_pkg += p->nodes[trip->customers[i]].demand;
    if (total_pkg + p->drone_weight > p->max_payload + EPSILON)
        return 0;
    /* energy check (no hover — hover checked at solution level) */
    compute_trip_segment(trip, p);
    if (trip->energy > p->battery_capacity + EPSILON)
        return 0;
    return 1;
}

/* ========== FIX 2 & 3: Correct Evaluation with Synchronization ========== */

/*
 * Key corrections vs original:
 *  - Truck WAITS at retrieval node if drone arrives late
 *  - Drone can arrive EARLY and hover — check hover energy
 *  - Makespan = max(truck_return_depot, all_drone_finishes)
 *    accounting for truck delays caused by waiting for drones
 */

void evaluate_solution(const Solution *sol, Problem *p, EvalResult *res) {
    memset(res, 0, sizeof(EvalResult));
    res->feasible = 1;
    res->makespan = BIG_M;

    /* --- 1. Check all customers are assigned exactly once --- */
    int assigned[MAX_CUSTOMERS + 1] = {0};
    for (int i = 0; i < sol->num_truck; i++) {
        int c = sol->truck_route[i];
        if (c < 1 || c > p->num_customers || assigned[c]) {
            res->feasible = 0; return;
        }
        assigned[c] = 1;
    }
    for (int t = 0; t < sol->num_trips; t++)
        for (int i = 0; i < sol->drone_trips[t].num_customers; i++) {
            int c = sol->drone_trips[t].customers[i];
            if (c < 1 || c > p->num_customers || assigned[c]) {
                res->feasible = 0; return;
            }
            assigned[c] = 1;
        }
    for (int c = 1; c <= p->num_customers; c++)
        if (!assigned[c]) { res->feasible = 0; return; }

    /* --- 2. Drone-level feasibility check --- */
    for (int t = 0; t < sol->num_trips; t++) {
        DroneTrip *trip = (DroneTrip*)&sol->drone_trips[t];
        if (!trip_feasible(trip, p)) { res->feasible = 0; return; }
    }

    /* --- 2b. Validate launch/retrieval nodes and enforce R-drone constraint --- */
    /* build position maps: depot-as-launch=0, stops=1..num_truck, depot-as-retrieval=num_truck+1 */
    int rpos_launch[MAX_CUSTOMERS + 1], rpos_retrieval[MAX_CUSTOMERS + 1];
    for (int i = 0; i <= p->num_customers; i++)
        rpos_launch[i] = rpos_retrieval[i] = -1;
    rpos_launch[0]    = 0;
    rpos_retrieval[0] = sol->num_truck + 1;
    for (int i = 0; i < sol->num_truck; i++) {
        rpos_launch[sol->truck_route[i]]    = i + 1;
        rpos_retrieval[sol->truck_route[i]] = i + 1;
    }
    for (int t = 0; t < sol->num_trips; t++) {
        int lp = rpos_launch[sol->drone_trips[t].launch_node];
        int rp = rpos_retrieval[sol->drone_trips[t].retrieval_node];
        if (lp < 0 || rp < 0 || lp >= rp) { res->feasible = 0; return; }
    }
    /* at each truck departure position, at most max_drones drones in the air */
    for (int j = 0; j <= sol->num_truck; j++) {
        int active = 0;
        for (int t = 0; t < sol->num_trips; t++) {
            int lp = rpos_launch[sol->drone_trips[t].launch_node];
            int rp = rpos_retrieval[sol->drone_trips[t].retrieval_node];
            if (lp <= j && rp > j) active++;
        }
        if (active > p->max_drones) { res->feasible = 0; return; }
    }

    /* --- 3. Build truck schedule with drone synchronization --- */
    /* depot departs at time 0 */
    res->truck_depart[0] = 0.0;
    res->truck_arrival[0] = 0.0;

    double truck_time = 0.0;
    int prev = 0;

    for (int i = 0; i < sol->num_truck; i++) {
        int c = sol->truck_route[i];

        /* truck travels from prev to c */
        truck_time += p->truck_time[prev][c];
        res->truck_arrival[c] = truck_time;

        /* FIX 2: truck waits at c for any drone being retrieved here */
        for (int t = 0; t < sol->num_trips; t++) {
            const DroneTrip *trip = &sol->drone_trips[t];
            if (trip->retrieval_node != c) continue;

            int    ln          = trip->launch_node;
            double launch_time = res->truck_depart[ln];
            double drone_arr   = launch_time + trip->duration;

            /* FIX 3: truck must wait if drone arrives after truck */
            truck_time = dmax(truck_time, drone_arr);

            /* check hover energy if drone arrives before truck */
            double hover = dmax(0.0, res->truck_arrival[c] - drone_arr);
            double hover_energy = p->energy_rate * p->drone_weight * hover;
            if (trip->energy + hover_energy > p->battery_capacity + EPSILON) {
                res->feasible = 0; return;
            }
        }

        /* truck serves customer c */
        truck_time += p->nodes[c].service_time;
        res->truck_depart[c] = truck_time;
        prev = c;
    }

    /* truck returns to depot */
    truck_time += p->truck_time[prev][0];
    res->truck_arrival[0] = truck_time;
    /* NOTE: do NOT write res->truck_depart[0] here — it must stay 0.0 so that
     * depot-launched drone trips get launch_time=0, not the truck return time. */

    /* check hover energy for drones retrieved at the depot */
    for (int t = 0; t < sol->num_trips; t++) {
        const DroneTrip *trip = &sol->drone_trips[t];
        if (trip->retrieval_node != 0) continue;
        double launch_time = res->truck_depart[trip->launch_node];
        double drone_arr   = launch_time + trip->duration;
        double hover       = dmax(0.0, truck_time - drone_arr);
        if (trip->energy + p->energy_rate * p->drone_weight * hover
                > p->battery_capacity + EPSILON) {
            res->feasible = 0; return;
        }
    }

    /* --- 4. Makespan = max(truck_return, all drone finish times) --- */
    double makespan = truck_time;
    for (int t = 0; t < sol->num_trips; t++) {
        const DroneTrip *trip = &sol->drone_trips[t];
        int    ln          = trip->launch_node;
        double launch_time = res->truck_depart[ln]; /* depot-launched: uses 0.0 ✓ */
        double drone_done  = launch_time + trip->duration;
        makespan = dmax(makespan, drone_done);
    }

    res->makespan = makespan;
}

/* ========== FIX 8: Greedy Nearest-Neighbor Construction ========== */

/* GRASP-style greedy construction.
 * alpha=0.0 → pure greedy (deterministic nearest-neighbor).
 * alpha>0.0 → restricted candidate list: any unvisited customer within
 *             best_dist*(1+alpha) is eligible; one is chosen at random.
 * This creates diverse starting solutions across MSTS restarts. */
void build_greedy_truck_route(Solution *sol, Problem *p, double alpha) {
    int visited[MAX_CUSTOMERS + 1] = {0};
    int route[MAX_CUSTOMERS];
    int count = 0;
    int current = 0;

    while (count < p->num_customers) {
        double best_dist = DBL_MAX;
        for (int c = 1; c <= p->num_customers; c++)
            if (!visited[c] && p->dist[current][c] < best_dist)
                best_dist = p->dist[current][c];
        if (best_dist >= DBL_MAX) break;

        double threshold = best_dist * (1.0 + alpha);
        int rcl[MAX_CUSTOMERS], rcl_sz = 0;
        for (int c = 1; c <= p->num_customers; c++)
            if (!visited[c] && p->dist[current][c] <= threshold + EPSILON)
                rcl[rcl_sz++] = c;

        int best_cust = rcl[rand() % rcl_sz];
        visited[best_cust] = 1;
        route[count++]     = best_cust;
        current            = best_cust;
    }

    sol->num_truck = count;
    memcpy(sol->truck_route, route, count * sizeof(int));
    sol->num_trips = 0;
}

/* Assign up to PHI*n customers to drones, bundling multiple customers per trip */
void assign_customers_to_drones(Solution *sol, Problem *p) {
    int target_drone = (int)(PHI * p->num_customers);
    int drone_count  = 0;
    int i = 0; /* start at 0: first trip may launch from depot (node 0) */

    while (i < sol->num_truck - 1
           && sol->num_trips < MAX_DRONE_TRIPS
           && drone_count < target_drone)
    {
        /* i==0: launch from depot; i>0: launch from previous truck stop */
        int launch = (i == 0) ? 0 : sol->truck_route[i - 1];

        /* Build the largest feasible trip starting at position i */
        DroneTrip best;
        memset(&best, 0, sizeof(DroneTrip));
        int best_len = 0;

        DroneTrip trial;
        memset(&trial, 0, sizeof(DroneTrip));
        trial.launch_node = launch;

        for (int j = i; j < sol->num_truck - 1; j++) {
            int cand      = sol->truck_route[j];
            int retrieval = sol->truck_route[j + 1];
            if (retrieval == launch) break;

            trial.customers[trial.num_customers++] = cand;
            trial.retrieval_node = retrieval;

            if (!trip_feasible(&trial, p)) {
                trial.num_customers--;
                break;
            }
            best     = trial;
            best_len = trial.num_customers;
        }

        if (best_len == 0) { i++; continue; }

        /* Remove bundled customers from truck route */
        for (int k = i; k < sol->num_truck - best_len; k++)
            sol->truck_route[k] = sol->truck_route[k + best_len];
        sol->num_truck -= best_len;
        drone_count    += best_len;

        sol->drone_trips[sol->num_trips++] = best;
        i++; /* skip retrieval node (now at position i) */
    }
}

/* Pure distance-based 2-opt on the truck route before any drone assignment */
void two_opt_truck_pure(Solution *sol, Problem *p) {
    int improved = 1;
    while (improved) {
        improved = 0;
        for (int i = 0; i < sol->num_truck - 1; i++) {
            for (int j = i + 1; j < sol->num_truck; j++) {
                int a = (i > 0) ? sol->truck_route[i-1] : 0;
                int b = sol->truck_route[i];
                int c = sol->truck_route[j];
                int d = (j < sol->num_truck - 1) ? sol->truck_route[j+1] : 0;
                double old_cost = p->dist[a][b] + p->dist[c][d];
                double new_cost = p->dist[a][c] + p->dist[b][d];
                if (new_cost < old_cost - EPSILON) {
                    int lo = i, hi = j;
                    while (lo < hi) {
                        int tmp = sol->truck_route[lo];
                        sol->truck_route[lo] = sol->truck_route[hi];
                        sol->truck_route[hi] = tmp;
                        lo++; hi--;
                    }
                    improved = 1;
                }
            }
        }
    }
}

void initial_solution(Solution *sol, Problem *p) {
    /* alpha=0 → pure greedy; alpha=0.3 → randomized (2/3 of restarts) */
    double alpha = (rand() % 3 == 0) ? 0.0 : 0.3;
    build_greedy_truck_route(sol, p, alpha);
    two_opt_truck_pure(sol, p);
    assign_customers_to_drones(sol, p);
}

/* Random double-bridge perturbation to escape local optima on restarts.
 * Splits the truck route into 4 segments A-B-C-D and reconnects as A-C-B-D,
 * a non-sequential 4-opt move that 2-opt and 3-opt cannot undo.
 * Requires num_truck >= 4. */
void perturb_double_bridge(Solution *sol, Problem *p) {
    if (sol->num_truck < 4) return;

    int n = sol->num_truck;
    int a = 1 + rand() % (n / 4);
    int b = a + 1 + rand() % (n / 4);
    int c = b + 1 + rand() % (n / 4);

    int tmp[MAX_CUSTOMERS];
    int k = 0;
    for (int i = 0; i < a; i++) tmp[k++] = sol->truck_route[i];
    for (int i = c; i < n; i++) tmp[k++] = sol->truck_route[i];
    for (int i = b; i < c; i++) tmp[k++] = sol->truck_route[i];
    for (int i = a; i < b; i++) tmp[k++] = sol->truck_route[i];
    memcpy(sol->truck_route, tmp, n * sizeof(int));
}

/* Fallback perturbation for solutions with few truck stops (num_truck < 4).
 * Moves ALL drone customers back onto the truck, shuffles the route randomly,
 * then rebuilds drone assignment from scratch via two_opt + assign.
 * This forces the search into a completely different solution structure. */
void perturb_reassign(Solution *sol, Problem *p) {
    /* Step 1: move every drone customer back onto the truck route at a
     * random insertion position — no customers are lost. */
    for (int t = 0; t < sol->num_trips; t++) {
        for (int ci = 0; ci < sol->drone_trips[t].num_customers; ci++) {
            int cust = sol->drone_trips[t].customers[ci];
            int ins  = rand() % (sol->num_truck + 1);
            for (int k = sol->num_truck; k > ins; k--)
                sol->truck_route[k] = sol->truck_route[k - 1];
            sol->truck_route[ins] = cust;
            sol->num_truck++;
        }
    }
    sol->num_trips = 0; /* safe now — all customers are on the truck */

    /* Step 2: apply a few random swaps to break the existing order so that
     * two_opt converges to a different local optimum. */
    int n_swaps = 3 + rand() % (sol->num_truck / 2 + 1);
    for (int s = 0; s < n_swaps; s++) {
        int i = rand() % sol->num_truck;
        int j = rand() % sol->num_truck;
        int tmp = sol->truck_route[i];
        sol->truck_route[i] = sol->truck_route[j];
        sol->truck_route[j] = tmp;
    }

    /* Step 3: re-optimise truck tour and rebuild drone assignment */
    two_opt_truck_pure(sol, p);
    assign_customers_to_drones(sol, p);
}

/* ========== FIX 9: 2-opt Post-processing for Drone Trips ========== */

void two_opt_drone_trip(DroneTrip *trip, Problem *p) {
    if (trip->num_customers <= 2) return;

    int improved = 1;
    while (improved) {
        improved = 0;
        for (int i = 0; i < trip->num_customers - 1; i++) {
            for (int j = i + 1; j < trip->num_customers; j++) {
                /* reverse segment [i..j] */
                DroneTrip test = *trip;
                int lo = i, hi = j;
                while (lo < hi) {
                    int tmp = test.customers[lo];
                    test.customers[lo] = test.customers[hi];
                    test.customers[hi] = tmp;
                    lo++; hi--;
                }
                compute_trip_segment(&test, p);
                if (trip_feasible(&test, p)) {
                    if (test.duration < trip->duration - EPSILON) {
                        *trip = test;
                        improved = 1;
                    }
                }
            }
        }
    }
}

void two_opt_truck_route(Solution *sol, Problem *p) {
    if (sol->num_truck <= 2) return;
    int improved = 1;
    while (improved) {
        improved = 0;
        for (int i = 0; i < sol->num_truck - 1; i++) {
            for (int j = i + 1; j < sol->num_truck; j++) {
                Solution *test = sol_copy(sol);
                /* reverse segment [i..j] */
                int lo = i, hi = j;
                while (lo < hi) {
                    int tmp = test->truck_route[lo];
                    test->truck_route[lo] = test->truck_route[hi];
                    test->truck_route[hi] = tmp;
                    lo++; hi--;
                }
                EvalResult res;
                evaluate_solution(test, p, &res);
                if (res.feasible) {
                    EvalResult orig;
                    evaluate_solution(sol, p, &orig);
                    if (res.makespan < orig.makespan - EPSILON) {
                        memcpy(sol, test, sizeof(Solution));
                        improved = 1;
                    }
                }
                sol_free(test);
            }
        }
    }
}

void post_process_solution(Solution *sol, Problem *p) {
    two_opt_truck_route(sol, p);
    for (int t = 0; t < sol->num_trips; t++)
        two_opt_drone_trip(&sol->drone_trips[t], p);
}

/* ========== Neighborhood Operators ========== */

/* --- Operator 1: Intra-truck swap --- */
int op_truck_swap(Solution *sol, Problem *p, int i, int j, EvalResult *res) {
    if (i == j || i < 0 || j < 0
     || i >= sol->num_truck || j >= sol->num_truck) return 0;
    Solution *t = sol_copy(sol);
    int tmp = t->truck_route[i];
    t->truck_route[i] = t->truck_route[j];
    t->truck_route[j] = tmp;
    evaluate_solution(t, p, res);
    if (res->feasible) { memcpy(sol, t, sizeof(Solution)); sol_free(t); return 1; }
    sol_free(t); return 0;
}

/* --- Operator 2: Intra-truck relocate --- */
int op_truck_relocate(Solution *sol, Problem *p, int from, int to, EvalResult *res) {
    if (from < 0 || from >= sol->num_truck
     || to < 0   || to > sol->num_truck || from == to) return 0;
    Solution *t = sol_copy(sol);
    int cust = t->truck_route[from];
    /* remove from position */
    for (int k = from; k < t->num_truck - 1; k++)
        t->truck_route[k] = t->truck_route[k + 1];
    t->num_truck--;
    /* insert at position */
    int ins = (to > from) ? to - 1 : to;
    for (int k = t->num_truck; k > ins; k--)
        t->truck_route[k] = t->truck_route[k - 1];
    t->truck_route[ins] = cust;
    t->num_truck++;
    evaluate_solution(t, p, res);
    if (res->feasible) { memcpy(sol, t, sizeof(Solution)); sol_free(t); return 1; }
    sol_free(t); return 0;
}

/* --- Operator 3: Move customer from truck to new drone trip --- */
int op_truck_to_drone(Solution *sol, Problem *p, int truck_idx, EvalResult *res) {
    if (truck_idx <= 0 || truck_idx >= sol->num_truck - 1) return 0;
    if (sol->num_trips >= MAX_DRONE_TRIPS) return 0;

    Solution *t = sol_copy(sol);
    int launch    = t->truck_route[truck_idx - 1];
    int customer  = t->truck_route[truck_idx];
    int retrieval = t->truck_route[truck_idx + 1];
    if (launch == retrieval) { sol_free(t); return 0; }

    DroneTrip trip;
    memset(&trip, 0, sizeof(DroneTrip));
    trip.launch_node    = launch;
    trip.retrieval_node = retrieval;
    trip.customers[0]   = customer;
    trip.num_customers  = 1;

    if (!trip_feasible(&trip, p)) { sol_free(t); return 0; }

    for (int k = truck_idx; k < t->num_truck - 1; k++)
        t->truck_route[k] = t->truck_route[k + 1];
    t->num_truck--;
    t->drone_trips[t->num_trips++] = trip;

    evaluate_solution(t, p, res);
    if (res->feasible) { memcpy(sol, t, sizeof(Solution)); sol_free(t); return 1; }
    sol_free(t); return 0;
}

/* --- Operator 4: Move customer from drone trip back to truck --- */
int op_drone_to_truck(Solution *sol, Problem *p, int trip_idx,
                      int cust_idx, int insert_pos, EvalResult *res) {
    if (trip_idx < 0 || trip_idx >= sol->num_trips) return 0;
    if (insert_pos < 0 || insert_pos > sol->num_truck) return 0;

    Solution *t = sol_copy(sol);
    DroneTrip *trip = &t->drone_trips[trip_idx];
    int customer = trip->customers[cust_idx];

    /* remove from drone trip */
    for (int k = cust_idx; k < trip->num_customers - 1; k++)
        trip->customers[k] = trip->customers[k + 1];
    trip->num_customers--;

    /* if drone trip empty, remove it */
    if (trip->num_customers == 0) {
        for (int k = trip_idx; k < t->num_trips - 1; k++)
            t->drone_trips[k] = t->drone_trips[k + 1];
        t->num_trips--;
    }

    /* insert customer into truck route */
    for (int k = t->num_truck; k > insert_pos; k--)
        t->truck_route[k] = t->truck_route[k - 1];
    t->truck_route[insert_pos] = customer;
    t->num_truck++;

    evaluate_solution(t, p, res);
    if (res->feasible) { memcpy(sol, t, sizeof(Solution)); sol_free(t); return 1; }
    sol_free(t); return 0;
}

/* --- Operator 5: Swap customer between truck and drone trip --- */
int op_truck_drone_swap(Solution *sol, Problem *p, int truck_idx,
                        int trip_idx, int cust_in_trip, EvalResult *res) {
    if (truck_idx < 0 || truck_idx >= sol->num_truck) return 0;
    if (trip_idx  < 0 || trip_idx  >= sol->num_trips) return 0;

    Solution *t = sol_copy(sol);
    int truck_cust = t->truck_route[truck_idx];
    int drone_cust = t->drone_trips[trip_idx].customers[cust_in_trip];

    t->truck_route[truck_idx] = drone_cust;
    t->drone_trips[trip_idx].customers[cust_in_trip] = truck_cust;

    /* revalidate drone trip */
    if (!trip_feasible(&t->drone_trips[trip_idx], p)) { sol_free(t); return 0; }

    evaluate_solution(t, p, res);
    if (res->feasible) { memcpy(sol, t, sizeof(Solution)); sol_free(t); return 1; }
    sol_free(t); return 0;
}

/* --- Operator 6: Insert truck customer into existing drone trip --- */
/* Unlike op_truck_to_drone, this inserts into an EXISTING trip (no new trip created).
 * This is critical when R drones are already at capacity — no new trip is added. */
int op_insert_into_trip(Solution *sol, Problem *p,
                        int truck_idx, int trip_idx, int ins_pos,
                        EvalResult *res) {
    if (truck_idx <= 0 || truck_idx >= sol->num_truck - 1) return 0;
    if (trip_idx  < 0  || trip_idx  >= sol->num_trips)     return 0;
    if (ins_pos   < 0  || ins_pos   > sol->drone_trips[trip_idx].num_customers) return 0;

    Solution *t = sol_copy(sol);
    int customer = t->truck_route[truck_idx];
    DroneTrip *trip = &t->drone_trips[trip_idx];

    /* insert customer at ins_pos inside the trip */
    for (int k = trip->num_customers; k > ins_pos; k--)
        trip->customers[k] = trip->customers[k - 1];
    trip->customers[ins_pos] = customer;
    trip->num_customers++;

    if (!trip_feasible(trip, p)) { sol_free(t); return 0; }

    /* remove customer from truck route */
    for (int k = truck_idx; k < t->num_truck - 1; k++)
        t->truck_route[k] = t->truck_route[k + 1];
    t->num_truck--;

    evaluate_solution(t, p, res);
    if (res->feasible) { memcpy(sol, t, sizeof(Solution)); sol_free(t); return 1; }
    sol_free(t); return 0;
}

/* --- Operator 7: Relocate customer from one drone trip to another --- */
int op_inter_trip_relocate(Solution *sol, Problem *p,
                           int from_trip, int from_pos,
                           int to_trip,   int to_pos,
                           EvalResult *res) {
    if (from_trip == to_trip) return 0;
    if (from_trip < 0 || from_trip >= sol->num_trips) return 0;
    if (to_trip   < 0 || to_trip   >= sol->num_trips) return 0;
    if (from_pos < 0 || from_pos >= sol->drone_trips[from_trip].num_customers) return 0;
    if (to_pos   < 0 || to_pos   >  sol->drone_trips[to_trip].num_customers)   return 0;

    Solution *t = sol_copy(sol);
    int customer = t->drone_trips[from_trip].customers[from_pos];

    /* remove from source trip */
    for (int k = from_pos; k < t->drone_trips[from_trip].num_customers - 1; k++)
        t->drone_trips[from_trip].customers[k] = t->drone_trips[from_trip].customers[k + 1];
    t->drone_trips[from_trip].num_customers--;

    /* if source trip is now empty, remove it and adjust to_trip index */
    int actual_to = to_trip;
    if (t->drone_trips[from_trip].num_customers == 0) {
        for (int k = from_trip; k < t->num_trips - 1; k++)
            t->drone_trips[k] = t->drone_trips[k + 1];
        t->num_trips--;
        if (to_trip > from_trip) actual_to--;
    } else {
        if (!trip_feasible(&t->drone_trips[from_trip], p)) { sol_free(t); return 0; }
    }

    if (actual_to < 0 || actual_to >= t->num_trips) { sol_free(t); return 0; }

    /* insert into destination trip */
    DroneTrip *dst = &t->drone_trips[actual_to];
    for (int k = dst->num_customers; k > to_pos; k--)
        dst->customers[k] = dst->customers[k - 1];
    dst->customers[to_pos] = customer;
    dst->num_customers++;

    if (!trip_feasible(dst, p)) { sol_free(t); return 0; }

    evaluate_solution(t, p, res);
    if (res->feasible) { memcpy(sol, t, sizeof(Solution)); sol_free(t); return 1; }
    sol_free(t); return 0;
}

/* --- Operator 8: Swap customers between two drone trips --- */
int op_inter_trip_swap(Solution *sol, Problem *p,
                       int t1, int p1, int t2, int p2,
                       EvalResult *res) {
    if (t1 == t2) return 0;
    if (t1 < 0 || t1 >= sol->num_trips) return 0;
    if (t2 < 0 || t2 >= sol->num_trips) return 0;
    if (p1 < 0 || p1 >= sol->drone_trips[t1].num_customers) return 0;
    if (p2 < 0 || p2 >= sol->drone_trips[t2].num_customers) return 0;

    Solution *cpy = sol_copy(sol);
    int tmp = cpy->drone_trips[t1].customers[p1];
    cpy->drone_trips[t1].customers[p1] = cpy->drone_trips[t2].customers[p2];
    cpy->drone_trips[t2].customers[p2] = tmp;

    if (!trip_feasible(&cpy->drone_trips[t1], p)) { sol_free(cpy); return 0; }
    if (!trip_feasible(&cpy->drone_trips[t2], p)) { sol_free(cpy); return 0; }

    evaluate_solution(cpy, p, res);
    if (res->feasible) { memcpy(sol, cpy, sizeof(Solution)); sol_free(cpy); return 1; }
    sol_free(cpy); return 0;
}

/* --- Operator 9: Eliminate a truck stop by converting it to a drone customer ---
 * Removes truck_route[truck_idx] from the truck route and creates a drone trip
 * [prev] -> {x} -> [next].  Any existing trip that used x as launch node is
 * re-routed to depart from prev; any trip that used x as retrieval is re-routed
 * to arrive at next.  Trip energy is revalidated after re-routing. */
int op_eliminate_stop(Solution *sol, Problem *p, int truck_idx, EvalResult *res) {
    if (truck_idx < 0 || truck_idx >= sol->num_truck) return 0;
    if (sol->num_trips >= MAX_DRONE_TRIPS) return 0;

    int x      = sol->truck_route[truck_idx];
    int prev   = (truck_idx > 0)                   ? sol->truck_route[truck_idx - 1] : 0;
    int next_s = (truck_idx < sol->num_truck - 1)  ? sol->truck_route[truck_idx + 1] : 0;

    if (prev == next_s) return 0; /* launch == retrieval is forbidden */

    Solution *t = sol_copy(sol);

    /* re-route existing trips whose launch or retrieval was x */
    for (int i = 0; i < t->num_trips; i++) {
        int changed = 0;
        if (t->drone_trips[i].launch_node    == x) { t->drone_trips[i].launch_node    = prev;   changed = 1; }
        if (t->drone_trips[i].retrieval_node == x) { t->drone_trips[i].retrieval_node = next_s; changed = 1; }
        if (changed) {
            /* re-validate: trip distance/energy changes because flight path changed */
            if (!trip_feasible(&t->drone_trips[i], p)) { sol_free(t); return 0; }
        }
    }

    /* create new trip prev -> x -> next_s */
    DroneTrip new_trip;
    memset(&new_trip, 0, sizeof(DroneTrip));
    new_trip.launch_node    = prev;
    new_trip.retrieval_node = next_s;
    new_trip.customers[0]   = x;
    new_trip.num_customers  = 1;
    if (!trip_feasible(&new_trip, p)) { sol_free(t); return 0; }

    /* remove x from truck route */
    for (int k = truck_idx; k < t->num_truck - 1; k++)
        t->truck_route[k] = t->truck_route[k + 1];
    t->num_truck--;

    t->drone_trips[t->num_trips++] = new_trip;

    evaluate_solution(t, p, res);
    if (res->feasible) { memcpy(sol, t, sizeof(Solution)); sol_free(t); return 1; }
    sol_free(t); return 0;
}

/* ========== FIX 7: Tabu List on Customer Arcs ========== */

void tabu_init(TabuList *tl, int tenure) {
    tl->size   = 0;
    tl->tenure = tenure;
}

int tabu_check(TabuList *tl, int from, int to, int iter) {
    for (int i = 0; i < tl->size; i++)
        if (tl->entries[i].from_cust == from
         && tl->entries[i].to_cust   == to
         && tl->entries[i].tabu_until > iter)
            return 1;
    return 0;
}

void tabu_add(TabuList *tl, int from, int to, int iter) {
    int max_size = MAX_CUSTOMERS * 10;
    if (tl->size >= max_size) {
        /* evict oldest */
        memmove(tl->entries, tl->entries + 1,
                (tl->size - 1) * sizeof(TabuEntry));
        tl->size--;
    }
    tl->entries[tl->size].from_cust  = from;
    tl->entries[tl->size].to_cust    = to;
    tl->entries[tl->size].tabu_until = iter + tl->tenure;
    tl->size++;
}

/* ========== FIX 6: Tabu Search with Paper Termination Criterion ========== */

void tabu_search(Solution *sol, Problem *p, int eps_ts) {
    TabuList tl;
    tabu_init(&tl, TABU_TENURE);

    Solution  *current = sol_copy(sol);
    Solution  *best    = sol_copy(sol);
    EvalResult cur_res, best_res, nb_res;

    evaluate_solution(current, p, &cur_res);
    evaluate_solution(best,    p, &best_res);

    int non_improving = 0;

    for (int iter = 0; non_improving < eps_ts; iter++) {
        g_iter_count++;

        Solution  *best_nb       = NULL;
        EvalResult best_nb_res;
        best_nb_res.makespan     = BIG_M;
        best_nb_res.feasible     = 0;
        int        tabu_from = -1, tabu_to = -1;

        /* --- explore truck swap moves --- */
        for (int i = 0; i < current->num_truck; i++) {
            for (int j = i + 1; j < current->num_truck; j++) {
                int ci = current->truck_route[i];
                int cj = current->truck_route[j];
                if (tabu_check(&tl, ci, cj, iter) &&
                    best_res.makespan < BIG_M) continue; /* aspiration skip */

                Solution *cand = sol_copy(current);
                if (op_truck_swap(cand, p, i, j, &nb_res)) {
                    if (nb_res.feasible &&
                        nb_res.makespan < best_nb_res.makespan - EPSILON) {
                        sol_free(best_nb);
                        best_nb     = cand;
                        best_nb_res = nb_res;
                        tabu_from = ci; tabu_to = cj;
                    } else { sol_free(cand); }
                } else { sol_free(cand); }
            }
        }

        /* --- explore truck relocate moves --- */
        for (int i = 0; i < current->num_truck; i++) {
            for (int j = 0; j <= current->num_truck; j++) {
                if (j == i || j == i + 1) continue;
                int ci = current->truck_route[i];
                if (tabu_check(&tl, ci, 0, iter) &&
                    best_res.makespan < BIG_M) continue;

                Solution *cand = sol_copy(current);
                if (op_truck_relocate(cand, p, i, j, &nb_res)) {
                    if (nb_res.feasible &&
                        nb_res.makespan < best_nb_res.makespan - EPSILON) {
                        sol_free(best_nb);
                        best_nb     = cand;
                        best_nb_res = nb_res;
                        tabu_from = ci; tabu_to = 0;
                    } else { sol_free(cand); }
                } else { sol_free(cand); }
            }
        }

        /* --- explore truck-to-drone moves --- */
        for (int i = 1; i < current->num_truck - 1; i++) {
            int ci = current->truck_route[i];
            if (tabu_check(&tl, ci, -1, iter) &&
                best_res.makespan < BIG_M) continue;

            Solution *cand = sol_copy(current);
            if (op_truck_to_drone(cand, p, i, &nb_res)) {
                if (nb_res.feasible &&
                    nb_res.makespan < best_nb_res.makespan - EPSILON) {
                    sol_free(best_nb);
                    best_nb     = cand;
                    best_nb_res = nb_res;
                    tabu_from = ci; tabu_to = -1;
                } else { sol_free(cand); }
            } else { sol_free(cand); }
        }

        /* --- explore drone-to-truck moves --- */
        for (int t = 0; t < current->num_trips; t++) {
            for (int ci = 0; ci < current->drone_trips[t].num_customers; ci++) {
                int cust = current->drone_trips[t].customers[ci];
                for (int ins = 0; ins <= current->num_truck; ins++) {
                    if (tabu_check(&tl, -1, cust, iter) &&
                        best_res.makespan < BIG_M) continue;

                    Solution *cand = sol_copy(current);
                    if (op_drone_to_truck(cand, p, t, ci, ins, &nb_res)) {
                        if (nb_res.feasible &&
                            nb_res.makespan < best_nb_res.makespan - EPSILON) {
                            sol_free(best_nb);
                            best_nb     = cand;
                            best_nb_res = nb_res;
                            tabu_from = -1; tabu_to = cust;
                        } else { sol_free(cand); }
                    } else { sol_free(cand); }
                }
            }
        }

        /* --- explore truck-drone swap moves --- */
        for (int ti = 0; ti < current->num_truck; ti++) {
            for (int t = 0; t < current->num_trips; t++) {
                for (int ci = 0;
                     ci < current->drone_trips[t].num_customers; ci++) {
                    int tc = current->truck_route[ti];
                    int dc = current->drone_trips[t].customers[ci];
                    if (tabu_check(&tl, tc, dc, iter) &&
                        best_res.makespan < BIG_M) continue;

                    Solution *cand = sol_copy(current);
                    if (op_truck_drone_swap(cand, p, ti, t, ci, &nb_res)) {
                        if (nb_res.feasible &&
                            nb_res.makespan < best_nb_res.makespan - EPSILON) {
                            sol_free(best_nb);
                            best_nb     = cand;
                            best_nb_res = nb_res;
                            tabu_from = tc; tabu_to = dc;
                        } else { sol_free(cand); }
                    } else { sol_free(cand); }
                }
            }
        }

        /* --- explore insert-into-existing-trip moves (Op 6) --- */
        for (int ti = 1; ti < current->num_truck - 1; ti++) {
            int ci = current->truck_route[ti];
            if (tabu_check(&tl, ci, -2, iter) &&
                best_res.makespan < BIG_M) continue;
            for (int trip_idx = 0; trip_idx < current->num_trips; trip_idx++) {
                for (int ins = 0;
                     ins <= current->drone_trips[trip_idx].num_customers; ins++) {
                    Solution *cand = sol_copy(current);
                    if (op_insert_into_trip(cand, p, ti, trip_idx, ins, &nb_res)) {
                        if (nb_res.feasible &&
                            nb_res.makespan < best_nb_res.makespan - EPSILON) {
                            sol_free(best_nb);
                            best_nb     = cand;
                            best_nb_res = nb_res;
                            tabu_from = ci; tabu_to = -2;
                        } else { sol_free(cand); }
                    } else { sol_free(cand); }
                }
            }
        }

        /* --- explore inter-trip relocate moves (Op 7) --- */
        for (int ft = 0; ft < current->num_trips; ft++) {
            for (int fp = 0; fp < current->drone_trips[ft].num_customers; fp++) {
                int cust = current->drone_trips[ft].customers[fp];
                if (tabu_check(&tl, -2, cust, iter) &&
                    best_res.makespan < BIG_M) continue;
                for (int tt = 0; tt < current->num_trips; tt++) {
                    if (tt == ft) continue;
                    for (int tp = 0;
                         tp <= current->drone_trips[tt].num_customers; tp++) {
                        Solution *cand = sol_copy(current);
                        if (op_inter_trip_relocate(cand, p, ft, fp, tt, tp,
                                                   &nb_res)) {
                            if (nb_res.feasible &&
                                nb_res.makespan < best_nb_res.makespan - EPSILON) {
                                sol_free(best_nb);
                                best_nb     = cand;
                                best_nb_res = nb_res;
                                tabu_from = -2; tabu_to = cust;
                            } else { sol_free(cand); }
                        } else { sol_free(cand); }
                    }
                }
            }
        }

        /* --- explore inter-trip swap moves (Op 8) --- */
        for (int it1 = 0; it1 < current->num_trips; it1++) {
            for (int ip1 = 0; ip1 < current->drone_trips[it1].num_customers; ip1++) {
                int ic1 = current->drone_trips[it1].customers[ip1];
                for (int it2 = it1 + 1; it2 < current->num_trips; it2++) {
                    for (int ip2 = 0;
                         ip2 < current->drone_trips[it2].num_customers; ip2++) {
                        int ic2 = current->drone_trips[it2].customers[ip2];
                        if (tabu_check(&tl, ic1, ic2, iter) &&
                            best_res.makespan < BIG_M) continue;
                        Solution *cand = sol_copy(current);
                        if (op_inter_trip_swap(cand, p, it1, ip1, it2, ip2,
                                               &nb_res)) {
                            if (nb_res.feasible &&
                                nb_res.makespan < best_nb_res.makespan - EPSILON) {
                                sol_free(best_nb);
                                best_nb     = cand;
                                best_nb_res = nb_res;
                                tabu_from = ic1; tabu_to = ic2;
                            } else { sol_free(cand); }
                        } else { sol_free(cand); }
                    }
                }
            }
        }

        /* --- explore eliminate-stop moves (Op 9) --- */
        for (int ti = 0; ti < current->num_truck; ti++) {
            int ci = current->truck_route[ti];
            if (tabu_check(&tl, ci, -3, iter) &&
                best_res.makespan < BIG_M) continue;
            Solution *cand = sol_copy(current);
            if (op_eliminate_stop(cand, p, ti, &nb_res)) {
                if (nb_res.feasible &&
                    nb_res.makespan < best_nb_res.makespan - EPSILON) {
                    sol_free(best_nb);
                    best_nb     = cand;
                    best_nb_res = nb_res;
                    tabu_from = ci; tabu_to = -3;
                } else { sol_free(cand); }
            } else { sol_free(cand); }
        }

        if (best_nb == NULL) { non_improving++; continue; }

        /* update tabu list */
        if (tabu_from >= 0 || tabu_to >= 0)
            tabu_add(&tl, tabu_from, tabu_to, iter);

        /* update best */
        if (best_nb_res.makespan < best_res.makespan - EPSILON) {
            memcpy(best, best_nb, sizeof(Solution));
            best_res      = best_nb_res;
            non_improving = 0;
        } else {
            non_improving++;
        }

        memcpy(current, best_nb, sizeof(Solution));
        cur_res = best_nb_res;
        sol_free(best_nb);
    }

    memcpy(sol, best, sizeof(Solution));
    sol_free(current);
    sol_free(best);
}

/* ========== Multi-Start Tabu Search (paper Algorithm 1) ========== */

void msts(Solution *sol, Problem *p, int omega_override) {
    Solution  *best_sol = sol_create();
    EvalResult best_res;
    best_res.makespan = BIG_M;
    best_res.feasible = 0;

    int ccni   = 0;              /* consecutive non-improving counter */
    int eps_ts = RHO_LB;        /* dynamic search strength */
    int omega  = (omega_override > 0) ? omega_override
                                      : OMEGA_MSTS * p->num_customers; /* paper: 300*n */

    printf("Starting MSTS  (omega=%d, rho_LB=%d, tabu=%d)\n",
           omega, RHO_LB, TABU_TENURE);

    for (int start = 0; ccni < omega; start++) {
        /* build new initial solution or restart from best with perturbation */
        Solution *current = sol_create();
        if (start == 0 || best_res.makespan >= BIG_M || (rand() % 3 == 0)) {
            initial_solution(current, p);
        } else {
            /* copy best and apply double-bridge to diversify search */
            memcpy(current, best_sol, sizeof(Solution));
            if (best_sol->num_truck >= 4)
                perturb_double_bridge(current, p);
            else
                perturb_reassign(current, p);
        }

        EvalResult init_res;
        evaluate_solution(current, p, &init_res);
        /* if perturbation produced an infeasible solution, fall back to fresh */
        if (!init_res.feasible) {
            sol_free(current);
            current = sol_create();
            initial_solution(current, p);
            evaluate_solution(current, p, &init_res);
        }
        printf("  Start %3d | init=%.2f | eps_ts=%d ",
               start + 1, init_res.makespan, eps_ts);
        fflush(stdout);

        /* run tabu search */
        tabu_search(current, p, eps_ts);

        /* 2-opt post-process drone trips */
        post_process_solution(current, p);

        EvalResult cur_res;
        evaluate_solution(current, p, &cur_res);
        printf("| final=%.2f", cur_res.makespan);

        if (cur_res.feasible &&
            cur_res.makespan < best_res.makespan - EPSILON) {
            memcpy(best_sol, current, sizeof(Solution));
            best_res = cur_res;
            ccni     = 0;
            eps_ts   = RHO_LB;
            printf("  *** NEW BEST ***");
        } else {
            ccni++;
            /* increase search strength when stuck, capped at 10×RHO_LB */
            eps_ts = (ccni > RHO_LB) ? ccni : RHO_LB;
            if (eps_ts > 10 * RHO_LB) eps_ts = 10 * RHO_LB;
        }
        printf("\n");
        sol_free(current);
    }

    memcpy(sol, best_sol, sizeof(Solution));
    sol_free(best_sol);

    printf("MSTS finished. Total TS iterations: %d\n\n", g_iter_count);
}

/* ========== Input: Solomon Format ========== */

Problem* read_solomon(const char *fname, int max_customers,
                      int num_drones, char profile) {
    FILE *f = fopen(fname, "r");
    if (!f) { printf("Cannot open %s\n", fname); return NULL; }

    char line[256];
    /* skip to VEHICLE section */
    while (fgets(line, sizeof(line), f))
        if (strstr(line, "VEHICLE")) break;
    fgets(line, sizeof(line), f); /* header */
    fgets(line, sizeof(line), f); /* blank */
    int nv; double vc;
    fscanf(f, "%d %lf", &nv, &vc);

    /* skip to CUSTOMER section */
    while (fgets(line, sizeof(line), f))
        if (strstr(line, "CUSTOMER")) break;
    fgets(line, sizeof(line), f); /* header */

    double xs[MAX_CUSTOMERS+1], ys[MAX_CUSTOMERS+1];
    double dem[MAX_CUSTOMERS+1], rt[MAX_CUSTOMERS+1];
    double dt[MAX_CUSTOMERS+1], st[MAX_CUSTOMERS+1];
    int n = 0;

    while (fgets(line, sizeof(line), f) && n <= max_customers) {
        int id; double x,y,d,r,du,s;
        if (sscanf(line,"%d %lf %lf %lf %lf %lf %lf",
                   &id,&x,&y,&d,&r,&du,&s) == 7) {
            if (id == 0) {
                xs[0]=x; ys[0]=y; dem[0]=d; rt[0]=r; dt[0]=du; st[0]=s;
            } else if (id <= max_customers) {
                xs[id]=x; ys[id]=y; dem[id]=d; rt[id]=r; dt[id]=du; st[id]=s;
                if (id > n) n = id;
            }
        }
    }
    fclose(f);

    /* paper sets service time of C101 to 10 */
    /* detect C101 by checking service times are 90 → change to 10 */
    int is_c101 = (st[1] > 89.0 && st[1] < 91.0);
    if (is_c101)
        for (int i = 1; i <= n; i++) st[i] = 10.0;

    printf("Loaded %s: %d customers (using first %d)\n",
           fname, n, max_customers);

    Problem *p = problem_create(max_customers, num_drones);
    set_drone_profile(p, profile);

    for (int i = 0; i <= max_customers; i++) {
        p->nodes[i].id           = i;
        p->nodes[i].x            = xs[i];
        p->nodes[i].y            = ys[i];
        p->nodes[i].demand       = dem[i];
        p->nodes[i].service_time = st[i];
        p->nodes[i].ready_time   = rt[i];
        p->nodes[i].due_time     = dt[i];
    }

    problem_compute_matrices(p);
    return p;
}

/* ========== Output ========== */

void print_solution(const Solution *sol, const EvalResult *res) {
    printf("\n========================================\n");
    printf("         SOLUTION SUMMARY\n");
    printf("========================================\n");
    printf("Feasible  : %s\n", res->feasible ? "YES" : "NO");
    printf("Makespan  : %.4f\n", res->makespan);
    printf("Drone trips: %d\n", sol->num_trips);
    printf("Truck stops: %d\n", sol->num_truck);
    printf("Total iters: %d\n", g_iter_count);

    printf("\nTruck route: 0");
    for (int i = 0; i < sol->num_truck; i++)
        printf(" -> %d", sol->truck_route[i]);
    printf(" -> 0\n");

    for (int t = 0; t < sol->num_trips; t++) {
        const DroneTrip *tr = &sol->drone_trips[t];
        printf("Drone trip %d: [%d] ->", t+1, tr->launch_node);
        for (int i = 0; i < tr->num_customers; i++)
            printf(" %d", tr->customers[i]);
        printf(" -> [%d]  dur=%.2f  energy=%.2f\n",
               tr->retrieval_node, tr->duration, tr->energy);
    }
    printf("========================================\n");
}

/* ========== Main ========== */

int main(int argc, char *argv[]) {
    srand((unsigned int)time(NULL));

    if (argc < 5) {
        printf("Usage: %s <solomon_file> <num_drones> "
               "<profile L|M|H> <num_customers> [omega_override]\n", argv[0]);
        printf("Example: %s RC101.txt 4 M 25\n", argv[0]);
        printf("  omega_override: override OMEGA_MSTS*n (default=%d*n); "
               "use 500 for quick test\n", OMEGA_MSTS);
        return 1;
    }

    const char *fname    = argv[1];
    int         R        = atoi(argv[2]);
    char        profile  = argv[3][0];
    int         n        = atoi(argv[4]);
    int         g_omega  = (argc >= 6) ? atoi(argv[5]) : 0; /* 0 = use paper default */

    if (R < 1 || R > MAX_DRONES) { printf("num_drones must be 1–4\n"); return 1; }
    if (n < 1 || n > MAX_CUSTOMERS) { printf("num_customers out of range\n"); return 1; }
    if (profile != 'L' && profile != 'M' && profile != 'H') {
        printf("profile must be L, M, or H\n"); return 1;
    }

    g_prob = read_solomon(fname, n, R, profile);
    if (!g_prob) return 1;

    printf("\n========================================\n");
    printf("  MTSP-MD SOLVER  —  Fixed Version\n");
    printf("========================================\n");
    printf("Instance  : %s\n", fname);
    printf("Customers : %d\n", n);
    printf("Drones    : %d\n", R);
    printf("Payload Q : %.1f\n", g_prob->max_payload);
    printf("Battery θ : %.1f\n", g_prob->battery_capacity);
    printf("Drone spd : %.1f\n", g_prob->drone_speed);
    printf("========================================\n\n");

    Solution *sol = sol_create();
    initial_solution(sol, g_prob);

    EvalResult init_res;
    evaluate_solution(sol, g_prob, &init_res);
    printf("Initial makespan: %.4f  (feasible: %s)\n\n",
           init_res.makespan, init_res.feasible ? "YES" : "NO");

    msts(sol, g_prob, g_omega);

    EvalResult final_res;
    evaluate_solution(sol, g_prob, &final_res);
    print_solution(sol, &final_res);

    printf("\nFinal makespan : %.4f\n", final_res.makespan);
    printf("Feasible       : %s\n\n", final_res.feasible ? "YES" : "NO");

    sol_free(sol);
    problem_free(g_prob);
    return 0;
}
