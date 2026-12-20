#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
#include <random>
#include <string>
#include <vector>

using namespace std;

struct Edge {
    int to;
    double w;
};

struct FlatEdge {
    int from, to;
    double w;
};

struct Graph {
    int V = 0;
    vector<vector<Edge>> adj;   // список смежности (для A*)
    vector<FlatEdge> edges;     // список рёбер (для Беллмана — Форда)
    vector<double> x, y;        // координаты вершин (для эвристики)

    explicit Graph(int n = 0) : V(n), adj(n), x(n, 0.0), y(n, 0.0) {}

    void addEdge(int u, int v, double w) {
        adj[u].push_back({v, w});
        edges.push_back({u, v, w});
    }
};

struct Result {
    bool found = false;
    bool negCycle = false;
    double dist = 0.0;
    long long visited = 0;
    long long relaxed = 0;
    double timeMs = 0.0;
    double memKb = 0.0;
};

// Предварительно выделенные буферы для изоляции замеров от выделения памяти
struct Workspace {
    vector<double> dist;
    vector<int> parent;
    vector<char> closed;

    void prepare(int n) {
        const double INF = numeric_limits<double>::infinity();
        dist.assign(n, INF);
        parent.assign(n, -1);
        closed.assign(n, 0);
    }
};

// Эвристика: 0 = нулевая (Дейкстра), 1 = манхэттенская, 2 = евклидова
inline double heuristic(const Graph& g, int u, int goal, int mode) {
    if (mode == 0) return 0.0;
    double dx = abs(g.x[u] - g.x[goal]);
    double dy = abs(g.y[u] - g.y[goal]);
    if (mode == 1) return dx + dy;
    return sqrt(dx * dx + dy * dy);
}

// Алгоритм A* (изолированный замер рабочей логики)
Result runAStar(const Graph& g, int start, int goal, int hMode, Workspace& ws) {
    ws.prepare(g.V);
    using P = pair<double, int>;
    priority_queue<P, vector<P>, greater<P>> pq;
    Result res;
    size_t maxQ = 1;

    ws.dist[start] = 0.0;
    pq.push({heuristic(g, start, goal, hMode), start});

    auto t0 = chrono::high_resolution_clock::now();

    while (!pq.empty()) {
        if (pq.size() > maxQ) maxQ = pq.size();
        auto [f, u] = pq.top();
        pq.pop();

        if (ws.closed[u]) continue;
        ws.closed[u] = 1;
        res.visited++;

        if (u == goal) {
            res.found = true;
            res.dist = ws.dist[goal];
            break;
        }

        for (const Edge& e : g.adj[u]) {
            double nd = ws.dist[u] + e.w;
            if (nd < ws.dist[e.to]) {
                ws.dist[e.to] = nd;
                ws.parent[e.to] = u;
                res.relaxed++;
                pq.push({nd + heuristic(g, e.to, goal, hMode), e.to});
            }
        }
    }

    auto t1 = chrono::high_resolution_clock::now();
    res.timeMs = chrono::duration<double, milli>(t1 - t0).count();
    res.memKb = (g.V * (sizeof(double) + sizeof(int) + sizeof(char)) + maxQ * sizeof(P)) / 1024.0;
    return res;
}

// Алгоритм Беллмана — Форда (earlyExit = true включает ранний выход)
Result runBellmanFord(const Graph& g, int start, int goal, bool earlyExit, Workspace& ws) {
    ws.prepare(g.V);
    const double INF = numeric_limits<double>::infinity();
    ws.dist[start] = 0.0;
    Result res;

    auto t0 = chrono::high_resolution_clock::now();

    for (int i = 0; i < g.V - 1; ++i) {
        bool changed = false;
        for (const FlatEdge& e : g.edges) {
            if (ws.dist[e.from] != INF && ws.dist[e.from] + e.w < ws.dist[e.to]) {
                ws.dist[e.to] = ws.dist[e.from] + e.w;
                ws.parent[e.to] = e.from;
                res.relaxed++;
                changed = true;
            }
        }
        res.visited = i + 1;
        if (earlyExit && !changed) break;
    }

    // Проверка на достижимый отрицательный цикл
    for (const FlatEdge& e : g.edges) {
        if (ws.dist[e.from] != INF && ws.dist[e.from] + e.w < ws.dist[e.to]) {
            res.negCycle = true;
            break;
        }
    }

    auto t1 = chrono::high_resolution_clock::now();

    if (!res.negCycle && ws.dist[goal] != INF) {
        res.found = true;
        res.dist = ws.dist[goal];
    }

    res.timeMs = chrono::duration<double, milli>(t1 - t0).count();
    res.memKb = (g.V * (sizeof(double) + sizeof(int))) / 1024.0;
    return res;
}

// Генератор 2D-сетки (4-связный граф с препятствиями)
Graph makeGrid(int side, double obstacleProb, unsigned seed, int& start, int& goal) {
    mt19937 rng(seed);
    uniform_real_distribution<double> pr(0.0, 1.0);
    uniform_real_distribution<double> wt(1.0, 1.15);

    int n = side * side;
    auto id = [side](int r, int c) { return r * side + c; };
    start = id(side / 6, side / 6);
    goal = id(side - 1 - side / 6, side - 1 - side / 6);

    vector<char> wall(n, 0);
    const int dr[4] = {-1, 1, 0, 0};
    const int dc[4] = {0, 0, -1, 1};

    for (int tries = 0; tries < 50; ++tries) {
        fill(wall.begin(), wall.end(), 0);
        for (int i = 0; i < n; ++i)
            if (i != start && i != goal && pr(rng) < obstacleProb) wall[i] = 1;

        vector<char> vis(n, 0);
        queue<int> q;
        q.push(start);
        vis[start] = 1;
        while (!q.empty()) {
            int u = q.front();
            q.pop();
            if (u == goal) break;
            int r = u / side, c = u % side;
            for (int d = 0; d < 4; ++d) {
                int nr = r + dr[d], nc = c + dc[d];
                if (nr >= 0 && nr < side && nc >= 0 && nc < side) {
                    int v = id(nr, nc);
                    if (!wall[v] && !vis[v]) {
                        vis[v] = 1;
                        q.push(v);
                    }
                }
            }
        }
        if (vis[goal]) break;
    }

    Graph g(n);
    for (int r = 0; r < side; ++r) {
        for (int c = 0; c < side; ++c) {
            int u = id(r, c);
            g.x[u] = c;
            g.y[u] = r;
            if (wall[u]) continue;
            for (int d = 0; d < 4; ++d) {
                int nr = r + dr[d], nc = c + dc[d];
                if (nr >= 0 && nr < side && nc >= 0 && nc < side) {
                    int v = id(nr, nc);
                    if (!wall[v]) g.addEdge(u, v, wt(rng));
                }
            }
        }
    }
    shuffle(g.edges.begin(), g.edges.end(), mt19937(seed + 999));
    return g;
}

// Генератор случайного геометрического графа (k ближайших соседей)
Graph makeGeometric(int n, int k, unsigned seed, int& start, int& goal) {
    mt19937 rng(seed);
    uniform_real_distribution<double> coord(0.0, 1000.0);
    uniform_real_distribution<double> coef(1.0, 1.20);

    Graph g(n);
    for (int i = 0; i < n; ++i) {
        g.x[i] = coord(rng);
        g.y[i] = coord(rng);
    }

    double bestS = 1e18, bestG = 1e18;
    for (int i = 0; i < n; ++i) {
        double ds = g.x[i] * g.x[i] + g.y[i] * g.y[i];
        double dg = (1000 - g.x[i]) * (1000 - g.x[i]) + (1000 - g.y[i]) * (1000 - g.y[i]);
        if (ds < bestS) { bestS = ds; start = i; }
        if (dg < bestG) { bestG = dg; goal = i; }
    }

    vector<pair<double, int>> dlist;
    dlist.reserve(n);
    for (int i = 0; i < n; ++i) {
        dlist.clear();
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            double dx = g.x[i] - g.x[j], dy = g.y[i] - g.y[j];
            dlist.push_back({sqrt(dx * dx + dy * dy), j});
        }
        nth_element(dlist.begin(), dlist.begin() + k, dlist.end());
        for (int t = 0; t < k; ++t)
            g.addEdge(i, dlist[t].second, dlist[t].first * coef(rng));
    }
    shuffle(g.edges.begin(), g.edges.end(), mt19937(seed + 777));
    return g;
}

int main() {
    filesystem::create_directories("results");
    cout << fixed << setprecision(4);

    const int SAMPLES = 100; // 100 уникальных случайных графов на каждый размер
    Workspace ws;

    // 1. Сеточные графы (100 уникальных графов на каждый размер)
    {
        ofstream out("results/exp1_grid.csv");
        out << "side,V,E_avg,astar_ms,bf_std_ms,bf_early_ms,astar_visited,astar_relaxed,bf_std_relaxed,bf_early_relaxed,astar_mem_kb,bf_mem_kb,speedup_std,speedup_early,dist_match\n";
        for (int side : {15, 25, 35, 50, 70, 100}) {
            double sumE = 0, sumA = 0, sumBStd = 0, sumBEar = 0;
            double sumAVis = 0, sumARel = 0, sumBStdRel = 0, sumBEarRel = 0;
            double sumAMem = 0, sumBMem = 0;
            int allMatch = 1;

            for (int sIdx = 0; sIdx < SAMPLES; ++sIdx) {
                int s = 0, t = 0;
                Graph g = makeGrid(side, 0.20, static_cast<unsigned>(side * 10000 + sIdx + 1), s, t);
                sumE += static_cast<double>(g.edges.size());

                // Последовательное тестирование обоих алгоритмов на одном и том же графе
                auto a = runAStar(g, s, t, 1, ws);
                auto bEar = runBellmanFord(g, s, t, true, ws);
                auto bStd = runBellmanFord(g, s, t, false, ws);

                sumA += a.timeMs;
                sumBEar += bEar.timeMs;
                sumBStd += bStd.timeMs;
                sumAVis += a.visited;
                sumARel += a.relaxed;
                sumBStdRel += bStd.relaxed;
                sumBEarRel += bEar.relaxed;
                sumAMem += a.memKb;
                sumBMem += bStd.memKb;
                if (abs(a.dist - bStd.dist) > 1e-6 || abs(a.dist - bEar.dist) > 1e-6) allMatch = 0;
            }

            double avgA = sumA / SAMPLES;
            double avgBStd = sumBStd / SAMPLES;
            double avgBEar = sumBEar / SAMPLES;
            double spStd = avgBStd / max(avgA, 1e-6);
            double spEar = avgBEar / max(avgA, 1e-6);

            out << side << "," << (side * side) << "," << (sumE / SAMPLES) << ","
                << avgA << "," << avgBStd << "," << avgBEar << ","
                << (sumAVis / SAMPLES) << "," << (sumARel / SAMPLES) << ","
                << (sumBStdRel / SAMPLES) << "," << (sumBEarRel / SAMPLES) << ","
                << (sumAMem / SAMPLES) << "," << (sumBMem / SAMPLES) << ","
                << spStd << "," << spEar << "," << allMatch << "\n";

            cout << "Grid " << side << "x" << side << " (100 graphs): A*=" << avgA
                 << " ms, BF_std=" << avgBStd << " ms (" << spStd << "x), BF_early="
                 << avgBEar << " ms, match=" << allMatch << "\n";
        }
    }

    // 2. Плотность геометрического графа (V = 1000, 100 уникальных графов на каждое k)
    {
        ofstream out("results/exp2_density.csv");
        out << "V,k,E,astar_ms,bf_std_ms,bf_early_ms,astar_visited,astar_relaxed,bf_std_relaxed,speedup_std,speedup_early,dist_match\n";
        for (int k : {4, 8, 16, 32, 64}) {
            double sumA = 0, sumBStd = 0, sumBEar = 0;
            double sumAVis = 0, sumARel = 0, sumBStdRel = 0;
            int allMatch = 1;

            for (int sIdx = 0; sIdx < SAMPLES; ++sIdx) {
                int s = 0, t = 0;
                Graph g = makeGeometric(1000, k, static_cast<unsigned>(k * 10000 + sIdx + 1), s, t);

                auto a = runAStar(g, s, t, 2, ws);
                auto bEar = runBellmanFord(g, s, t, true, ws);
                auto bStd = runBellmanFord(g, s, t, false, ws);

                sumA += a.timeMs;
                sumBEar += bEar.timeMs;
                sumBStd += bStd.timeMs;
                sumAVis += a.visited;
                sumARel += a.relaxed;
                sumBStdRel += bStd.relaxed;
                if (abs(a.dist - bStd.dist) > 1e-6) allMatch = 0;
            }

            double avgA = sumA / SAMPLES;
            double avgBStd = sumBStd / SAMPLES;
            double avgBEar = sumBEar / SAMPLES;
            double spStd = avgBStd / max(avgA, 1e-6);
            double spEar = avgBEar / max(avgA, 1e-6);

            out << 1000 << "," << k << "," << (1000 * k) << ","
                << avgA << "," << avgBStd << "," << avgBEar << ","
                << (sumAVis / SAMPLES) << "," << (sumARel / SAMPLES) << ","
                << (sumBStdRel / SAMPLES) << "," << spStd << "," << spEar << "," << allMatch << "\n";

            cout << "Geom V=1000 k=" << k << " (100 graphs): A*=" << avgA
                 << " ms, BF_std=" << avgBStd << " ms (" << spStd << "x), match=" << allMatch << "\n";
        }
    }

    // 3. Влияние эвристики (сетка 80x80, 100 уникальных графов)
    {
        ofstream out("results/exp3_heuristic.csv");
        out << "method,time_ms,visited,relaxed,memory_kb\n";
        double tMan = 0, tEuc = 0, tDij = 0, tBEar = 0, tBStd = 0;
        double vMan = 0, vEuc = 0, vDij = 0, vBEar = 0, vBStd = 0;
        double rMan = 0, rEuc = 0, rDij = 0, rBEar = 0, rBStd = 0;
        double mMan = 0, mEuc = 0, mDij = 0, mBEar = 0, mBStd = 0;

        for (int sIdx = 0; sIdx < SAMPLES; ++sIdx) {
            int s = 0, t = 0;
            Graph g = makeGrid(80, 0.20, static_cast<unsigned>(800000 + sIdx + 1), s, t);

            auto r1 = runAStar(g, s, t, 1, ws);
            auto r2 = runAStar(g, s, t, 2, ws);
            auto r3 = runAStar(g, s, t, 0, ws);
            auto r4 = runBellmanFord(g, s, t, true, ws);
            auto r5 = runBellmanFord(g, s, t, false, ws);

            tMan += r1.timeMs; vMan += r1.visited; rMan += r1.relaxed; mMan += r1.memKb;
            tEuc += r2.timeMs; vEuc += r2.visited; rEuc += r2.relaxed; mEuc += r2.memKb;
            tDij += r3.timeMs; vDij += r3.visited; rDij += r3.relaxed; mDij += r3.memKb;
            tBEar += r4.timeMs; vBEar += r4.visited; rBEar += r4.relaxed; mBEar += r4.memKb;
            tBStd += r5.timeMs; vBStd += r5.visited; rBStd += r5.relaxed; mBStd += r5.memKb;
        }

        auto writeRow = [&](const string& name, double tm, double vis, double rel, double mem) {
            out << name << "," << (tm / SAMPLES) << "," << (vis / SAMPLES) << ","
                << (rel / SAMPLES) << "," << (mem / SAMPLES) << "\n";
            cout << name << " (100 graphs): " << (tm / SAMPLES) << " ms, visited=" << (vis / SAMPLES) << "\n";
        };
        writeRow("A* (Manhattan)", tMan, vMan, rMan, mMan);
        writeRow("A* (Euclidean)", tEuc, vEuc, rEuc, mEuc);
        writeRow("A* (h=0 / Dijkstra)", tDij, vDij, rDij, mDij);
        writeRow("Bellman-Ford (early)", tBEar, vBEar, rBEar, mBEar);
        writeRow("Bellman-Ford (std)", tBStd, vBStd, rBStd, mBStd);
    }

    // 4. Отрицательные веса и отрицательный цикл
    {
        ofstream out("results/exp4_negative.csv");
        out << "case,astar_dist,bf_dist,bf_neg_cycle,optimal\n";

        Graph g1(6);
        g1.addEdge(0, 1, 6); g1.addEdge(0, 2, 3); g1.addEdge(1, 3, 4);
        g1.addEdge(2, 4, 5); g1.addEdge(2, 5, 2); g1.addEdge(3, 4, -8); g1.addEdge(4, 5, 1);
        auto a1 = runAStar(g1, 0, 5, 0, ws);
        auto b1 = runBellmanFord(g1, 0, 5, false, ws);
        out << "negative_edge," << a1.dist << "," << b1.dist << "," << b1.negCycle << ",3\n";
        cout << "Neg weight (opt=3): A*=" << a1.dist << ", BF=" << b1.dist << "\n";

        Graph g2(5);
        g2.addEdge(0, 1, 2); g2.addEdge(1, 2, 3); g2.addEdge(2, 3, -6);
        g2.addEdge(3, 1, 1); g2.addEdge(3, 4, 4);
        auto a2 = runAStar(g2, 0, 4, 0, ws);
        auto b2 = runBellmanFord(g2, 0, 4, false, ws);
        out << "negative_cycle," << a2.dist << ",NA," << b2.negCycle << ",NO_SOLUTION\n";
        cout << "Neg cycle: BF detected=" << b2.negCycle << ", A*=" << a2.dist << "\n";
    }

    return 0;
}
