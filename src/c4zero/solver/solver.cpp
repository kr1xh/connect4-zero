// Exact Connect Four solver: negamax with alpha-beta over bitboards.
//
// The method follows Pascal Pons' blog series "Solving Connect 4: how to build a perfect AI"
// (http://blog.gamesolver.org): center-first move order, a transposition table, null-window
// iterative search, pruning of moves that lose at once, and ordering moves by the number of
// winning cells they create. This file is a separate implementation of that design.
//
// Board layout matches c4zero.game: 7 bits per column, bottom cell first, top bit an empty
// sentinel. `current` holds the stones of the side to move, `mask` holds every stone.
// Score: a win with the player's k-th stone is worth 22 - k, a loss the negation, a draw 0.

#include <cstdint>
#include <vector>

#ifdef _WIN32
#define C4_API extern "C" __declspec(dllexport)
#else
#define C4_API extern "C"
#endif

namespace {

constexpr int WIDTH = 7;
constexpr int HEIGHT = 6;
constexpr int H1 = HEIGHT + 1;
constexpr int CELLS = WIDTH * HEIGHT;
constexpr int MIN_SCORE = -CELLS / 2 + 3;
constexpr int MAX_SCORE = (CELLS + 1) / 2 - 3;
constexpr int ILLEGAL = -1000;

constexpr uint64_t bottom_row() {
    uint64_t b = 0;
    for (int c = 0; c < WIDTH; ++c) b |= uint64_t(1) << (c * H1);
    return b;
}
constexpr uint64_t BOTTOM = bottom_row();
constexpr uint64_t BOARD = BOTTOM * ((uint64_t(1) << HEIGHT) - 1);

constexpr uint64_t top_cell(int col) { return uint64_t(1) << (HEIGHT - 1 + col * H1); }
constexpr uint64_t column(int col) { return ((uint64_t(1) << HEIGHT) - 1) << (col * H1); }

constexpr int ORDER[WIDTH] = {3, 2, 4, 1, 5, 0, 6};

// Empty cells that would complete four in a row for `stones`.
uint64_t winning_cells(uint64_t stones, uint64_t mask) {
    uint64_t r = (stones << 1) & (stones << 2) & (stones << 3);  // vertical: only upward
    for (int s : {H1, H1 - 1, H1 + 1}) {  // horizontal and both diagonals
        uint64_t p = (stones << s) & (stones << 2 * s);
        r |= p & (stones << 3 * s);
        r |= p & (stones >> s);
        p = (stones >> s) & (stones >> 2 * s);
        r |= p & (stones << s);
        r |= p & (stones >> 3 * s);
    }
    return r & (BOARD ^ mask);
}

int popcount(uint64_t x) {
    int n = 0;
    for (; x; x &= x - 1) ++n;
    return n;
}

struct Pos {
    uint64_t current, mask;
    int moves;

    uint64_t playable() const { return (mask + BOTTOM) & BOARD; }
    bool can_win_next() const { return winning_cells(current, mask) & playable(); }
    void play(uint64_t move) {
        current ^= mask;
        mask |= move;
        ++moves;
    }
    uint64_t key() const { return current + mask; }

    // Playable cells that do not hand the opponent an immediate win. Assumes the side to
    // move cannot win at once.
    uint64_t non_losing_moves() const {
        uint64_t possible = playable();
        uint64_t threats = winning_cells(current ^ mask, mask);
        uint64_t forced = possible & threats;
        if (forced) {
            if (forced & (forced - 1)) return 0;  // two threats to block: lost
            possible = forced;
        }
        return possible & ~(threats >> 1);  // never play directly under an opponent threat
    }

    int move_rank(uint64_t move) const { return popcount(winning_cells(current | move, mask)); }
};

// 2^22 + 15 is prime, so keys spread over every slot. Each entry packs the 49-bit key above
// an 8-bit bound; zero means empty, which no stored bound can produce.
constexpr uint64_t TT_SIZE = (uint64_t(1) << 22) + 15;
std::vector<uint64_t> table;
unsigned long long nodes = 0;

void tt_put(uint64_t key, int value) {
    if (table.empty()) table.assign(TT_SIZE, 0);
    table[key % TT_SIZE] = (key << 8) | uint64_t(value);
}

int tt_get(uint64_t key) {
    if (table.empty()) return 0;
    uint64_t e = table[key % TT_SIZE];
    return (e >> 8) == key ? int(e & 0xFF) : 0;
}

// Upper bounds are stored as 1..37, lower bounds as 38..74.
constexpr int UPPER_OFFSET = 1 - MIN_SCORE;
constexpr int LOWER_OFFSET = MAX_SCORE - 2 * MIN_SCORE + 2;

// Requires: the game is not over and the side to move cannot win at once.
int negamax(const Pos& p, int alpha, int beta) {
    ++nodes;
    uint64_t next = p.non_losing_moves();
    if (!next) return -(CELLS - p.moves) / 2;
    if (p.moves >= CELLS - 2) return 0;

    int lo = -(CELLS - 2 - p.moves) / 2;  // the opponent cannot win on their next stone
    if (alpha < lo) {
        alpha = lo;
        if (alpha >= beta) return alpha;
    }
    int hi = (CELLS - 1 - p.moves) / 2;  // we cannot win on this stone
    if (int v = tt_get(p.key())) {
        if (v >= LOWER_OFFSET + MIN_SCORE) {
            lo = v - LOWER_OFFSET;
            if (alpha < lo) {
                alpha = lo;
                if (alpha >= beta) return alpha;
            }
        } else {
            hi = v - UPPER_OFFSET;
        }
    }
    if (beta > hi) {
        beta = hi;
        if (alpha >= beta) return beta;
    }

    // Insertion sort by rank. Columns go in from the edge inwards, and ties keep the later
    // (more central) column first, so equal ranks are tried center first.
    uint64_t order[WIDTH];
    int rank[WIDTH], n = 0;
    for (int i = WIDTH - 1; i >= 0; --i) {
        uint64_t move = next & column(ORDER[i]);
        if (!move) continue;
        int r = p.move_rank(move), j = n++;
        for (; j > 0 && rank[j - 1] > r; --j) {
            order[j] = order[j - 1];
            rank[j] = rank[j - 1];
        }
        order[j] = move;
        rank[j] = r;
    }

    while (n--) {
        Pos child = p;
        child.play(order[n]);
        int score = -negamax(child, -beta, -alpha);
        if (score >= beta) {
            tt_put(p.key(), score + LOWER_OFFSET);
            return score;
        }
        if (score > alpha) alpha = score;
    }
    tt_put(p.key(), alpha + UPPER_OFFSET);
    return alpha;
}

int solve(const Pos& p) {
    if (p.can_win_next()) return (CELLS + 1 - p.moves) / 2;
    int lo = -(CELLS - p.moves) / 2;
    int hi = (CELLS + 1 - p.moves) / 2;
    while (lo < hi) {  // null-window probes, pulled toward 0 to settle the sign early
        int med = lo + (hi - lo) / 2;
        if (med <= 0 && lo / 2 < med) med = lo / 2;
        else if (med >= 0 && hi / 2 > med) med = hi / 2;
        int r = negamax(p, med, med + 1);
        if (r <= med) hi = r;
        else lo = r;
    }
    return lo;
}

}  // namespace

C4_API int c4_solve(uint64_t current, uint64_t mask, int moves) {
    return solve(Pos{current, mask, moves});
}

C4_API void c4_move_scores(uint64_t current, uint64_t mask, int moves, int* out7) {
    Pos p{current, mask, moves};
    uint64_t wins = winning_cells(current, mask);
    for (int c = 0; c < WIDTH; ++c) {
        if (mask & top_cell(c)) {
            out7[c] = ILLEGAL;
            continue;
        }
        uint64_t move = (mask + (uint64_t(1) << (c * H1))) & column(c);
        if (wins & move) {
            out7[c] = (CELLS + 1 - moves) / 2;
            continue;
        }
        Pos child = p;
        child.play(move);
        out7[c] = -solve(child);
    }
}

C4_API void c4_reset(void) {
    table.assign(TT_SIZE, 0);
    nodes = 0;
}

C4_API unsigned long long c4_nodes(void) { return nodes; }
