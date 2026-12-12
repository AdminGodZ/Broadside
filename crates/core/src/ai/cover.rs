//! Hunting the two-cell ship is a covering problem: every place it can
//! still lie must be shot at once, and a shot at either of its two cells
//! does. The fewest cells that reach every such place are a smallest vertex
//! cover of the graph whose edges are those places. A miss on a cell of such
//! a cover leaves a cover one cell smaller; a miss anywhere else leaves the
//! work as it was, and is wasted as far as that ship goes.
//!
//! On an open board the covers are the two colours of a checkerboard, so
//! this is the familiar advice to hunt on one colour; around misses, sunk
//! ships and the edges it says what the checkerboard cannot.

use crate::bitboard::{CELLS, SIZE};

/// Grid edges, stored by their left or upper endpoint.
#[derive(Clone, Copy)]
struct Edges {
    across: u128,
    down: u128,
}

impl Edges {
    #[inline]
    fn neighbours(self, cells: u128) -> u128 {
        ((cells & self.across) << 1)
            | ((cells >> 1) & self.across)
            | ((cells & self.down) << SIZE)
            | ((cells >> SIZE) & self.down)
    }

    /// Toggle the edge between two adjacent single bits.
    fn flip(&mut self, a: u128, b: u128) {
        let both = a | b;
        self.across ^= both & (both >> 1);
        self.down ^= both & (both >> SIZE);
    }

    /// Take disjoint parallel edges in two passes per direction. Within a
    /// pass the starting cells all have the same checkerboard colour.
    fn greedy(self) -> Self {
        const EVEN: u128 = {
            let mut mask = 0;
            let mut i = 0;
            while i < CELLS {
                if (i / SIZE + i % SIZE).is_multiple_of(2) {
                    mask |= 1 << i;
                }
                i += 1;
            }
            mask
        };
        let mut across = self.across & EVEN;
        across |= self.across & !((across << 1) | (across >> 1));
        let used = across | (across << 1);
        let available = self.down & !(used | (used >> SIZE));
        let mut down = available & EVEN;
        down |= available & !((down << SIZE) | (down >> SIZE));
        Self { across, down }
    }
}

/// The cells that lie in some smallest set of cells reaching every edge.
/// `across` and `down`: cells from which an edge runs to the next cell in
/// the row, and to the cell below.
pub fn cover_cells(across: u128, down: u128) -> u128 {
    let graph = Edges { across, down };
    let cells = graph.neighbours(u128::MAX);
    let mut matching = graph.greedy();
    let mut layers = [0u128; CELLS / 2];
    loop {
        // Grow alternating paths from *all* unmatched vertices together.
        // A layer contains their endpoints after an even number of edges.
        let free = cells & !matching.neighbours(u128::MAX);
        let mut seen = free;
        let mut layer = free;
        let mut depth = 0;
        loop {
            if layer == 0 {
                // No augmenting path: the matching is maximum. Exactly the
                // vertices reached at even distance can be left unmatched
                // by some maximum matching, so none belong to a minimum cover.
                return cells & !seen;
            }
            layers[depth] = layer;
            depth += 1;
            let next = graph.neighbours(layer);
            if next & free != 0 {
                // Trace one shortest augmenting path backwards, exchanging
                // matched and unmatched edges. Bipartiteness ensures that
                // tracing from one side can only reach a root on the other.
                let mut end = (next & free).isolate_lowest_one();
                for &parents in layers[..depth].iter().rev() {
                    let v = (graph.neighbours(end) & parents).isolate_lowest_one();
                    let mate = matching.neighbours(v);
                    matching.flip(v, end);
                    if mate != 0 {
                        matching.flip(v, mate);
                    }
                    end = mate;
                }
                break;
            }
            layer = matching.neighbours(next) & !seen;
            seen |= layer;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitboard::{Bitboard, Bits};
    use crate::fleet::starts;
    use crate::rng::Rng;

    /// Union of all minimum covers by testing every subset of the vertices.
    fn brute(across: u128, down: u128) -> u128 {
        let cells = across | (across << 1) | down | (down << SIZE);
        let mut set = cells;
        let (mut best, mut union) = (u32::MAX, 0);
        loop {
            if across & !(set | set >> 1) == 0 && down & !(set | set >> SIZE) == 0 {
                let size = set.count_ones();
                if size < best {
                    (best, union) = (size, set);
                } else if size == best {
                    union |= set;
                }
            }
            if set == 0 {
                return union;
            }
            set = (set - 1) & cells;
        }
    }

    #[test]
    fn every_subset_of_edges_on_three_by_three() {
        // In a search an edge can be missing even if both endpoints are
        // live. Exercise all 4096 graphs, including disconnected ones.
        let open = (0b111 << 77) | (0b111 << 87) | (0b111 << 97);
        let (h, v) = starts(2, open);
        let mut across = h;
        loop {
            let mut down = v;
            loop {
                assert_eq!(cover_cells(across, down), brute(across, down));
                if down == 0 {
                    break;
                }
                down = (down - 1) & v;
            }
            if across == 0 {
                break;
            }
            across = (across - 1) & h;
        }
    }

    #[test]
    fn open_board_then_one_colour() {
        let full = Bitboard::FULL.0;
        let (h, v) = starts(2, full);
        assert_eq!(cover_cells(h, v), full);
        let open = full & !(1 << 44);
        let (h, v) = starts(2, open);
        let cover = cover_cells(h, v);
        assert_eq!(cover.count_ones(), 49);
        assert!(Bits(cover).all(|c| (c / SIZE + c % SIZE).is_multiple_of(2)));
    }

    #[test]
    fn cells_of_smallest_covers_match_brute_force() {
        let mut rng = Rng::new(9);
        for _ in 0..300 {
            // A few open cells in a corner of the board.
            let mut open = 0u128;
            for _ in 0..14 {
                let (r, c) = (rng.below(4) as usize, rng.below(5) as usize);
                open |= 1 << (r * SIZE + c);
            }
            let (h, v) = starts(2, open);
            assert_eq!(cover_cells(h, v), brute(h, v), "{open:#x}");
        }
    }
}
