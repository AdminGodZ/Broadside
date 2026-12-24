//! Classic opponents to measure against. They reason the way typical bots do:
//! heuristically, without exact inference.

use super::Shooter;
use super::placement::Tilt;
use crate::bitboard::{Bits, CELLS, SIZE, neighbours4};
use crate::fleet::{LENGTHS, SEGMENTS, SHIPS, SLOTS, THROUGH};
use crate::game::Knowledge;
use crate::rng::Rng;
use std::sync::Arc;

/// Fires at a uniformly random unshot cell.
pub struct RandomShooter;

impl Shooter for RandomShooter {
    fn name(&self) -> String {
        "random".into()
    }
    fn choose(&mut self, k: &Knowledge, rng: &mut Rng) -> usize {
        rng.pick_bit(k.unknown().0)
    }
}

/// Best guess at which hits belong to sunk ships: each sunk ship (in sinking
/// order) takes its first placement through the finishing shot that lies
/// inside the hits standing then. Heuristic bots reason this way; it can be
/// wrong when sunk ships touch.
pub fn guess_sunk_cells(k: &Knowledge) -> u128 {
    let mut order: Vec<usize> = (0..SHIPS).filter(|&s| k.sunk[s].is_some()).collect();
    order.sort_by_key(|&s| k.sunk[s].unwrap().hits.count());
    let mut taken = 0u128;
    for s in order {
        let sk = k.sunk[s].unwrap();
        let len = LENGTHS[s];
        let t = THROUGH[len][sk.cell as usize];
        let fit = t.slots[..t.n as usize]
            .iter()
            .map(|&slot| SEGMENTS[len][slot as usize])
            .find(|&m| m & !(sk.hits.0 & !taken) == 0);
        taken |= fit.unwrap_or(1 << sk.cell);
    }
    taken
}

/// Hunt randomly (optionally on a checkerboard); after a hit, probe its
/// neighbours, extending lines of two or more hits first.
#[derive(Clone, Copy)]
pub struct HuntTarget {
    pub parity: bool,
    /// Which of the checkerboards that catch every ship: how many cells it
    /// lies to the left of the one through the corner.
    pub shift: usize,
}

impl HuntTarget {
    pub fn parity() -> Self {
        Self {
            parity: true,
            shift: 0,
        }
    }

    pub fn anywhere() -> Self {
        Self {
            parity: false,
            shift: 0,
        }
    }

    /// The cells it picks among, each as likely as any other.
    pub fn options(&self, k: &Knowledge) -> u128 {
        let unknown = k.unknown().0;
        let active = k.hits.0 & !guess_sunk_cells(k);
        if active != 0 {
            // Cells that extend two adjacent active hits along their line.
            let h_pairs = active & (active >> 1) & crate::bitboard::NOT_COL9;
            let v_pairs = active & (active >> SIZE);
            let h_line = h_pairs | h_pairs << 1;
            let v_line = v_pairs | v_pairs << SIZE;
            let ext = ((h_line << 1 & crate::bitboard::NOT_COL0)
                | (h_line >> 1 & crate::bitboard::NOT_COL9))
                | (v_line << SIZE | v_line >> SIZE);
            let ext = ext & unknown;
            if ext != 0 {
                return ext;
            }
            let near = neighbours4(active) & unknown;
            if near != 0 {
                return near;
            }
        }
        if self.parity {
            let smallest = (0..SHIPS)
                .filter(|&s| k.sunk[s].is_none())
                .map(|s| LENGTHS[s])
                .min()
                .unwrap_or(2);
            let lattice: u128 = (0..CELLS)
                .filter(|&c| (c / SIZE + c % SIZE + self.shift).is_multiple_of(smallest))
                .fold(0, |m, c| m | 1 << c);
            if unknown & lattice != 0 {
                return unknown & lattice;
            }
        }
        unknown
    }
}

impl Shooter for HuntTarget {
    fn name(&self) -> String {
        if self.parity {
            "parity".into()
        } else {
            "hunt-target".into()
        }
    }

    fn choose(&mut self, k: &Knowledge, rng: &mut Rng) -> usize {
        rng.pick_bit(self.options(k))
    }
}

/// The well-known probability-density bot: for every ship still afloat, count
/// placements that avoid misses and (guessed) sunk ships; placements through
/// unresolved hits count far more. Fire at the densest cell.
///
/// With a `prior`, placements are weighted by how likely that placer is to use
/// them: a shooter that has learned (or guessed) its opponent's habits.
#[derive(Default)]
pub struct Density {
    pub prior: Option<Arc<Tilt>>,
    /// What each placement counts for on top of that.
    pub weight: Option<Box<[[f64; SLOTS]; SHIPS]>>,
}

impl Density {
    /// How dense each cell is; it fires at the densest.
    pub fn scores(&self, k: &Knowledge) -> [f64; CELLS] {
        let sunk_cells = guess_sunk_cells(k);
        let active = k.hits.0 & !sunk_cells;
        let blocked = k.misses.0 | sunk_cells;
        let mut score = [0f64; CELLS];
        for s in (0..SHIPS).filter(|&s| k.sunk[s].is_none()) {
            let len = LENGTHS[s];
            for (slot, &m) in SEGMENTS[len].iter().enumerate() {
                if m == 0 || m & blocked != 0 {
                    continue;
                }
                let through = (m & active).count_ones();
                let w = if active == 0 {
                    1.0
                } else if through == 0 {
                    0.0
                } else {
                    100f64.powi(through as i32)
                };
                let w = w * self.prior.as_ref().map_or(1.0, |t| t.weight[s][slot]);
                let w = w * self.weight.as_ref().map_or(1.0, |t| t[s][slot]);
                for c in Bits(m) {
                    score[c] += w;
                }
            }
        }
        score
    }
}

impl Shooter for Density {
    fn name(&self) -> String {
        "density".into()
    }

    fn choose(&mut self, k: &Knowledge, rng: &mut Rng) -> usize {
        super::engine::best_random(k.unknown().0, &self.scores(k), rng)
    }
}
