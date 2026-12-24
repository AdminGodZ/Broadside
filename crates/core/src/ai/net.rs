//! A small convolutional network that picks the shots before the search can
//! take over.
//!
//! It never replaces the exact inference, it reads it: its inputs are the
//! chances of each ship on each cell, as counted by the posterior and
//! weighted by whatever has been learned about the opponent. What it adds is
//! judgement the likeliest cell does not have: which hit is worth more, which
//! miss still teaches something, and how the shots after this one fit
//! together. It was trained by playing (`crates/train`) for the fewest shots.
//!
//! The score of a cell is the engine's hand-made score times a learned
//! factor plus the network's own output, so a network of zeros plays like the
//! engine without it.

use crate::bitboard::{Bits, CELLS, SIZE};
use crate::fleet::{LENGTHS, SEGMENTS, SHIPS, SLOTS};
use crate::game::Knowledge;
use crate::symmetry::CELL_MAP;
use std::sync::{Arc, OnceLock};

/// Inputs per cell and per position, and channels per hidden layer.
pub const SPATIAL: usize = 19;
pub const GLOBAL: usize = 9;
pub const HIDDEN: usize = 32;
/// Convolutions before the heads.
pub const LAYERS: usize = 3;
/// Units of the value head's hidden layer.
pub const VALUE: usize = 32;
const KERNEL: usize = 9;
/// Shots to go are learned as a distance from `CENTRE` in units of `SCALE`.
const CENTRE: f32 = 20.0;
pub const SCALE: f32 = 10.0;

/// Chance of each afloat ship at each placement (sums to 1 per ship).
pub type Chances = [[f32; SLOTS]; SHIPS];

/// What the network sees of a position.
#[derive(Clone)]
pub struct Input {
    pub cells: [[f32; SPATIAL]; CELLS],
    pub global: [f32; GLOBAL],
    /// The engine's own score per cell, in units of a hit's chance.
    pub base: [f32; CELLS],
}

/// The neighbour of each cell in each direction of a 3x3 kernel (the cell
/// itself in the middle), or `CELLS` off the board.
static NEAR: [[u8; KERNEL]; CELLS] = {
    let mut t = [[CELLS as u8; KERNEL]; CELLS];
    let mut c = 0;
    while c < CELLS {
        let (row, col) = (c / SIZE, c % SIZE);
        let mut k = 0;
        while k < KERNEL {
            // One added to each coordinate keeps them unsigned.
            let (r, q) = (row + k / 3, col + k % 3);
            if r >= 1 && r <= SIZE && q >= 1 && q <= SIZE {
                t[c][k] = ((r - 1) * SIZE + q - 1) as u8;
            }
            k += 1;
        }
        c += 1;
    }
    t
};

/// The cells under a 3x3 kernel centred on `cell`, `CELLS` off the board.
pub fn near(cell: usize) -> &'static [u8; KERNEL] {
    &NEAR[cell]
}

/// Where each block of weights starts in the flat parameter list.
#[derive(Clone, Copy, Debug)]
pub struct Block {
    pub conv: usize,
    pub side: usize,
    pub bias: usize,
    pub inputs: usize,
    pub sides: usize,
}

pub const fn block(layer: usize) -> Block {
    if layer == 0 {
        let side = KERNEL * SPATIAL * HIDDEN;
        return Block {
            conv: 0,
            side,
            bias: side + GLOBAL * HIDDEN,
            inputs: SPATIAL,
            sides: GLOBAL,
        };
    }
    let prev = block(layer - 1);
    let conv = prev.bias + HIDDEN;
    let side = conv + KERNEL * HIDDEN * HIDDEN;
    Block {
        conv,
        side,
        bias: side + HIDDEN * HIDDEN,
        inputs: HIDDEN,
        sides: HIDDEN,
    }
}

/// The policy head: one weight per channel, then the factor on `base`.
pub const POLICY: usize = block(LAYERS - 1).bias + HIDDEN;
/// The value head: channels to hidden units, their biases, then the output's
/// weights and bias. It says how long the game will last, which play does
/// not need; training and measuring do (`luck`).
pub const VALUE_IN: usize = POLICY + HIDDEN + 1;
pub const VALUE_BIAS: usize = VALUE_IN + HIDDEN * VALUE;
pub const VALUE_OUT: usize = VALUE_BIAS + VALUE;
pub const PARAMS: usize = VALUE_OUT + VALUE + 1;

pub type Plane = [[f32; HIDDEN]; CELLS];

/// The activations of one forward pass.
pub struct Acts {
    pub layers: [Plane; LAYERS],
    /// Mean of each layer over the board.
    pub pools: [[f32; HIDDEN]; LAYERS],
}

impl Default for Acts {
    fn default() -> Self {
        Self {
            layers: [[[0.0; HIDDEN]; CELLS]; LAYERS],
            pools: [[0.0; HIDDEN]; LAYERS],
        }
    }
}

#[derive(Clone)]
pub struct Net {
    pub w: Vec<f32>,
}

static STANDARD: OnceLock<Arc<Net>> = OnceLock::new();

/// The network engines use unless told otherwise: trained by
/// `broadside-train`, stored in half precision.
pub fn standard() -> Arc<Net> {
    let shipped = || Net::from_bytes(include_bytes!("hunt.net")).expect("weights that fit");
    STANDARD.get_or_init(|| Arc::new(shipped())).clone()
}

/// Makes `net` the standard network, to try out new weights. Only before the
/// first engine is made; `false` if that is too late.
pub fn install(net: Net) -> bool {
    STANDARD.set(Arc::new(net)).is_ok()
}

/// A 16-bit float (1 sign bit, 5 of exponent, 10 of fraction) as an `f32`.
fn widen(h: u16) -> f32 {
    let sign = if h >> 15 == 1 { -1.0 } else { 1.0 };
    let (e, m) = ((h >> 10 & 31) as i32, (h & 1023) as f32);
    sign * match e {
        0 => m * f32::powi(2.0, -24),
        31 => f32::INFINITY,
        _ => (1024.0 + m) * f32::powi(2.0, e - 25),
    }
}

/// The 16-bit float closest to `x`.
fn narrow(x: f32) -> u16 {
    let sign = (x.is_sign_negative() as u16) << 15;
    let x = x.abs();
    // The exponent of the 11-bit whole number that stands for `x`.
    let e = (((x.to_bits() >> 23) as i32) - 127).max(-14) - 10;
    let m = (x * f32::powi(2.0, -e)).round() as i32;
    // The fraction may round up into the next exponent; adding carries it.
    let h = ((e + 24) << 10) + m;
    sign | h.min(31 << 10) as u16
}

/// One convolution: `out = relu(conv(input) + side * global + bias)`, plus
/// the input itself where the shapes agree.
fn conv<const N: usize>(
    w: &[f32],
    b: Block,
    input: &[[f32; N]; CELLS],
    side: &[f32],
    out: &mut Plane,
) {
    let row = |at: usize| -> &[f32; HIDDEN] { w[at..at + HIDDEN].try_into().unwrap() };
    let mut common = *row(b.bias);
    for (i, &x) in side.iter().enumerate() {
        for (o, w) in common.iter_mut().zip(row(b.side + i * HIDDEN)) {
            *o += x * w;
        }
    }
    let kernel = &w[b.conv..b.conv + KERNEL * N * HIDDEN];
    for (near, out) in NEAR.iter().zip(out.iter_mut()) {
        let mut acc = common;
        for (k, &n) in near.iter().enumerate() {
            let Some(x) = input.get(n as usize) else {
                continue;
            };
            let kernel = &kernel[k * N * HIDDEN..(k + 1) * N * HIDDEN];
            for (&x, w) in x.iter().zip(kernel.as_chunks::<HIDDEN>().0) {
                // Many inputs and about half the activations are zero.
                if x != 0.0 {
                    for (o, w) in acc.iter_mut().zip(w) {
                        *o += x * w;
                    }
                }
            }
        }
        *out = acc.map(|x| x.max(0.0));
    }
}

fn pool(x: &Plane) -> [f32; HIDDEN] {
    let mut out = [0.0; HIDDEN];
    for cell in x {
        for (o, v) in out.iter_mut().zip(cell) {
            *o += v;
        }
    }
    out.map(|v| v / CELLS as f32)
}

impl Net {
    pub fn zeros() -> Self {
        Self {
            w: vec![0.0; PARAMS],
        }
    }

    /// Weights as little-endian floats: of 32 bits, as the trainer writes
    /// them, or of 16, as they are shipped.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let w: Vec<f32> = if bytes.len() == 2 * PARAMS {
            let halves = bytes.as_chunks::<2>().0;
            halves
                .iter()
                .map(|b| widen(u16::from_le_bytes(*b)))
                .collect()
        } else {
            let words = bytes.as_chunks::<4>().0;
            words.iter().map(|b| f32::from_le_bytes(*b)).collect()
        };
        (w.len() == PARAMS && w.iter().all(|w| w.is_finite())).then_some(Self { w })
    }

    /// The weights as 16-bit floats.
    pub fn packed(&self) -> Vec<u8> {
        self.w
            .iter()
            .flat_map(|&w| narrow(w).to_le_bytes())
            .collect()
    }

    pub fn forward(&self, x: &Input, a: &mut Acts) {
        conv::<SPATIAL>(&self.w, block(0), &x.cells, &x.global, &mut a.layers[0]);
        a.pools[0] = pool(&a.layers[0]);
        for l in 1..LAYERS {
            let (before, after) = a.layers.split_at_mut(l);
            let (input, out) = (&before[l - 1], &mut after[0]);
            conv::<HIDDEN>(&self.w, block(l), input, &a.pools[l - 1], out);
            for (o, i) in out.iter_mut().flatten().zip(input.iter().flatten()) {
                *o += i;
            }
            a.pools[l] = pool(out);
        }
    }

    /// The score of each cell after `forward`.
    pub fn policy(&self, x: &Input, a: &Acts) -> [f32; CELLS] {
        let head = &self.w[POLICY..POLICY + HIDDEN];
        let factor = self.w[POLICY + HIDDEN];
        std::array::from_fn(|c| {
            let own: f32 = a.layers[LAYERS - 1][c]
                .iter()
                .zip(head)
                .map(|(x, w)| x * w)
                .sum();
            own + factor * x.base[c]
        })
    }

    /// Expected shots to the end of the game after `forward`, and the hidden
    /// units behind it.
    pub fn value(&self, a: &Acts) -> (f32, [f32; VALUE]) {
        let w = &self.w;
        let mut h: [f32; VALUE] = w[VALUE_BIAS..VALUE_BIAS + VALUE].try_into().unwrap();
        for (i, x) in a.pools[LAYERS - 1].iter().enumerate() {
            for (h, w) in h.iter_mut().zip(&w[VALUE_IN + i * VALUE..]) {
                *h += x * w;
            }
        }
        let h = h.map(|x| x.max(0.0));
        let out: f32 = h.iter().zip(&w[VALUE_OUT..]).map(|(x, w)| x * w).sum();
        (CENTRE + SCALE * (out + w[VALUE_OUT + VALUE]), h)
    }

    /// Scores of the cells of a position.
    pub fn scores(&self, x: &Input) -> [f32; CELLS] {
        let mut a = Box::<Acts>::default();
        self.forward(x, &mut a);
        self.policy(x, &a)
    }
}

/// `k` and the chances of its ships as the network sees them, on the board
/// turned by the symmetry `t`. `base` is indexed by the unturned cells, and
/// so are the scores that `unturn` gives back.
pub fn input(
    k: &Knowledge,
    q: &Chances,
    layouts: f64,
    cover: u128,
    base: &[f64; CELLS],
    t: usize,
) -> Input {
    let (unknown, hits) = (k.unknown().0, k.hits.0);
    let mut cells = [[0.0f32; SPATIAL]; CELLS];
    let mut global = [0.0f32; GLOBAL];
    let map = &CELL_MAP[t];
    // Chance that a ship lies untouched, by length, for scaling below.
    let mut untouched = [0.0f32; 6];
    let mut open = 0.0;
    for s in Bits(k.afloat_mask() as u128) {
        let len = LENGTHS[s];
        // Channels by length: 5, 4, 3, 2 at 0, 1, 2, 3.
        let ch = 5 - len;
        global[ch] += if len == 3 { 0.5 } else { 1.0 };
        for (slot, &p) in q[s].iter().enumerate().filter(|x| *x.1 > 0.0) {
            let m = SEGMENTS[len][slot];
            let left = m & unknown;
            if m & hits == 0 {
                untouched[len] += p;
                for c in Bits(m) {
                    cells[map[c] as usize][4 + ch] += p;
                }
                continue;
            }
            for c in Bits(left) {
                cells[map[c] as usize][8 + ch] += p;
            }
            for c in Bits(m & hits) {
                cells[map[c] as usize][2] += p;
                open += p;
            }
            if left.is_power_of_two() {
                cells[map[left.trailing_zeros() as usize] as usize][12] += p;
            }
        }
    }
    let mut top = 1e-9f32;
    for c in cells.iter_mut() {
        c[13] = c[4..12].iter().sum::<f32>();
        top = top.max(c[13]);
    }
    for (c, &img) in map.iter().enumerate() {
        let x = &mut cells[img as usize];
        x[0] = (unknown >> c & 1) as f32;
        x[1] = (k.misses.0 >> c & 1) as f32;
        if hits >> c & 1 == 1 {
            x[3] = 1.0 - x[2];
        }
        x[14] = x[13] / top;
        x[15] = (cover >> c & 1) as f32;
        // Shares of the places a short ship has left.
        if untouched[2] > 1e-4 {
            x[16] = 8.0 * x[7] / untouched[2];
        }
        if untouched[3] > 1e-4 {
            x[17] = 8.0 * x[6] / untouched[3];
        }
        x[18] = 1.0;
    }
    global[4] = untouched[2];
    global[5] = untouched[3] / 2.0;
    global[6] = open / 4.0;
    global[7] = layouts.max(1.0).ln() as f32 / 25.0;
    global[8] = k.shots_fired() as f32 / 50.0;
    let mut turned = [0.0; CELLS];
    for (c, &img) in map.iter().enumerate() {
        turned[img as usize] = base[c] as f32;
    }
    Input {
        cells,
        global,
        base: turned,
    }
}

/// Scores of the turned board's cells back at the cells they belong to.
pub fn unturn(scores: &[f32; CELLS], t: usize) -> [f64; CELLS] {
    std::array::from_fn(|c| scores[CELL_MAP[t][c] as usize] as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::Shooter;
    use crate::ai::engine::Broadside;
    use crate::game::{Board, Layout};
    use crate::rng::Rng;
    use crate::symmetry::{TRANSFORMS, map_knowledge};

    fn position(rng: &mut Rng, shots: usize) -> Knowledge {
        let mut board = Board::new(Layout::random(rng));
        let mut k = Knowledge::new();
        for _ in 0..shots {
            let c = rng.pick_bit(k.unknown().0);
            k.record(c, board.fire(c));
        }
        k
    }

    /// Turning the view is the same as viewing the turned board.
    #[test]
    fn turned_views_agree() {
        let mut rng = Rng::new(31);
        let e = Broadside::new();
        for _ in 0..10 {
            let k = position(&mut rng, 25);
            for t in 0..TRANSFORMS {
                let a = e.view(&k, t).unwrap();
                let b = e.view(&map_knowledge(t, &k), 0).unwrap();
                for (x, y) in a.cells.iter().flatten().zip(b.cells.iter().flatten()) {
                    assert!((x - y).abs() < 1e-5, "{x} {y}");
                }
                for (x, y) in a.global.iter().zip(&b.global) {
                    assert!((x - y).abs() < 1e-5, "{x} {y}");
                }
                for (x, y) in a.base.iter().zip(&b.base) {
                    assert!((x - y).abs() < 1e-5, "{x} {y}");
                }
            }
        }
    }

    #[test]
    fn half_precision_keeps_ten_bits() {
        for h in 0..=u16::MAX {
            if h >> 10 & 31 != 31 {
                assert_eq!(narrow(widen(h)), h, "{}", widen(h));
            }
        }
        assert_eq!(widen(0x3C00), 1.0);
        assert_eq!(widen(0xC500), -5.0);
        assert_eq!(narrow(2047.9), narrow(2048.0));
        assert_eq!(widen(narrow(1e9)), f32::INFINITY);
        let mut rng = Rng::new(33);
        let w: Vec<f32> = (0..PARAMS)
            .map(|_| (rng.f64() as f32 - 0.5) * 8.0)
            .collect();
        let net = Net { w };
        let back = Net::from_bytes(&net.packed()).unwrap();
        for (a, b) in net.w.iter().zip(&back.w) {
            assert!((a - b).abs() <= a.abs() / 2048.0 + 1e-7, "{a} {b}");
        }
        assert!(Net::from_bytes(&net.packed()[2..]).is_none());
    }

    /// Seen from all eight sides, a turned board gets the turned shot.
    #[test]
    fn all_views_together_do_not_care_how_the_board_lies() {
        let mut rng = Rng::new(34);
        let mut e = Broadside::new();
        e.search.exact_limit = 0;
        e.search.views = TRANSFORMS;
        let mut same = 0;
        for _ in 0..10 {
            let k = position(&mut rng, 20);
            let c = e.choose(&k, &mut rng);
            for (t, map) in CELL_MAP.iter().enumerate() {
                let turned = e.choose(&map_knowledge(t, &k), &mut rng);
                same += (turned == map[c] as usize) as u32;
            }
        }
        // Two cells that score alike to the last digit kept are a toss-up.
        assert!(same >= 76, "{same} of 80");
    }

    /// The chances on each cell add up to the cells left to hit.
    #[test]
    fn inputs_carry_the_exact_chances() {
        let mut rng = Rng::new(32);
        let e = Broadside::new();
        for _ in 0..10 {
            let k = position(&mut rng, 30);
            let x = e.view(&k, 0).unwrap();
            let p = crate::Posterior::compute(&k);
            for (c, seen) in x.cells.iter().enumerate() {
                let expected = if k.unknown().has(c) { p.prob(c) } else { 0.0 };
                assert!((seen[13] as f64 - expected).abs() < 1e-5);
            }
        }
    }
}
