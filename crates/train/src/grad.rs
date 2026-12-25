//! The network's gradient, written out by hand, and the optimizer.

use broadside_core::ai::net::{
    Acts, Block, GLOBAL, HIDDEN, Input, LAYERS, Net, PARAMS, POLICY, Plane, SCALE, SPATIAL, VALUE,
    VALUE_BIAS, VALUE_IN, VALUE_OUT, block, near,
};
use broadside_core::bitboard::CELLS;

/// Adds the gradient of a convolution to `g` and to its inputs' gradients.
/// `d` is the loss by the layer's output before the residual was added.
#[allow(clippy::too_many_arguments)]
fn conv_back<const N: usize>(
    w: &[f32],
    b: Block,
    input: &[[f32; N]; CELLS],
    side: &[f32],
    d: &Plane,
    g: &mut [f32],
    mut d_input: Option<&mut [[f32; N]; CELLS]>,
    d_side: &mut [f32],
) {
    let mut total = [0.0f32; HIDDEN];
    for (c, d) in d.iter().enumerate() {
        if d.iter().all(|&x| x == 0.0) {
            continue;
        }
        for (t, x) in total.iter_mut().zip(d) {
            *t += x;
        }
        for (k, &n) in near(c).iter().enumerate() {
            let n = n as usize;
            if n == CELLS {
                continue;
            }
            let at = b.conv + k * N * HIDDEN;
            let rows = g[at..at + N * HIDDEN].as_chunks_mut::<HIDDEN>().0;
            for (&x, row) in input[n].iter().zip(rows) {
                if x != 0.0 {
                    for (g, d) in row.iter_mut().zip(d) {
                        *g += x * d;
                    }
                }
            }
            if let Some(di) = d_input.as_deref_mut() {
                let rows = w[at..at + N * HIDDEN].as_chunks::<HIDDEN>().0;
                for (o, row) in di[n].iter_mut().zip(rows) {
                    let mut lanes = [0.0f32; 8];
                    for (w, d) in row.as_chunks::<8>().0.iter().zip(d.as_chunks::<8>().0) {
                        for ((l, w), d) in lanes.iter_mut().zip(w).zip(d) {
                            *l += w * d;
                        }
                    }
                    *o += lanes.iter().sum::<f32>();
                }
            }
        }
    }
    for (g, t) in g[b.bias..b.bias + HIDDEN].iter_mut().zip(total) {
        *g += t;
    }
    for (i, (&x, ds)) in side.iter().zip(d_side).enumerate() {
        let at = b.side + i * HIDDEN;
        for ((g, w), t) in g[at..at + HIDDEN].iter_mut().zip(&w[at..]).zip(total) {
            *g += x * t;
            *ds += w * t;
        }
    }
}

/// Adds to `g` the gradient of a loss whose derivatives by the cells' scores
/// and by the value (in shots) are given.
pub fn backward(
    net: &Net,
    x: &Input,
    a: &Acts,
    h: &[f32; VALUE],
    d_scores: &[f32; CELLS],
    d_value: f32,
    g: &mut [f32],
) {
    let w = &net.w;
    let mut d_pool = [0.0f32; HIDDEN];
    let dv = d_value * SCALE;
    g[VALUE_OUT + VALUE] += dv;
    for (j, &hj) in h.iter().enumerate().filter(|x| *x.1 > 0.0) {
        g[VALUE_OUT + j] += dv * hj;
        let dh = dv * w[VALUE_OUT + j];
        g[VALUE_BIAS + j] += dh;
        for (i, d) in d_pool.iter_mut().enumerate() {
            let at = VALUE_IN + i * VALUE + j;
            g[at] += dh * a.pools[LAYERS - 1][i];
            *d += dh * w[at];
        }
    }
    let mut d: Box<Plane> = Box::new([[0.0; HIDDEN]; CELLS]);
    for (c, &ds) in d_scores.iter().enumerate().filter(|x| *x.1 != 0.0) {
        g[POLICY + HIDDEN] += ds * x.base[c];
        for i in 0..HIDDEN {
            g[POLICY + i] += ds * a.layers[LAYERS - 1][c][i];
            d[c][i] += ds * w[POLICY + i];
        }
    }
    for l in (0..LAYERS).rev() {
        for cell in d.iter_mut() {
            for (d, p) in cell.iter_mut().zip(d_pool) {
                *d += p / CELLS as f32;
            }
        }
        d_pool = [0.0; HIDDEN];
        if l == 0 {
            for (d, o) in d.iter_mut().flatten().zip(a.layers[0].iter().flatten()) {
                *d *= (*o > 0.0) as u8 as f32;
            }
            let mut nothing = [0.0; GLOBAL];
            conv_back::<SPATIAL>(w, block(0), &x.cells, &x.global, &d, g, None, &mut nothing);
            return;
        }
        let input = &a.layers[l - 1];
        // The residual passes the gradient on as it is.
        let mut below = d.clone();
        for ((d, o), i) in d
            .iter_mut()
            .flatten()
            .zip(a.layers[l].iter().flatten())
            .zip(input.iter().flatten())
        {
            *d *= (o > i) as u8 as f32;
        }
        let side = &a.pools[l - 1];
        conv_back::<HIDDEN>(
            w,
            block(l),
            input,
            side,
            &d,
            g,
            Some(&mut below),
            &mut d_pool,
        );
        d = below;
    }
}

pub struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    step: i32,
}

impl Adam {
    pub fn new() -> Self {
        Self {
            m: vec![0.0; PARAMS],
            v: vec![0.0; PARAMS],
            step: 0,
        }
    }

    pub fn update(&mut self, w: &mut [f32], g: &[f32], lr: f32) {
        const B1: f32 = 0.9;
        const B2: f32 = 0.999;
        self.step += 1;
        let norm = g.iter().map(|x| x * x).sum::<f32>().sqrt();
        let clip = (1.0 / norm.max(1e-12)).min(1.0);
        let (c1, c2) = (1.0 - B1.powi(self.step), 1.0 - B2.powi(self.step));
        for (i, (w, g)) in w.iter_mut().zip(g).enumerate() {
            let g = g * clip;
            self.m[i] = B1 * self.m[i] + (1.0 - B1) * g;
            self.v[i] = B2 * self.v[i] + (1.0 - B2) * g * g;
            *w -= lr * (self.m[i] / c1) / ((self.v[i] / c2).sqrt() + 1e-6);
        }
    }
}
