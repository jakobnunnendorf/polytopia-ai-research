//! `rl-value fit-v` (experiment 38): the value of the base model's own play, V_t(s) = expected rest-of-game
//! score (final score - score now) given the full learner state, one linear model per turn over
//! `polycore::afterstate::FEATURES`, fitted by least squares on the observed returns (Monte Carlo policy
//! evaluation, gamma = 1). The last tenth of the games (by order in the file) is held out for an R^2.
//! The model goes into a greedy-full model's `full.valueModel`; `full.value` weighs it on purchases.
//! [EMAI RL: Monte Carlo policy evaluation; linear function approximation]

use crate::fqi::{solve, Acc};
use crate::{read, Traj, R};
use polycore::afterstate::{phi_of, ValueModel, FEATURES};
use rl_value::strategic::State;
use serde_json::json;
use std::collections::HashMap;
use std::path::PathBuf;

fn phi(s: &State) -> [f64; 11] {
    phi_of(s[1] as f64, s[2] as f64, s[3] as f64, s[4] as f64, s[5] as f64)
}

pub struct VFit {
    pub model: ValueModel,
    /// samples per turn (training part)
    pub n: Vec<u32>,
    /// pooled R^2 of the returns on the training and the held-out games
    pub r2_train: f64,
    pub r2_test: f64,
    /// mean V at the first state against the mean observed return there (held-out games)
    pub v_start: f64,
    pub ret_start: f64,
}

/// (state, return to go) of every non-terminal learner turn
fn samples(tr: &Traj) -> impl Iterator<Item = (&State, f64)> {
    tr.states.iter().zip(&tr.scores).map(|(s, &sc)| (s, (tr.fin - sc) as f64))
}

pub fn fit_v(games: &[Traj], min_count: u32, ridge: f64) -> R<VFit> {
    let cut = games.len() - games.len() / 10;
    let (train, test) = games.split_at(cut);
    let mut acc: HashMap<i32, Acc> = HashMap::new();
    for tr in train {
        for (s, y) in samples(tr) {
            if s[0] < 0 {
                return Err("negative turn in the data".into());
            }
            acc.entry(s[0]).or_default().add(&phi(s), y);
        }
    }
    let nt = acc.keys().max().ok_or("no data")?.max(&0) + 1;
    let mut weights = vec![None; nt as usize];
    let mut n = vec![0; nt as usize];
    for (&t, a) in &acc {
        n[t as usize] = a.n;
        if a.n >= min_count {
            if let Some(w) = solve(&a.a, &a.b, a.n as f64, ridge) {
                let mut x = [0.0; 11];
                x.copy_from_slice(&w);
                weights[t as usize] = Some(x);
            }
        }
    }
    let model = ValueModel { weights };
    let pred = |s: &State| -> Option<f64> {
        let w = model.weights.get(s[0] as usize)?.as_ref()?;
        Some(w.iter().zip(phi(s)).map(|(a, b)| a * b).sum())
    };
    let r2 = |part: &[Traj]| -> f64 {
        let (mut sse, mut sy, mut syy, mut k) = (0.0, 0.0, 0.0, 0.0);
        for tr in part {
            for (s, y) in samples(tr) {
                if let Some(v) = pred(s) {
                    sse += (y - v) * (y - v);
                    sy += y;
                    syy += y * y;
                    k += 1.0;
                }
            }
        }
        let sst = syy - sy * sy / k;
        if sst > 0.0 {
            1.0 - sse / sst
        } else {
            f64::NAN
        }
    };
    let (mut vs, mut rs, mut k) = (0.0, 0.0, 0.0);
    for tr in test {
        if let (Some(s), Some(&sc)) = (tr.states.first(), tr.scores.first()) {
            if let Some(v) = pred(s) {
                vs += v;
                rs += (tr.fin - sc) as f64;
                k += 1.0;
            }
        }
    }
    Ok(VFit { r2_train: r2(train), r2_test: r2(test), model, n, v_start: vs / k, ret_start: rs / k })
}

pub fn fit_v_cmd(m: &HashMap<String, String>) -> R<()> {
    let file = m.get("train").ok_or("--train <file.tsv> is required")?;
    let (meta, games) = read(file)?;
    let min_count: u32 = crate::get(m, "min-count", 1000)?;
    let ridge: f64 = crate::get(m, "ridge", 1e-4)?;
    let out = PathBuf::from(m.get("out").ok_or("--out <file.json> is required")?);
    if games.len() < 10 {
        return Err("fit-v needs at least 10 games".into());
    }
    let r = fit_v(&games, min_count, ridge)?;
    let models = r.model.weights.iter().filter(|w| w.is_some()).count();
    let doc = json!({"tool": "rl-value fit-v", "model": meta["model"], "driver": meta["driver"], "opp": meta["opp"], "players": meta["players"],
                     "difficulty": meta["difficulty"], "humanLearner": meta["humanLearner"], "train": file, "games": games.len(),
                     "heldOut": games.len() / 10, "minCount": min_count, "ridge": ridge, "samples": r.n, "r2Train": r.r2_train,
                     "r2HeldOut": r.r2_test, "vStartHeldOut": r.v_start, "returnStartHeldOut": r.ret_start,
                     "features": FEATURES, "weights": r.model.weights});
    if let Some(d) = out.parent() {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    std::fs::write(&out, serde_json::to_string(&doc).unwrap()).map_err(|e| e.to_string())?;
    println!(
        "fit-v: {} games ({} held out), {models} turn models (min-count {min_count}), R^2 train {:.3}, held out {:.3}; held out V(start) {:.0} vs return {:.0}  -> {}",
        games.len(),
        games.len() / 10,
        r.r2_train,
        r.r2_test,
        r.v_start,
        r.ret_start,
        out.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn game(income: i32, fin: i32) -> Traj {
        // two turns, score 100 then 200; the return depends on income only
        Traj { states: vec![[0, 1, income, 1, 1, 1], [1, 1, income, 1, 1, 1]], scores: vec![100, 200], actions: vec![0, 0], fin, won: false }
    }

    #[test]
    fn fit_v_recovers_a_return_linear_in_income() {
        // return at turn 0 = fin - 100 = 50 * income + 400
        let games: Vec<Traj> = (0..200).map(|g| game(2 + g % 9, 500 + 50 * (2 + g % 9))).collect();
        let r = fit_v(&games, 10, 1e-6).unwrap();
        let s0 = [0, 1, 6, 1, 1, 1];
        let w = r.model.weights[0].unwrap();
        let v: f64 = w.iter().zip(phi(&s0)).map(|(a, b)| a * b).sum();
        assert!((v - (50.0 * 6.0 + 400.0)).abs() < 1.0, "{v}");
        assert!(r.r2_test > 0.999, "{}", r.r2_test);
    }
}
