//! A learned state value for the greedy-full bot's spending moves (experiment 38, issue #166).
//!
//! `V_t(s) = w_t · φ(s)`: one linear model per game turn of the expected rest-of-game Perfection
//! score of the player to move, given its cities, income, units, city levels and techs. It is fitted
//! outside the engine (`rl-value fit-v`, Monte Carlo on the base model's own games), so it is the
//! value of that model's policy. The bot adds `value · (score gained + V_t(after) − V_t(before))` to
//! each purchase, the purchase's advantage under that value: one step of policy improvement.
//! [EMAI RL: afterstates; policy evaluation and improvement]

use crate::state::{income, score_of};
use crate::types::GameState;

/// the features φ(s), in this order (`rl-value fit-v` writes the same names into the model)
pub const FEATURES: [&str; 11] = ["1", "cities", "income", "units", "levels", "techs", "income^2", "techs^2", "cities*income", "income*techs", "units*income"];

/// φ(s) for player `p`: counts scaled to about 1 (cities / 3, income / 20, units / 12, city levels / 14,
/// techs / 20), then products, as rl-value's `fqi_phi`
pub fn phi_of(cities: f64, income: f64, units: f64, levels: f64, techs: f64) -> [f64; 11] {
    let (c, i, u, l, t) = (cities / 3.0, income / 20.0, units / 12.0, levels / 14.0, techs / 20.0);
    [1.0, c, i, u, l, t, i * i, t * t, c * i, i * t, u * i]
}

pub fn phi(s: &GameState, p: i32) -> [f64; 11] {
    let (mut cities, mut levels) = (0, 0);
    for c in s.cities.iter().filter(|c| c.owner == p) {
        cities += 1;
        levels += c.level;
    }
    let units = s.units.iter().filter(|u| u.owner == p).count();
    phi_of(cities as f64, income(s, p) as f64, units as f64, levels as f64, s.players[p as usize].techs.len() as f64)
}

/// the fitted value: weights by game turn (None: no model for that turn)
#[derive(Clone, Debug, PartialEq)]
pub struct ValueModel {
    pub weights: Vec<Option<[f64; 11]>>,
}

impl ValueModel {
    /// `{"features": [...], "weights": [[11 numbers] | null, ...]}`, features as FEATURES
    pub fn from_json(v: &serde_json::Value) -> Result<ValueModel, String> {
        let f = v["features"].as_array().ok_or("full.valueModel.features: expected an array")?;
        let names: Vec<&str> = f.iter().filter_map(|x| x.as_str()).collect();
        if names != FEATURES {
            return Err(format!("full.valueModel.features: expected {FEATURES:?}, got {names:?}"));
        }
        let ws = v["weights"].as_array().ok_or("full.valueModel.weights: expected an array")?;
        let mut weights = Vec::with_capacity(ws.len());
        for (t, w) in ws.iter().enumerate() {
            if w.is_null() {
                weights.push(None);
                continue;
            }
            let a = w.as_array().ok_or_else(|| format!("full.valueModel.weights[{t}]: expected an array or null"))?;
            if a.len() != FEATURES.len() {
                return Err(format!("full.valueModel.weights[{t}]: expected {} numbers", FEATURES.len()));
            }
            let mut x = [0.0; 11];
            for (k, n) in a.iter().enumerate() {
                x[k] = n.as_f64().ok_or_else(|| format!("full.valueModel.weights[{t}][{k}]: expected a number"))?;
            }
            weights.push(Some(x));
        }
        Ok(ValueModel { weights })
    }

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({"features": FEATURES, "weights": self.weights})
    }

    /// V_t(s) for the player to move at the state's turn (None: no model for that turn)
    pub fn v(&self, s: &GameState) -> Option<f64> {
        let w = self.weights.get(s.turn.max(0) as usize)?.as_ref()?;
        Some(w.iter().zip(phi(s, s.current)).map(|(a, b)| a * b).sum())
    }

    /// score gained + V_t(after) − V_t(before) for the player to move; `after` is the state after
    /// one of its own actions in the same turn (None: no model for the turn)
    pub fn advantage(&self, before: &GameState, after: &GameState) -> Option<f64> {
        let p = before.current;
        let w = self.weights.get(before.turn.max(0) as usize)?.as_ref()?;
        let v = |s: &GameState| -> f64 { w.iter().zip(phi(s, p)).map(|(a, b)| a * b).sum() };
        Some((score_of(after, p) - score_of(before, p)) as f64 + v(after) - v(before))
    }
}
