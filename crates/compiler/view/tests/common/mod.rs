use serde_json::Value;

/// The only plan of a page, with who has what in each value. In the page, values that are divided alike share that.
pub fn data(json: &str) -> Value {
    let mut plan = serde_json::from_str::<Value>(json).unwrap()[0].take();
    let shares = plan["shares"].clone();
    for v in plan["values"].as_array_mut().unwrap() {
        v["has"] = shares[v["has"].as_u64().unwrap() as usize].clone();
    }
    plan
}
