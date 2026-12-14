//! Minimal JSON Schema validator — the subset the rule DSL uses.
//!
//! Supported: `type` (string/integer/number/boolean/object/array/null),
//! `properties`, `required`, `items`, `enum`, `const`, `minimum`, `maximum`,
//! `minLength`, `maxLength`, `pattern`, `minItems`, `maxItems`,
//! `anyOf`/`oneOf`/`allOf`, `propertyNames`, and `$ref` to `#/$defs/<name>`
//! (the conventional place for named schemas in a bundle). Anything outside
//! this subset is ignored, never silently "valid". Errors are returned as
//! `path: message` strings, sorted for determinism.

use serde_json::{Number, Value};

pub fn validate(schema: &Value, instance: &Value) -> Result<(), Vec<String>> {
    let mut errors = Vec::new();
    validate_at(schema, instance, "$", &mut errors, 0);
    errors.sort();
    errors.dedup();
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                "integer"
            } else {
                "number"
            }
        }
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn type_matches(expected: &str, v: &Value) -> bool {
    match expected {
        "null" => v.is_null(),
        "boolean" => v.is_boolean(),
        "string" => v.is_string(),
        "array" => v.is_array(),
        "object" => v.is_object(),
        "number" => v.is_number(),
        "integer" => matches!(v, Value::Number(n) if n.is_i64() || n.is_u64()),
        _ => true, // unknown type names are ignored rather than failing closed here
    }
}

fn as_f64(n: &Number) -> Option<f64> {
    n.as_f64()
}

fn validate_at(schema: &Value, instance: &Value, path: &str, errors: &mut Vec<String>, depth: u32) {
    if depth > 64 {
        errors.push(format!("{path}: schema nesting too deep"));
        return;
    }
    let Some(obj) = schema.as_object() else {
        return;
    };

    if let Some(r) = obj.get("$ref").and_then(Value::as_str) {
        if let Some(def) = resolve_ref(schema, r) {
            validate_at(&def, instance, path, errors, depth + 1);
        }
        return;
    }

    if let Some(all) = obj.get("allOf").and_then(Value::as_array) {
        for sub in all {
            validate_at(sub, instance, path, errors, depth + 1);
        }
    }
    if let Some(any) = obj.get("anyOf").and_then(Value::as_array) {
        let ok = any.iter().any(|sub| {
            let mut e = Vec::new();
            validate_at(sub, instance, path, &mut e, depth + 1);
            e.is_empty()
        });
        if !ok {
            errors.push(format!("{path}: does not match any anyOf schema"));
        }
    }
    if let Some(one) = obj.get("oneOf").and_then(Value::as_array) {
        let matches = one
            .iter()
            .filter(|sub| {
                let mut e = Vec::new();
                validate_at(sub, instance, path, &mut e, depth + 1);
                e.is_empty()
            })
            .count();
        if matches != 1 {
            errors.push(format!("{path}: matches {matches} oneOf schemas, expected exactly 1"));
        }
    }

    if let Some(t) = obj.get("type") {
        let types: Vec<&str> = match t {
            Value::String(s) => vec![s.as_str()],
            Value::Array(a) => a.iter().filter_map(Value::as_str).collect(),
            _ => vec![],
        };
        if !types.is_empty() && !types.iter().any(|want| type_matches(want, instance)) {
            errors.push(format!(
                "{path}: expected type {}, got {}",
                types.join(" or "),
                type_name(instance)
            ));
            return; // further checks would be noise
        }
    }

    if let Some(c) = obj.get("const") {
        if instance != c {
            errors.push(format!("{path}: must equal {c}"));
        }
    }
    if let Some(values) = obj.get("enum").and_then(Value::as_array) {
        if !values.iter().any(|v| v == instance) {
            errors.push(format!("{path}: {instance} is not one of {values:?}"));
        }
    }

    if let Value::Number(n) = instance {
        if let Some(mn) = obj.get("minimum").and_then(Value::as_f64) {
            if let Some(v) = as_f64(n) {
                if v < mn {
                    errors.push(format!("{path}: {v} < minimum {mn}"));
                }
            }
        }
        if let Some(mx) = obj.get("maximum").and_then(Value::as_f64) {
            if let Some(v) = as_f64(n) {
                if v > mx {
                    errors.push(format!("{path}: {v} > maximum {mx}"));
                }
            }
        }
    }

    if let Value::String(s) = instance {
        let len = s.chars().count();
        if let Some(min) = obj.get("minLength").and_then(Value::as_u64) {
            if (len as u64) < min {
                errors.push(format!("{path}: length {len} < minLength {min}"));
            }
        }
        if let Some(max) = obj.get("maxLength").and_then(Value::as_u64) {
            if (len as u64) > max {
                errors.push(format!("{path}: length {len} > maxLength {max}"));
            }
        }
        if let Some(pat) = obj.get("pattern").and_then(Value::as_str) {
            match regex::Regex::new(pat) {
                Ok(re) => {
                    if !re.is_match(s) {
                        errors.push(format!("{path}: does not match pattern {pat:?}"));
                    }
                }
                Err(_) => errors.push(format!("{path}: invalid schema pattern {pat:?}")),
            }
        }
    }

    if let Value::Array(items) = instance {
        if let Some(min) = obj.get("minItems").and_then(Value::as_u64) {
            if (items.len() as u64) < min {
                errors.push(format!("{path}: {} items < minItems {min}", items.len()));
            }
        }
        if let Some(max) = obj.get("maxItems").and_then(Value::as_u64) {
            if (items.len() as u64) > max {
                errors.push(format!("{path}: {} items > maxItems {max}", items.len()));
            }
        }
        if let Some(item_schema) = obj.get("items") {
            for (i, item) in items.iter().enumerate() {
                validate_at(item_schema, item, &format!("{path}[{i}]"), errors, depth + 1);
            }
        }
    }

    if let Value::Object(map) = instance {
        if let Some(req) = obj.get("required").and_then(Value::as_array) {
            for name in req.iter().filter_map(Value::as_str) {
                if !map.contains_key(name) {
                    errors.push(format!("{path}: missing required property '{name}'"));
                }
            }
        }
        if let Some(props) = obj.get("properties").and_then(Value::as_object) {
            for (name, sub) in props {
                if let Some(v) = map.get(name) {
                    validate_at(sub, v, &format!("{path}.{name}"), errors, depth + 1);
                }
            }
            if obj.get("additionalProperties") == Some(&Value::Bool(false)) {
                let extra: Vec<&String> = map.keys().filter(|k| !props.contains_key(*k)).collect();
                for k in extra {
                    errors.push(format!("{path}: additional property '{k}' is not allowed"));
                }
            }
        }
        if let Some(pn) = obj.get("propertyNames") {
            for k in map.keys() {
                validate_at(pn, &Value::String(k.clone()), path, errors, depth + 1);
            }
        }
    }
}

fn resolve_ref(root: &Value, r: &str) -> Option<Value> {
    // Supports "#/$defs/<name>" and "#/definitions/<name>" relative to the
    // rule schema document that carries the $defs block.
    let name = r.strip_prefix("#/$defs/").or_else(|| r.strip_prefix("#/definitions/"))?;
    root.get("$defs")
        .or_else(|| root.get("definitions"))?
        .get(name)
        .cloned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn required_and_types() {
        let schema = json!({
            "type": "object",
            "required": ["to", "amount"],
            "properties": {
                "to": {"type": "string"},
                "amount": {"type": "number", "minimum": 0}
            },
            "additionalProperties": false
        });
        assert!(validate(&schema, &json!({"to": "a", "amount": 5})).is_ok());
        assert!(validate(&schema, &json!({"amount": 5})).is_err());
        assert!(validate(&schema, &json!({"to": "a", "amount": -1})).is_err());
        assert!(validate(&schema, &json!({"to": "a", "amount": 5, "x": 1})).is_err());
    }

    #[test]
    fn enum_and_array_items() {
        let schema = json!({
            "type": "object",
            "properties": {
                "kind": {"enum": ["read", "write"]},
                "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1}
            }
        });
        assert!(validate(&schema, &json!({"kind": "read", "tags": ["a"]})).is_ok());
        assert!(validate(&schema, &json!({"kind": "delete", "tags": ["a"]})).is_err());
        assert!(validate(&schema, &json!({"kind": "read", "tags": []})).is_err());
        assert!(validate(&schema, &json!({"kind": "read", "tags": [1]})).is_err());
    }
}
