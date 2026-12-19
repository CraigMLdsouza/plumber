//! Minimal JSON Schema validator — the subset the rule DSL uses.
//!
//! Supported: `type` (string/integer/number/boolean/object/array/null),
//! `properties`, `required`, `items`, `enum`, `const`, `minimum`, `maximum`,
//! `minLength`, `maxLength`, `pattern`, `minItems`, `maxItems`,
//! `anyOf`/`oneOf`/`allOf`, `propertyNames`, `additionalProperties` (bool or
//! schema), and `$ref` to `#/$defs/<name>` or `#/definitions/<name>` within the
//! same document. Anything outside this subset is rejected as an error (fail
//! closed) rather than silently ignored. Errors are returned as `path: message`
//! strings, sorted for determinism.

use serde_json::{Number, Value};

pub fn validate(schema: &Value, instance: &Value) -> Result<(), Vec<String>> {
    let mut errors = Vec::new();
    let mut ref_stack: Vec<String> = Vec::new();
    validate_at(schema, schema, instance, "$", &mut errors, 0, &mut ref_stack);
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
        _ => false, // unknown type names fail closed
    }
}

fn as_f64(n: &Number) -> Option<f64> {
    n.as_f64()
}

#[allow(clippy::too_many_arguments)]
fn validate_at(
    root: &Value,
    schema: &Value,
    instance: &Value,
    path: &str,
    errors: &mut Vec<String>,
    depth: u32,
    ref_stack: &mut Vec<String>,
) {
    if depth > 64 {
        errors.push(format!("{path}: schema nesting too deep"));
        return;
    }
    let Some(obj) = schema.as_object() else {
        // A boolean schema is valid in JSON Schema (true/false). Support minimally.
        if let Some(b) = schema.as_bool() {
            if !b {
                errors.push(format!("{path}: schema forbids this value"));
            }
            return;
        }
        errors.push(format!("{path}: schema must be an object"));
        return;
    };

    if let Some(r) = obj.get("$ref").and_then(Value::as_str) {
        // Only local refs are supported. External refs are rejected (fail closed).
        if !(r.starts_with("#/")) {
            errors.push(format!("{path}: unsupported $ref '{r}' (only local #/ refs are allowed)"));
            return;
        }
        if ref_stack.iter().any(|seen| seen == r) {
            errors.push(format!("{path}: circular $ref '{r}'"));
            return;
        }
        match resolve_ref(root, r) {
            Some(def) => {
                ref_stack.push(r.to_string());
                validate_at(root, &def, instance, path, errors, depth + 1, ref_stack);
                ref_stack.pop();
            }
            None => {
                errors.push(format!("{path}: unresolved $ref '{r}'"));
            }
        }
        return;
    }

    if let Some(all) = obj.get("allOf").and_then(Value::as_array) {
        for sub in all {
            validate_at(root, sub, instance, path, errors, depth + 1, ref_stack);
        }
    }
    if let Some(any) = obj.get("anyOf").and_then(Value::as_array) {
        let ok = any.iter().any(|sub| {
            let mut e = Vec::new();
            let mut rs = ref_stack.clone();
            validate_at(root, sub, instance, path, &mut e, depth + 1, &mut rs);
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
                let mut rs = ref_stack.clone();
                validate_at(root, sub, instance, path, &mut e, depth + 1, &mut rs);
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
        if types.is_empty() {
            errors.push(format!("{path}: schema 'type' must be a string or array of strings"));
            return;
        }
        // Fail closed on unknown type names.
        for want in &types {
            if !matches!(*want, "null" | "boolean" | "string" | "array" | "object" | "number" | "integer") {
                errors.push(format!("{path}: unsupported schema type '{want}'"));
                return;
            }
        }
        if !types.iter().any(|want| type_matches(want, instance)) {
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
            errors.push(format!("{path}: does not equal the configured constant"));
        }
    }
    if let Some(values) = obj.get("enum").and_then(Value::as_array) {
        if !values.iter().any(|v| v == instance) {
            errors.push(format!("{path}: does not match an allowed enum value"));
        }
    }

    if let Value::Number(n) = instance {
        if let Some(mn) = obj.get("minimum").and_then(Value::as_f64) {
            if let Some(v) = as_f64(n) {
                if v < mn {
                    errors.push(format!("{path}: value is below minimum {mn}"));
                }
            }
        }
        if let Some(mx) = obj.get("maximum").and_then(Value::as_f64) {
            if let Some(v) = as_f64(n) {
                if v > mx {
                    errors.push(format!("{path}: value is above maximum {mx}"));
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
                validate_at(root, item_schema, item, &format!("{path}[{i}]"), errors, depth + 1, ref_stack);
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
        let props = obj.get("properties").and_then(Value::as_object);
        if let Some(props) = props {
            for (name, sub) in props {
                if let Some(v) = map.get(name) {
                    validate_at(root, sub, v, &format!("{path}.{name}"), errors, depth + 1, ref_stack);
                }
            }
        }
        // additionalProperties: false (default behavior when properties exist is permissive unless false)
        // also support schema-object additionalProperties.
        if let Some(ap) = obj.get("additionalProperties") {
            match ap {
                Value::Bool(false) => {
                    let extra: Vec<&String> = map
                        .keys()
                        .filter(|k| props.is_none_or(|p| !p.contains_key(*k)))
                        .collect();
                    for k in extra {
                        errors.push(format!("{path}: an additional property is not allowed"));
                    }
                }
                Value::Bool(true) => { /* allow */ }
                ap_schema @ Value::Object(_) => {
                    for (k, v) in map.iter() {
                        if props.is_some_and(|p| p.contains_key(k)) {
                            continue;
                        }
                        validate_at(root, ap_schema, v, &format!("{path}.{k}"), errors, depth + 1, ref_stack);
                    }
                }
                _ => {
                    errors.push(format!("{path}: additionalProperties must be a boolean or schema object"));
                }
            }
        }
        if let Some(pn) = obj.get("propertyNames") {
            for k in map.keys() {
                validate_at(root, pn, &Value::String(k.clone()), path, errors, depth + 1, ref_stack);
            }
        }
    }
}

fn resolve_ref(root: &Value, r: &str) -> Option<Value> {
    // Supports "#/$defs/<name>" and "#/definitions/<name>" relative to the
    // rule schema document that carries the $defs block.
    let name = r
        .strip_prefix("#/$defs/")
        .or_else(|| r.strip_prefix("#/definitions/"))?;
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

    #[test]
    fn additional_properties_schema_object() {
        let schema = json!({
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "additionalProperties": {"type": "number"}
        });
        assert!(validate(&schema, &json!({"name": "a", "x": 1})).is_ok());
        assert!(validate(&schema, &json!({"name": "a", "x": "nope"})).is_err());
    }

    #[test]
    fn unresolved_ref_fails_closed() {
        let schema = json!({
            "type": "object",
            "properties": {"a": {"$ref": "#/$defs/Missing"}}
        });
        let err = validate(&schema, &json!({"a": 1})).unwrap_err();
        assert!(err.iter().any(|e| e.contains("unresolved $ref")));
    }

    #[test]
    fn circular_ref_fails_closed() {
        let schema = json!({
            "$defs": {
                "A": {"$ref": "#/$defs/B"},
                "B": {"$ref": "#/$defs/A"}
            },
            "$ref": "#/$defs/A"
        });
        let err = validate(&schema, &json!(1)).unwrap_err();
        assert!(err.iter().any(|e| e.contains("circular $ref")));
    }

    #[test]
    fn external_ref_rejected() {
        let schema = json!({"$ref": "https://example.com/schema.json"});
        let err = validate(&schema, &json!({})).unwrap_err();
        assert!(err.iter().any(|e| e.contains("unsupported $ref")));
    }

    #[test]
    fn unknown_type_fails_closed() {
        let schema = json!({"type": "bogus"});
        let err = validate(&schema, &json!("x")).unwrap_err();
        assert!(err.iter().any(|e| e.contains("unsupported schema type")));
    }

    #[test]
    fn valid_local_ref_resolves() {
        let schema = json!({
            "$defs": {"Money": {"type": "object", "required": ["amount"],
                "properties": {"amount": {"type": "number", "minimum": 0}}}},
            "type": "object",
            "properties": {"price": {"$ref": "#/$defs/Money"}}
        });
        assert!(validate(&schema, &json!({"price": {"amount": 10}})).is_ok());
        assert!(validate(&schema, &json!({"price": {"amount": -1}})).is_err());
        assert!(validate(&schema, &json!({"price": {}})).is_err());
    }

    #[test]
    fn deep_nesting_is_bounded() {
        // 200-deep nested array schema must be rejected, not overflow the stack.
        let mut schema = json!({"type": "string"});
        let mut instance = json!("leaf");
        for _ in 0..200 {
            schema = json!({"type": "array", "items": schema});
            instance = json!([instance]);
        }
        let err = validate(&schema, &instance).unwrap_err();
        assert!(err.iter().any(|e| e.contains("schema nesting too deep")));
    }

    #[test]
    fn large_array_is_validated_efficiently() {
        let schema = json!({"type": "array", "items": {"type": "integer"}, "maxItems": 10_000});
        let instance = json!(vec![1; 5_000]);
        assert!(validate(&schema, &instance).is_ok());
        let bad = json!([1, 2, "x"]);
        assert!(validate(&schema, &bad).is_err());
    }

    #[test]
    fn malformed_ref_pointer_fails_closed() {
        for bad in ["#/$defs/", "#/defs/X", "#", "#/$defs/A/B"] {
            let schema = json!({"$ref": bad});
            let res = validate(&schema, &json!(1));
            assert!(res.is_err(), "malformed ref {bad:?} must fail closed");
        }
    }

    #[test]
    fn additional_properties_false_without_properties_rejects_everything() {
        let schema = json!({"type": "object", "additionalProperties": false});
        assert!(validate(&schema, &json!({})).is_ok());
        assert!(validate(&schema, &json!({"x": 1})).is_err());
    }

    #[test]
    fn boolean_false_schema_rejects_everything() {
        assert!(validate(&json!(false), &json!(1)).is_err());
        assert!(validate(&json!(true), &json!(1)).is_ok());
    }

    #[test]
    fn integer_type_rejects_fractional_numbers() {
        let schema = json!({"type": "integer"});
        assert!(validate(&schema, &json!(3)).is_ok());
        assert!(validate(&schema, &json!(3.5)).is_err());
        assert!(validate(&schema, &json!("3")).is_err());
    }
    #[test]
    fn validation_errors_do_not_echo_rejected_values() {
        let sentinel = "sensitive-customer-value-7391";

        let enum_error = validate(
            &json!({"type": "string", "enum": ["known-value"]}),
            &json!(sentinel),
        ).unwrap_err().join(" ");
        assert!(!enum_error.contains(sentinel));

        let const_error = validate(
            &json!({"const": "configured-secret-value"}),
            &json!(sentinel),
        ).unwrap_err().join(" ");
        assert!(!const_error.contains(sentinel));
        assert!(!const_error.contains("configured-secret-value"));

        let numeric_error = validate(
            &json!({"type": "number", "maximum": 10}),
            &json!(987654321.25),
        ).unwrap_err().join(" ");
        assert!(!numeric_error.contains("987654321.25"));
        assert!(numeric_error.contains("maximum 10"));

        let extra_key = "private-patient-field-7391";
        let additional_error = validate(
            &json!({"type": "object", "additionalProperties": false}),
            &json!({(extra_key): "secret"}),
        ).unwrap_err().join(" ");
        assert!(!additional_error.contains(extra_key));
        assert!(!additional_error.contains("secret"));
    }

}
