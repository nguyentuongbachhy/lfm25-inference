use anyhow::{Result, ensure};
use serde_json::Value;

use crate::tokenizer::Lfm2Tokenizer;

const SUPPORTED_SCHEMA_KEYWORDS: &[&str] = &[
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "minItems",
    "maxItems",
    "enum",
    "const",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minLength",
    "maxLength",
    "anyOf",
    "oneOf",
    "allOf",
    // Purely descriptive / annotation metadata keywords (no validation effect)
    "title",
    "description",
    "default",
    "examples",
    "$schema",
];

const VALID_JSON_SCHEMA_TYPES: &[&str] = &[
    "object", "array", "string", "number", "integer", "boolean", "null",
];

/// Validates that a JSON Schema uses ONLY the strict allowlist of keywords and
/// forms explicitly enforced by this runtime's Level-2 validator. Any unknown
/// or unsupported keyword fails fast with `400 Bad Request` rather than being
/// silently ignored.
pub fn validate_schema_supported(schema: &Value) -> Result<(), String> {
    if schema.is_boolean() {
        return Ok(());
    }
    let Some(obj) = schema.as_object() else {
        return Err("JSON schema must be a JSON object or boolean".to_string());
    };
    for key in obj.keys() {
        if !SUPPORTED_SCHEMA_KEYWORDS.contains(&key.as_str()) {
            return Err(format!(
                "unsupported JSON schema keyword '{key}'; supported subset: type, properties, required, additionalProperties, items, minItems, maxItems, enum, const, minimum, maximum, exclusiveMinimum, exclusiveMaximum, minLength, maxLength, anyOf, oneOf, allOf"
            ));
        }
    }
    if let Some(ty) = obj.get("type") {
        match ty {
            Value::String(s) => {
                if !VALID_JSON_SCHEMA_TYPES.contains(&s.as_str()) {
                    return Err(format!("unsupported JSON schema type '{s}'"));
                }
            }
            Value::Array(list) if !list.is_empty() => {
                for item in list {
                    let Some(s) = item.as_str() else {
                        return Err("schema 'type' array entries must be strings".to_string());
                    };
                    if !VALID_JSON_SCHEMA_TYPES.contains(&s) {
                        return Err(format!("unsupported JSON schema type '{s}'"));
                    }
                }
            }
            _ => {
                return Err(
                    "schema 'type' must be a type string or non-empty array of type strings"
                        .to_string(),
                );
            }
        }
    }
    for num_kw in ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"] {
        if let Some(v) = obj.get(num_kw)
            && !v.is_number()
        {
            return Err(format!(
                "schema '{num_kw}' must be a number (draft-04 boolean form is unsupported)"
            ));
        }
    }
    for int_kw in ["minLength", "maxLength", "minItems", "maxItems"] {
        if let Some(v) = obj.get(int_kw)
            && v.as_u64().is_none()
        {
            return Err(format!("schema '{int_kw}' must be a non-negative integer"));
        }
    }
    if let Some(req) = obj.get("required") {
        let Some(arr) = req.as_array() else {
            return Err("schema 'required' must be an array of strings".to_string());
        };
        if !arr.iter().all(Value::is_string) {
            return Err("schema 'required' entries must be strings".to_string());
        }
    }
    if let Some(props) = obj.get("properties") {
        let Some(prop_map) = props.as_object() else {
            return Err("schema 'properties' must be an object".to_string());
        };
        for sub in prop_map.values() {
            validate_schema_supported(sub)?;
        }
    }
    if let Some(items) = obj.get("items") {
        if !items.is_object() && !items.is_boolean() {
            return Err(
                "schema 'items' must be a schema object or boolean (tuple-array items are unsupported)"
                    .to_string(),
            );
        }
        validate_schema_supported(items)?;
    }
    if let Some(addl) = obj.get("additionalProperties") {
        if !addl.is_object() && !addl.is_boolean() {
            return Err(
                "schema 'additionalProperties' must be a schema object or boolean".to_string(),
            );
        }
        validate_schema_supported(addl)?;
    }
    for comb in ["anyOf", "oneOf", "allOf"] {
        if let Some(arr) = obj.get(comb) {
            let Some(list) = arr.as_array() else {
                return Err(format!("schema '{comb}' must be an array"));
            };
            if list.is_empty() {
                return Err(format!("schema '{comb}' must not be empty"));
            }
            for sub in list {
                validate_schema_supported(sub)?;
            }
        }
    }
    if let Some(en) = obj.get("enum")
        && en.as_array().is_none_or(Vec::is_empty)
    {
        return Err("schema 'enum' must be a non-empty array".to_string());
    }
    Ok(())
}

/// Strict Level-2 JSON Schema validator for the supported schema subset.
pub fn validate_json_against_schema(value: &Value, schema: &Value) -> Result<(), String> {
    validate_at_path(value, schema, "$")
}

fn validate_at_path(value: &Value, schema: &Value, path: &str) -> Result<(), String> {
    if let Some(allowed) = schema.as_bool() {
        return if allowed {
            Ok(())
        } else {
            Err(format!("{path}: value disallowed by false schema"))
        };
    }
    let Some(obj) = schema.as_object() else {
        return Err(format!("{path}: invalid schema definition"));
    };

    if let Some(expected_const) = obj.get("const")
        && value != expected_const
    {
        return Err(format!("{path}: value does not match const constraint"));
    }

    if let Some(enum_vals) = obj.get("enum").and_then(Value::as_array)
        && !enum_vals.iter().any(|candidate| candidate == value)
    {
        return Err(format!("{path}: value is not in allowed enum set"));
    }

    if let Some(type_spec) = obj.get("type") {
        let type_matches = |t: &str| match t {
            "object" => value.is_object(),
            "array" => value.is_array(),
            "string" => value.is_string(),
            "boolean" => value.is_boolean(),
            "null" => value.is_null(),
            "integer" => {
                value.as_i64().is_some()
                    || value.as_u64().is_some()
                    || value
                        .as_f64()
                        .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
            }
            "number" => value.is_number(),
            _ => false,
        };
        let ok = if let Some(t) = type_spec.as_str() {
            type_matches(t)
        } else if let Some(types) = type_spec.as_array() {
            types.iter().filter_map(Value::as_str).any(type_matches)
        } else {
            false
        };
        if !ok {
            return Err(format!("{path}: value does not match type {type_spec}"));
        }
    }

    if let Some(s) = value.as_str() {
        let char_len = s.chars().count();
        if let Some(min_len) = obj.get("minLength").and_then(Value::as_u64)
            && (char_len as u64) < min_len
        {
            return Err(format!(
                "{path}: string length {char_len} < minLength {min_len}"
            ));
        }
        if let Some(max_len) = obj.get("maxLength").and_then(Value::as_u64)
            && (char_len as u64) > max_len
        {
            return Err(format!(
                "{path}: string length {char_len} > maxLength {max_len}"
            ));
        }
    }

    if let Some(num) = value.as_f64() {
        if let Some(min) = obj.get("minimum").and_then(Value::as_f64)
            && num < min
        {
            return Err(format!("{path}: number {num} < minimum {min}"));
        }
        if let Some(max) = obj.get("maximum").and_then(Value::as_f64)
            && num > max
        {
            return Err(format!("{path}: number {num} > maximum {max}"));
        }
        if let Some(emin) = obj.get("exclusiveMinimum").and_then(Value::as_f64)
            && num <= emin
        {
            return Err(format!("{path}: number {num} <= exclusiveMinimum {emin}"));
        }
        if let Some(emax) = obj.get("exclusiveMaximum").and_then(Value::as_f64)
            && num >= emax
        {
            return Err(format!("{path}: number {num} >= exclusiveMaximum {emax}"));
        }
    }

    if let Some(arr) = value.as_array() {
        if let Some(min_items) = obj.get("minItems").and_then(Value::as_u64)
            && (arr.len() as u64) < min_items
        {
            return Err(format!(
                "{path}: array length {} < minItems {min_items}",
                arr.len()
            ));
        }
        if let Some(max_items) = obj.get("maxItems").and_then(Value::as_u64)
            && (arr.len() as u64) > max_items
        {
            return Err(format!(
                "{path}: array length {} > maxItems {max_items}",
                arr.len()
            ));
        }
        if let Some(item_schema) = obj.get("items") {
            for (idx, item) in arr.iter().enumerate() {
                validate_at_path(item, item_schema, &format!("{path}[{idx}]"))?;
            }
        }
    }

    if let Some(map) = value.as_object() {
        if let Some(req) = obj.get("required").and_then(Value::as_array) {
            for key in req.iter().filter_map(Value::as_str) {
                if !map.contains_key(key) {
                    return Err(format!("{path}: missing required property '{key}'"));
                }
            }
        }
        let props = obj.get("properties").and_then(Value::as_object);
        let addl = obj.get("additionalProperties");
        for (k, v) in map {
            let child_path = format!("{path}.{k}");
            if let Some(prop_schema) = props.and_then(|p| p.get(k)) {
                validate_at_path(v, prop_schema, &child_path)?;
            } else if let Some(addl_schema) = addl {
                if addl_schema == &Value::Bool(false) {
                    return Err(format!("{path}: unexpected additional property '{k}'"));
                } else if addl_schema.is_object() {
                    validate_at_path(v, addl_schema, &child_path)?;
                }
            }
        }
    }

    if let Some(all_of) = obj.get("allOf").and_then(Value::as_array) {
        for sub in all_of {
            validate_at_path(value, sub, path)?;
        }
    }
    if let Some(any_of) = obj.get("anyOf").and_then(Value::as_array)
        && !any_of
            .iter()
            .any(|sub| validate_at_path(value, sub, path).is_ok())
    {
        return Err(format!("{path}: value does not satisfy anyOf"));
    }
    if let Some(one_of) = obj.get("oneOf").and_then(Value::as_array) {
        let matches = one_of
            .iter()
            .filter(|sub| validate_at_path(value, sub, path).is_ok())
            .count();
        if matches != 1 {
            return Err(format!(
                "{path}: value matched {matches} oneOf branches (expected 1)"
            ));
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Level-3 Incremental RFC-8259 JSON PDA + Tokenizer-Aware Bitmask Generator
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContainerKind {
    ObjectStart,
    ObjectAfterKey,
    ObjectColon,
    ObjectAfterValue,
    ObjectNeedKey,
    ArrayStart,
    ArrayAfterValue,
    ArrayNeedValue,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LexState {
    ExpectValue,
    InString,
    InStringEscape,
    InStringUnicode(u8),
    NumberSign,
    NumberZero,
    NumberInt,
    NumberFracStart,
    NumberFrac,
    NumberExpSign,
    NumberExpStart,
    NumberExp,
    LiteralTrue(u8),
    LiteralFalse(u8),
    LiteralNull(u8),
    DoneValue,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JsonRootKind {
    Any,
    Object,
    Array,
    String,
    Number,
    Boolean,
    Null,
}

impl JsonRootKind {
    fn from_value(v: &Value) -> Self {
        match v {
            Value::Null => Self::Null,
            Value::Bool(_) => Self::Boolean,
            Value::Number(_) => Self::Number,
            Value::String(_) => Self::String,
            Value::Array(_) => Self::Array,
            Value::Object(_) => Self::Object,
        }
    }

    pub fn from_schema(schema: Option<&Value>) -> Self {
        let Some(schema) = schema else {
            return Self::Object;
        };
        let Some(obj) = schema.as_object() else {
            return Self::Any;
        };
        if let Some(ty) = obj.get("type") {
            return match ty {
                Value::String(t) => match t.as_str() {
                    "object" => Self::Object,
                    "array" => Self::Array,
                    "string" => Self::String,
                    "number" | "integer" => Self::Number,
                    "boolean" => Self::Boolean,
                    "null" => Self::Null,
                    _ => Self::Any,
                },
                Value::Array(list) if list.len() == 1 => list[0]
                    .as_str()
                    .map(|t| match t {
                        "object" => Self::Object,
                        "array" => Self::Array,
                        "string" => Self::String,
                        "number" | "integer" => Self::Number,
                        "boolean" => Self::Boolean,
                        "null" => Self::Null,
                        _ => Self::Any,
                    })
                    .unwrap_or(Self::Any),
                _ => Self::Any,
            };
        }
        if let Some(c) = obj.get("const") {
            return Self::from_value(c);
        }
        if let Some(en) = obj.get("enum").and_then(Value::as_array)
            && let Some(first) = en.first()
        {
            let first_kind = Self::from_value(first);
            if en.iter().all(|v| Self::from_value(v) == first_kind) {
                return first_kind;
            }
            return Self::Any;
        }
        if obj.contains_key("anyOf") || obj.contains_key("oneOf") || obj.contains_key("allOf") {
            return Self::Any;
        }
        if obj.contains_key("properties") || obj.contains_key("required") {
            return Self::Object;
        }
        if obj.contains_key("items") {
            return Self::Array;
        }
        Self::Any
    }

    fn allows_first_byte(self, b: u8) -> bool {
        match self {
            Self::Any => true,
            Self::Object => b == b'{',
            Self::Array => b == b'[',
            Self::String => b == b'"',
            Self::Number => b == b'-' || b.is_ascii_digit(),
            Self::Boolean => b == b't' || b == b'f',
            Self::Null => b == b'n',
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Utf8State {
    Ready,
    NeedCont { rem: u8, min_next: u8, max_next: u8 },
}

#[derive(Debug, Clone)]
pub struct JsonGrammarState {
    root_kind: JsonRootKind,
    lex: LexState,
    utf8: Utf8State,
    stack: Vec<ContainerKind>,
    root_started: bool,
    root_done: bool,
}

impl JsonGrammarState {
    pub fn new(require_root_object: bool) -> Self {
        Self::with_root(if require_root_object {
            JsonRootKind::Object
        } else {
            JsonRootKind::Any
        })
    }

    pub fn with_root(root_kind: JsonRootKind) -> Self {
        Self {
            root_kind,
            lex: LexState::ExpectValue,
            utf8: Utf8State::Ready,
            stack: Vec::new(),
            root_started: false,
            root_done: false,
        }
    }

    pub fn is_complete(&self) -> bool {
        if self.root_done && self.stack.is_empty() {
            return true;
        }
        // Complete if a root primitive number finished and stack is empty
        self.stack.is_empty()
            && matches!(
                self.lex,
                LexState::NumberZero
                    | LexState::NumberInt
                    | LexState::NumberFrac
                    | LexState::NumberExp
                    | LexState::DoneValue
            )
    }

    fn is_ws(b: u8) -> bool {
        matches!(b, b' ' | b'\t' | b'\r' | b'\n')
    }

    fn finish_value(&mut self) {
        if let Some(top) = self.stack.last_mut() {
            match top {
                ContainerKind::ObjectColon => {
                    *top = ContainerKind::ObjectAfterValue;
                    self.lex = LexState::DoneValue;
                }
                ContainerKind::ArrayStart | ContainerKind::ArrayNeedValue => {
                    *top = ContainerKind::ArrayAfterValue;
                    self.lex = LexState::DoneValue;
                }
                _ => {
                    self.lex = LexState::DoneValue;
                }
            }
        } else {
            self.root_done = true;
            self.lex = LexState::DoneValue;
        }
    }

    /// Atomically advances the grammar by `bytes`. On failure, `self` is left
    /// completely unchanged so partial multi-byte tokens cannot corrupt state.
    pub fn advance_bytes(&mut self, bytes: &[u8]) -> bool {
        let mut next = self.clone();
        for &b in bytes {
            if next.step_byte(b).is_err() {
                return false;
            }
        }
        *self = next;
        true
    }

    fn step_byte(&mut self, b: u8) -> Result<(), ()> {
        if self.root_done {
            return if Self::is_ws(b) { Ok(()) } else { Err(()) };
        }

        // First handle active string/number/literal lexing states.
        match self.lex {
            LexState::InString => {
                match self.utf8 {
                    Utf8State::NeedCont {
                        rem,
                        min_next,
                        max_next,
                    } => {
                        if !(min_next..=max_next).contains(&b) {
                            return Err(());
                        }
                        self.utf8 = if rem <= 1 {
                            Utf8State::Ready
                        } else {
                            Utf8State::NeedCont {
                                rem: rem - 1,
                                min_next: 0x80,
                                max_next: 0xBF,
                            }
                        };
                        return Ok(());
                    }
                    Utf8State::Ready => {}
                }
                if b == b'"' {
                    // Either an object key or a string value.
                    if matches!(
                        self.stack.last(),
                        Some(ContainerKind::ObjectStart | ContainerKind::ObjectNeedKey)
                    ) {
                        *self.stack.last_mut().unwrap() = ContainerKind::ObjectAfterKey;
                        self.lex = LexState::DoneValue;
                    } else {
                        self.finish_value();
                    }
                    return Ok(());
                } else if b == b'\\' {
                    self.lex = LexState::InStringEscape;
                    return Ok(());
                } else if b < 0x20 {
                    return Err(());
                } else if b < 0x80 {
                    return Ok(());
                } else if (0xC2..=0xDF).contains(&b) {
                    self.utf8 = Utf8State::NeedCont {
                        rem: 1,
                        min_next: 0x80,
                        max_next: 0xBF,
                    };
                    return Ok(());
                } else if b == 0xE0 {
                    self.utf8 = Utf8State::NeedCont {
                        rem: 2,
                        min_next: 0xA0,
                        max_next: 0xBF,
                    };
                    return Ok(());
                } else if (0xE1..=0xEC).contains(&b) || (0xEE..=0xEF).contains(&b) {
                    self.utf8 = Utf8State::NeedCont {
                        rem: 2,
                        min_next: 0x80,
                        max_next: 0xBF,
                    };
                    return Ok(());
                } else if b == 0xED {
                    // Reject UTF-16 surrogate halves U+D800..=U+DFFF
                    self.utf8 = Utf8State::NeedCont {
                        rem: 2,
                        min_next: 0x80,
                        max_next: 0x9F,
                    };
                    return Ok(());
                } else if b == 0xF0 {
                    self.utf8 = Utf8State::NeedCont {
                        rem: 3,
                        min_next: 0x90,
                        max_next: 0xBF,
                    };
                    return Ok(());
                } else if (0xF1..=0xF3).contains(&b) {
                    self.utf8 = Utf8State::NeedCont {
                        rem: 3,
                        min_next: 0x80,
                        max_next: 0xBF,
                    };
                    return Ok(());
                } else if b == 0xF4 {
                    self.utf8 = Utf8State::NeedCont {
                        rem: 3,
                        min_next: 0x80,
                        max_next: 0x8F,
                    };
                    return Ok(());
                } else {
                    return Err(());
                }
            }
            LexState::InStringEscape => {
                if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                    self.lex = LexState::InString;
                    return Ok(());
                } else if b == b'u' {
                    self.lex = LexState::InStringUnicode(4);
                    return Ok(());
                } else {
                    return Err(());
                }
            }
            LexState::InStringUnicode(rem) => {
                if b.is_ascii_hexdigit() {
                    self.lex = if rem <= 1 {
                        LexState::InString
                    } else {
                        LexState::InStringUnicode(rem - 1)
                    };
                    return Ok(());
                } else {
                    return Err(());
                }
            }
            LexState::NumberSign => {
                if b == b'0' {
                    self.lex = LexState::NumberZero;
                    return Ok(());
                } else if (b'1'..=b'9').contains(&b) {
                    self.lex = LexState::NumberInt;
                    return Ok(());
                } else {
                    return Err(());
                }
            }
            LexState::NumberZero => {
                if b == b'.' {
                    self.lex = LexState::NumberFracStart;
                    return Ok(());
                } else if b == b'e' || b == b'E' {
                    self.lex = LexState::NumberExpSign;
                    return Ok(());
                } else {
                    self.finish_value();
                    return self.step_byte(b);
                }
            }
            LexState::NumberInt => {
                if b.is_ascii_digit() {
                    return Ok(());
                } else if b == b'.' {
                    self.lex = LexState::NumberFracStart;
                    return Ok(());
                } else if b == b'e' || b == b'E' {
                    self.lex = LexState::NumberExpSign;
                    return Ok(());
                } else {
                    self.finish_value();
                    return self.step_byte(b);
                }
            }
            LexState::NumberFracStart => {
                if b.is_ascii_digit() {
                    self.lex = LexState::NumberFrac;
                    return Ok(());
                } else {
                    return Err(());
                }
            }
            LexState::NumberFrac => {
                if b.is_ascii_digit() {
                    return Ok(());
                } else if b == b'e' || b == b'E' {
                    self.lex = LexState::NumberExpSign;
                    return Ok(());
                } else {
                    self.finish_value();
                    return self.step_byte(b);
                }
            }
            LexState::NumberExpSign => {
                if b == b'+' || b == b'-' {
                    self.lex = LexState::NumberExpStart;
                    return Ok(());
                } else if b.is_ascii_digit() {
                    self.lex = LexState::NumberExp;
                    return Ok(());
                } else {
                    return Err(());
                }
            }
            LexState::NumberExpStart => {
                if b.is_ascii_digit() {
                    self.lex = LexState::NumberExp;
                    return Ok(());
                } else {
                    return Err(());
                }
            }
            LexState::NumberExp => {
                if b.is_ascii_digit() {
                    return Ok(());
                } else {
                    self.finish_value();
                    return self.step_byte(b);
                }
            }
            LexState::LiteralTrue(idx) => {
                let target = b"true";
                if b == target[idx as usize] {
                    if idx + 1 == 4 {
                        self.finish_value();
                    } else {
                        self.lex = LexState::LiteralTrue(idx + 1);
                    }
                    return Ok(());
                } else {
                    return Err(());
                }
            }
            LexState::LiteralFalse(idx) => {
                let target = b"false";
                if b == target[idx as usize] {
                    if idx + 1 == 5 {
                        self.finish_value();
                    } else {
                        self.lex = LexState::LiteralFalse(idx + 1);
                    }
                    return Ok(());
                } else {
                    return Err(());
                }
            }
            LexState::LiteralNull(idx) => {
                let target = b"null";
                if b == target[idx as usize] {
                    if idx + 1 == 4 {
                        self.finish_value();
                    } else {
                        self.lex = LexState::LiteralNull(idx + 1);
                    }
                    return Ok(());
                } else {
                    return Err(());
                }
            }
            LexState::ExpectValue | LexState::DoneValue => {}
        }

        // Structural whitespace is always allowed between JSON tokens.
        if Self::is_ws(b) {
            return Ok(());
        }

        // Structural transitions based on container stack.
        match self.stack.last().copied() {
            Some(ContainerKind::ObjectStart) => match b {
                b'"' => {
                    self.lex = LexState::InString;
                    Ok(())
                }
                b'}' => {
                    self.stack.pop();
                    self.finish_value();
                    Ok(())
                }
                _ => Err(()),
            },
            Some(ContainerKind::ObjectNeedKey) => match b {
                b'"' => {
                    self.lex = LexState::InString;
                    Ok(())
                }
                _ => Err(()),
            },
            Some(ContainerKind::ObjectAfterKey) => match b {
                b':' => {
                    *self.stack.last_mut().unwrap() = ContainerKind::ObjectColon;
                    self.lex = LexState::ExpectValue;
                    Ok(())
                }
                _ => Err(()),
            },
            Some(ContainerKind::ObjectAfterValue) => match b {
                b',' => {
                    *self.stack.last_mut().unwrap() = ContainerKind::ObjectNeedKey;
                    self.lex = LexState::ExpectValue;
                    Ok(())
                }
                b'}' => {
                    self.stack.pop();
                    self.finish_value();
                    Ok(())
                }
                _ => Err(()),
            },
            Some(ContainerKind::ArrayAfterValue) => match b {
                b',' => {
                    *self.stack.last_mut().unwrap() = ContainerKind::ArrayNeedValue;
                    self.lex = LexState::ExpectValue;
                    Ok(())
                }
                b']' => {
                    self.stack.pop();
                    self.finish_value();
                    Ok(())
                }
                _ => Err(()),
            },
            Some(ContainerKind::ArrayStart) if b == b']' => {
                self.stack.pop();
                self.finish_value();
                Ok(())
            }
            _ => {
                // Expecting a value (at root, after ObjectColon, ArrayStart, or ArrayNeedValue).
                if !self.root_started {
                    if !self.root_kind.allows_first_byte(b) {
                        return Err(());
                    }
                    self.root_started = true;
                }
                match b {
                    b'{' => {
                        if self.stack.len() >= 32 {
                            return Err(());
                        }
                        self.stack.push(ContainerKind::ObjectStart);
                        self.lex = LexState::ExpectValue;
                        Ok(())
                    }
                    b'[' => {
                        if self.stack.len() >= 32 {
                            return Err(());
                        }
                        self.stack.push(ContainerKind::ArrayStart);
                        self.lex = LexState::ExpectValue;
                        Ok(())
                    }
                    b'"' => {
                        self.lex = LexState::InString;
                        Ok(())
                    }
                    b'-' => {
                        self.lex = LexState::NumberSign;
                        Ok(())
                    }
                    b'0' => {
                        self.lex = LexState::NumberZero;
                        Ok(())
                    }
                    b'1'..=b'9' => {
                        self.lex = LexState::NumberInt;
                        Ok(())
                    }
                    b't' => {
                        self.lex = LexState::LiteralTrue(1);
                        Ok(())
                    }
                    b'f' => {
                        self.lex = LexState::LiteralFalse(1);
                        Ok(())
                    }
                    b'n' => {
                        self.lex = LexState::LiteralNull(1);
                        Ok(())
                    }
                    _ => Err(()),
                }
            }
        }
    }

    fn allowed_first_bytes(&self) -> Vec<u8> {
        if self.root_done {
            return vec![b' ', b'\t', b'\r', b'\n'];
        }
        match self.lex {
            LexState::InStringEscape => {
                vec![b'"', b'\\', b'/', b'b', b'f', b'n', b'r', b't', b'u']
            }
            LexState::InStringUnicode(_) => {
                let mut v = Vec::with_capacity(22);
                v.extend(b'0'..=b'9');
                v.extend(b'a'..=b'f');
                v.extend(b'A'..=b'F');
                v
            }
            LexState::NumberSign => (b'0'..=b'9').collect(),
            LexState::NumberFracStart | LexState::NumberExpStart => (b'0'..=b'9').collect(),
            LexState::NumberExpSign => {
                let mut v: Vec<u8> = (b'0'..=b'9').collect();
                v.push(b'+');
                v.push(b'-');
                v
            }
            LexState::LiteralTrue(i) => vec![b"true"[i as usize]],
            LexState::LiteralFalse(i) => vec![b"false"[i as usize]],
            LexState::LiteralNull(i) => vec![b"null"[i as usize]],
            LexState::NumberZero
            | LexState::NumberInt
            | LexState::NumberFrac
            | LexState::NumberExp => {
                let mut v = vec![b' ', b'\t', b'\r', b'\n', b',', b'}', b']'];
                if matches!(self.lex, LexState::NumberZero | LexState::NumberInt) {
                    v.push(b'.');
                }
                if !matches!(self.lex, LexState::NumberExp) {
                    v.push(b'e');
                    v.push(b'E');
                }
                if !matches!(self.lex, LexState::NumberZero) {
                    v.extend(b'0'..=b'9');
                }
                v
            }
            LexState::InString => Vec::new(), // Handled via fast string_body_safe path
            LexState::ExpectValue | LexState::DoneValue => {
                let mut v = vec![b' ', b'\t', b'\r', b'\n'];
                match self.stack.last().copied() {
                    Some(ContainerKind::ObjectStart) => {
                        v.push(b'"');
                        v.push(b'}');
                    }
                    Some(ContainerKind::ObjectNeedKey) => {
                        v.push(b'"');
                    }
                    Some(ContainerKind::ObjectAfterKey) => {
                        v.push(b':');
                    }
                    Some(ContainerKind::ObjectAfterValue) => {
                        v.push(b',');
                        v.push(b'}');
                    }
                    Some(ContainerKind::ArrayAfterValue) => {
                        v.push(b',');
                        v.push(b']');
                    }
                    Some(ContainerKind::ArrayStart) => {
                        v.extend_from_slice(b"]{[\"-tfn");
                        v.extend(b'0'..=b'9');
                    }
                    _ => {
                        if !self.root_started {
                            match self.root_kind {
                                JsonRootKind::Object => v.push(b'{'),
                                JsonRootKind::Array => v.push(b'['),
                                JsonRootKind::String => v.push(b'"'),
                                JsonRootKind::Number => {
                                    v.push(b'-');
                                    v.extend(b'0'..=b'9');
                                }
                                JsonRootKind::Boolean => v.extend_from_slice(b"tf"),
                                JsonRootKind::Null => v.push(b'n'),
                                JsonRootKind::Any => {
                                    v.extend_from_slice(b"{[\"-tfn");
                                    v.extend(b'0'..=b'9');
                                }
                            }
                        } else {
                            v.extend_from_slice(b"{[\"-tfn");
                            v.extend(b'0'..=b'9');
                        }
                    }
                }
                v
            }
        }
    }
}

/// Precomputed vocabulary index for fast GPU logit-mask computation.
pub struct JsonGrammarVocab {
    vocab_size: usize,
    mask_words: usize,
    eos_token_id: u32,
    token_bytes: Vec<Option<Box<[u8]>>>,
    /// Complete valid UTF-8 tokens containing no control chars, quotes, or backslashes.
    string_body_safe_mask: Vec<u32>,
    /// Tokens containing quotes/backslashes OR starting mid-UTF-8 or ending mid-UTF-8.
    string_special_tokens: Vec<u32>,
    /// Subset of tokens whose first byte is a UTF-8 continuation byte (`0x80..=0xBF`).
    utf8_cont_tokens: Vec<u32>,
    tokens_by_first_byte: [Vec<u32>; 128],
}

impl JsonGrammarVocab {
    pub fn from_tokenizer(
        tokenizer: &Lfm2Tokenizer,
        vocab_size: usize,
        eos_token_id: u32,
    ) -> Result<Self> {
        ensure!(vocab_size > 0, "vocab_size must be positive");
        let mask_words = vocab_size.div_ceil(32);
        let mut token_bytes = vec![None; vocab_size];
        let mut string_body_safe_mask = vec![0u32; mask_words];
        let mut string_special_tokens = Vec::new();
        let mut utf8_cont_tokens = Vec::new();
        let mut tokens_by_first_byte: [Vec<u32>; 128] = std::array::from_fn(|_| Vec::new());

        let raw_vocab = tokenizer.decode_vocab_bytes_for_grammar(vocab_size);
        for (id, maybe_bytes) in raw_vocab.into_iter().enumerate() {
            let tid = id as u32;
            let Some(bytes) = maybe_bytes else {
                continue;
            };
            if bytes.is_empty() {
                continue;
            }
            let is_complete_utf8 = std::str::from_utf8(&bytes).is_ok();
            let has_ctrl = bytes.iter().any(|&b| b < 0x20);
            let has_quote_or_bs = bytes.iter().any(|&b| b == b'"' || b == b'\\');
            if is_complete_utf8 && !has_ctrl && !has_quote_or_bs {
                string_body_safe_mask[id >> 5] |= 1u32 << (id & 31);
            } else if bytes[0] >= 0x80 && bytes[0] <= 0xBF {
                utf8_cont_tokens.push(tid);
            } else if !has_ctrl || has_quote_or_bs {
                string_special_tokens.push(tid);
            }
            if bytes[0] < 128 {
                tokens_by_first_byte[bytes[0] as usize].push(tid);
            }
            token_bytes[id] = Some(bytes.into_boxed_slice());
        }

        Ok(Self {
            vocab_size,
            mask_words,
            eos_token_id,
            token_bytes,
            string_body_safe_mask,
            string_special_tokens,
            utf8_cont_tokens,
            tokens_by_first_byte,
        })
    }

    pub fn mask_words(&self) -> usize {
        self.mask_words
    }

    pub fn advance_token(&self, state: &mut JsonGrammarState, token: u32) -> bool {
        if token == self.eos_token_id {
            return state.is_complete();
        }
        let Some(Some(bytes)) = self.token_bytes.get(token as usize) else {
            return false;
        };
        state.advance_bytes(bytes)
    }

    /// Populates `out_mask` (length >= `mask_words`) with the exact set of
    /// allowed token IDs for `state`.
    pub fn fill_allowed_mask(&self, state: &JsonGrammarState, out_mask: &mut [u32]) {
        debug_assert!(out_mask.len() >= self.mask_words);
        let mask = &mut out_mask[..self.mask_words];

        if state.lex == LexState::InString {
            if state.utf8 == Utf8State::Ready {
                mask.copy_from_slice(&self.string_body_safe_mask);
                for &tid in &self.string_special_tokens {
                    if let Some(Some(bytes)) = self.token_bytes.get(tid as usize) {
                        let mut trial = state.clone();
                        if trial.advance_bytes(bytes) {
                            let idx = tid as usize;
                            mask[idx >> 5] |= 1u32 << (idx & 31);
                        }
                    }
                }
            } else {
                mask.fill(0);
                for &tid in &self.utf8_cont_tokens {
                    if let Some(Some(bytes)) = self.token_bytes.get(tid as usize) {
                        let mut trial = state.clone();
                        if trial.advance_bytes(bytes) {
                            let idx = tid as usize;
                            mask[idx >> 5] |= 1u32 << (idx & 31);
                        }
                    }
                }
            }
            return;
        }

        mask.fill(0);
        if state.is_complete() {
            let eos = self.eos_token_id as usize;
            if eos < self.vocab_size {
                mask[eos >> 5] |= 1u32 << (eos & 31);
            }
        }

        let allowed_first = state.allowed_first_bytes();
        for b in allowed_first {
            if (b as usize) >= 128 {
                continue;
            }
            for &tid in &self.tokens_by_first_byte[b as usize] {
                if let Some(Some(bytes)) = self.token_bytes.get(tid as usize) {
                    let mut trial = state.clone();
                    if trial.advance_bytes(bytes) {
                        let idx = tid as usize;
                        mask[idx >> 5] |= 1u32 << (idx & 31);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn json_pda_accepts_valid_json_and_rejects_markdown_or_invalid() {
        let mut pda = JsonGrammarState::new(true);
        assert!(!pda.advance_bytes(b"```json"));
        assert!(!pda.advance_bytes(b"[1, 2]")); // root object required

        let mut pda = JsonGrammarState::new(true);
        let sample = br#"{"name": "LFM2.5", "score": -12.5e2, "ok": true, "tags": ["a", null]}"#;
        for chunk in sample.chunks(3) {
            assert!(
                pda.advance_bytes(chunk),
                "failed on chunk {:?}",
                std::str::from_utf8(chunk)
            );
        }
        assert!(pda.is_complete());
        assert!(!pda.advance_bytes(b" trailing"));
        assert!(pda.advance_bytes(b"  \n"));
    }

    #[test]
    fn schema_validator_enforces_types_required_enum_and_rejects_unsupported() {
        let schema = json!({
            "type": "object",
            "properties": {
                "city": { "type": "string", "minLength": 2 },
                "population": { "type": "integer", "minimum": 1 },
                "tier": { "enum": ["A", "B"] }
            },
            "required": ["city", "population"],
            "additionalProperties": false
        });
        assert!(validate_schema_supported(&schema).is_ok());
        assert!(
            validate_json_against_schema(
                &json!({"city": "Hanoi", "population": 8000000, "tier": "A"}),
                &schema
            )
            .is_ok()
        );
        assert!(validate_json_against_schema(&json!({"city": "Hanoi"}), &schema).is_err());
        assert!(
            validate_json_against_schema(
                &json!({"city": "Hanoi", "population": 100, "extra": 1}),
                &schema
            )
            .is_err()
        );
        assert!(
            validate_json_against_schema(&json!({"city": "H", "population": 100}), &schema)
                .is_err()
        );
        assert!(
            validate_json_against_schema(
                &json!({"city": "Hanoi", "population": 100, "tier": "C"}),
                &schema
            )
            .is_err()
        );

        let unsupported = json!({"type": "object", "$ref": "#/defs/foo"});
        assert!(validate_schema_supported(&unsupported).is_err());

        // Strict allowlist rejects keywords outside supported subset (not just 12-item denylist).
        assert!(validate_schema_supported(&json!({"type": "number", "multipleOf": 2})).is_err());
        assert!(validate_schema_supported(&json!({"type": "string", "format": "email"})).is_err());
        assert!(validate_schema_supported(&json!({"type": "array", "uniqueItems": true})).is_err());
        assert!(
            validate_schema_supported(&json!({"type": "array", "items": [{"type": "string"}]}))
                .is_err()
        );
        assert!(
            validate_schema_supported(&json!({"type": "number", "exclusiveMinimum": true}))
                .is_err()
        );
        assert!(validate_schema_supported(&json!({"type": "bogus"})).is_err());
        assert!(validate_schema_supported(&json!({"type": "string", "nullable": true})).is_err());
        // Boolean sub-schemas are allowed and match validator behavior.
        assert!(
            validate_schema_supported(&json!({"type": "object", "properties": {"x": true}}))
                .is_ok()
        );

        // Root inference handles schemas without top-level "type".
        assert_eq!(
            JsonRootKind::from_schema(Some(&json!({"const": 42}))),
            JsonRootKind::Number
        );
        assert_eq!(
            JsonRootKind::from_schema(Some(&json!({"enum": ["A", "B"]}))),
            JsonRootKind::String
        );
        assert_eq!(
            JsonRootKind::from_schema(Some(
                &json!({"anyOf": [{"type": "array"}, {"type": "string"}]})
            )),
            JsonRootKind::Any
        );
        assert_eq!(
            JsonRootKind::from_schema(Some(&json!({"properties": {"a": {"type": "string"}}}))),
            JsonRootKind::Object
        );
    }

    #[test]
    fn json_pda_supports_split_multibyte_utf8_and_rejects_invalid_utf8_or_partial_mutation() {
        // Vietnamese + 4-byte emoji split across individual bytes inside a JSON string
        let sample = "{\"msg\": \"Hà Nội 🚀\"}".as_bytes();
        let mut pda = JsonGrammarState::new(true);
        for &b in sample {
            assert!(pda.advance_bytes(&[b]), "valid UTF-8 byte {b:#x} failed");
        }
        assert!(pda.is_complete());

        // Closing quote mid-UTF-8 character must be rejected AND leave state unchanged (atomic).
        let mut pda = JsonGrammarState::new(true);
        assert!(pda.advance_bytes(b"{\"k\":\""));
        // Lead byte of 3-byte UTF-8 sequence 'ộ' (0xE1 0xBB 0x99)
        assert!(pda.advance_bytes(&[0xE1]));
        assert!(!pda.advance_bytes(b"\"}")); // closing quote rejected!
        assert!(!pda.advance_bytes(&[0xBB, b'"'])); // partial rejected atomically!
        // State is STILL waiting for the 2nd & 3rd continuation bytes of 0xE1:
        assert!(pda.advance_bytes(&[0xBB, 0x99]));
        assert!(pda.advance_bytes(b"\"}"));
        assert!(pda.is_complete());

        // Overlong / surrogate UTF-8 rejected.
        let mut pda = JsonGrammarState::new(true);
        assert!(pda.advance_bytes(b"{\"k\":\""));
        assert!(!pda.advance_bytes(&[0xC0, 0xAF])); // overlong '/'
        assert!(!pda.advance_bytes(&[0xED, 0xA0, 0x80])); // UTF-16 surrogate
    }
}
