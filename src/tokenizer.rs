use std::path::Path;

use anyhow::{Context as _, Result};
use tokenizers::Tokenizer;

#[derive(Clone)]
pub struct Lfm2Tokenizer {
    inner: Tokenizer,
}

impl Lfm2Tokenizer {
    pub fn from_model_dir(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("tokenizer.json");
        let inner = Tokenizer::from_file(&path)
            .map_err(|error| anyhow::anyhow!(error.to_string()))
            .with_context(|| format!("failed to load {}", path.display()))?;
        Ok(Self { inner })
    }

    pub fn encode_user_prompt(&self, prompt: &str) -> Result<Vec<u32>> {
        let formatted =
            format!("<|startoftext|><|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
        let encoding = self
            .inner
            .encode(formatted, false)
            .map_err(|error| anyhow::anyhow!(error.to_string()))
            .context("failed to tokenize prompt")?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Tokenizes a raw completion prompt (`/v1/completions`, `/api/generate`),
    /// prepending `<|startoftext|>` unless already present, matching
    /// `tokenizer_config.json` (`add_bos_token: true`).
    pub fn encode_completion_prompt(&self, prompt: &str) -> Result<Vec<u32>> {
        if prompt.starts_with("<|startoftext|>") {
            self.encode_text(prompt)
        } else {
            let formatted = format!("<|startoftext|>{prompt}");
            self.encode_text(&formatted)
        }
    }

    pub fn encode_text(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .inner
            .encode(text, false)
            .map_err(|error| anyhow::anyhow!(error.to_string()))
            .context("failed to tokenize corpus text")?;
        Ok(encoding.get_ids().to_vec())
    }

    pub fn encode_chat_prompt(&self, messages: &[ChatMessage]) -> Result<Vec<u32>> {
        let mut formatted = String::from("<|startoftext|>");
        for message in messages {
            formatted.push_str("<|im_start|>");
            formatted.push_str(&message.role);
            formatted.push('\n');
            formatted.push_str(&message.text());
            formatted.push_str("<|im_end|>\n");
        }
        formatted.push_str("<|im_start|>assistant\n");
        let encoding = self
            .inner
            .encode(formatted, false)
            .map_err(|error| anyhow::anyhow!(error.to_string()))
            .context("failed to tokenize chat prompt")?;
        Ok(encoding.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.inner
            .decode(ids, true)
            .map_err(|error| anyhow::anyhow!(error.to_string()))
            .context("failed to decode generated tokens")
    }

    pub fn decode_single_token_for_grammar(&self, id: u32) -> Option<String> {
        // Skip special tokens (e.g., <|im_end|>, <|endoftext|>) so grammar masks
        // only allow real text tokens (plus explicit EOS when complete).
        if self.inner.get_added_tokens_decoder().contains_key(&id) {
            return None;
        }
        self.inner.decode(&[id], false).ok()
    }

    /// Decodes the raw byte pieces of all non-special tokens in `0..vocab_size`
    /// in a single pass, fetching the added-token map once instead of per-ID.
    pub fn decode_vocab_bytes_for_grammar(&self, vocab_size: usize) -> Vec<Option<Vec<u8>>> {
        let added = self.inner.get_added_tokens_decoder();
        let mut result = Vec::with_capacity(vocab_size);
        for id in 0..vocab_size {
            let tid = id as u32;
            if added.contains_key(&tid) {
                result.push(None);
                continue;
            }
            if let Some(piece) = self.inner.id_to_token(tid)
                && let Some(bytes) = decode_gpt2_byte_level_piece(&piece)
            {
                result.push(Some(bytes));
                continue;
            }
            let fallback = self
                .inner
                .decode(&[tid], false)
                .ok()
                .filter(|s| !s.is_empty() && !s.contains('\u{FFFD}'))
                .map(String::into_bytes);
            result.push(fallback);
        }
        result
    }

    /// Returns the exact raw UTF-8/byte piece represented by a non-special BPE
    /// token, preserving partial multi-byte UTF-8 pieces for byte-level BPE
    /// vocabularies (such as LFM2.5's GPT-2 `ByteLevel` decoder).
    #[cfg(test)]
    pub fn decode_single_token_bytes_for_grammar(&self, id: u32) -> Option<Vec<u8>> {
        if self.inner.get_added_tokens_decoder().contains_key(&id) {
            return None;
        }
        if let Some(piece) = self.inner.id_to_token(id)
            && let Some(bytes) = decode_gpt2_byte_level_piece(&piece)
        {
            return Some(bytes);
        }
        let decoded = self.inner.decode(&[id], false).ok()?;
        if decoded.is_empty() || decoded.contains('\u{FFFD}') {
            return None;
        }
        Some(decoded.into_bytes())
    }
}

/// Inverse of the standard GPT-2 `ByteLevel` `bytes_to_unicode()` bijection.
fn decode_gpt2_byte_level_piece(piece: &str) -> Option<Vec<u8>> {
    if piece.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(piece.len());
    for ch in piece.chars() {
        let code = ch as u32;
        let byte = if (33..=126).contains(&code)
            || (161..=172).contains(&code)
            || (174..=255).contains(&code)
        {
            code as u8
        } else if (256..324).contains(&code) {
            let offset = (code - 256) as usize;
            if offset < 33 {
                offset as u8
            } else if offset < 33 + 34 {
                (127 + (offset - 33)) as u8
            } else {
                173u8
            }
        } else {
            return None;
        };
        out.push(byte);
    }
    Some(out)
}

/// Sliding-window incremental detokenizer that achieves O(1) work per token
/// (instead of O(N^2) full-sequence re-decoding) while preserving exact byte-
/// level UTF-8, multi-byte character, BPE spacing, and stop-string semantics.
pub struct IncrementalDecoder {
    tokens: Vec<u32>,
    prefix_offset: usize,
    read_offset: usize,
    pending_text: String,
    emitted_bytes: usize,
    stop_words: Vec<String>,
    max_stop_bytes: usize,
    stopped: bool,
}

impl IncrementalDecoder {
    pub fn new(stop_words: Vec<String>) -> Self {
        let max_stop_bytes = stop_words
            .iter()
            .filter(|w| !w.is_empty())
            .map(String::len)
            .max()
            .unwrap_or(0);
        Self {
            tokens: Vec::new(),
            prefix_offset: 0,
            read_offset: 0,
            pending_text: String::new(),
            emitted_bytes: 0,
            stop_words,
            max_stop_bytes,
            stopped: false,
        }
    }

    pub fn token_count(&self) -> usize {
        self.tokens.len()
    }

    pub fn stopped(&self) -> bool {
        self.stopped
    }

    /// Pushes one generated token and returns the newly safe-to-emit UTF-8 delta
    /// (if any). Returns `Ok(None)` when holding bytes for multi-byte UTF-8 or
    /// partial stop-string prefixes.
    pub fn push(&mut self, tokenizer: &Lfm2Tokenizer, token: u32) -> Result<Option<String>> {
        if self.stopped {
            return Ok(None);
        }
        self.tokens.push(token);

        let prefix_text = if self.read_offset > self.prefix_offset {
            tokenizer.decode(&self.tokens[self.prefix_offset..self.read_offset])?
        } else {
            String::new()
        };
        let new_text = tokenizer.decode(&self.tokens[self.prefix_offset..])?;

        if new_text.ends_with('\u{FFFD}') {
            // Incomplete multi-byte UTF-8 sequence spanning tokens: wait for next token.
            return Ok(None);
        }

        if new_text.len() > prefix_text.len() && new_text.starts_with(&prefix_text) {
            let delta = &new_text[prefix_text.len()..];
            self.pending_text.push_str(delta);
            // Keep a small context anchor (last 1-2 tokens) so leading-space BPE
            // tokens decode identically to full-sequence decoding.
            self.prefix_offset = self.read_offset;
            self.read_offset = self.tokens.len();
        } else if new_text != prefix_text {
            // Rare BPE normalization rewrite across token boundary: reconcile against
            // full-sequence decode up to `read_offset` vs current length and always
            // advance `read_offset` so streaming can never permanently stall.
            let full_prev = if self.read_offset > 0 {
                tokenizer.decode(&self.tokens[..self.read_offset])?
            } else {
                String::new()
            };
            let full_now = tokenizer.decode(&self.tokens)?;
            if full_now.len() > full_prev.len() && full_now.starts_with(&full_prev) {
                self.pending_text.push_str(&full_now[full_prev.len()..]);
            } else {
                // Find the longest shared UTF-8 char boundary prefix and emit the new suffix.
                let common = full_prev
                    .char_indices()
                    .zip(full_now.char_indices())
                    .take_while(|((_, a), (_, b))| a == b)
                    .last()
                    .map(|((idx, ch), _)| idx + ch.len_utf8())
                    .unwrap_or(0);
                if common < full_now.len() {
                    self.pending_text.push_str(&full_now[common..]);
                }
            }
            self.prefix_offset = self.read_offset;
            self.read_offset = self.tokens.len();
        }

        Ok(self.drain_safe_delta())
    }

    /// Flushes any remaining buffered text after generation finishes, stripping
    /// trailing ChatML special tokens or incomplete replacement characters.
    pub fn finish(&mut self, tokenizer: &Lfm2Tokenizer) -> Result<Option<String>> {
        if self.stopped {
            return Ok(None);
        }
        if self.read_offset < self.tokens.len() {
            let prefix_text = if self.read_offset > self.prefix_offset {
                tokenizer.decode(&self.tokens[self.prefix_offset..self.read_offset])?
            } else {
                String::new()
            };
            let new_text = tokenizer.decode(&self.tokens[self.prefix_offset..])?;
            if new_text.len() > prefix_text.len() && new_text.starts_with(&prefix_text) {
                self.pending_text.push_str(&new_text[prefix_text.len()..]);
            }
            self.read_offset = self.tokens.len();
        }

        if let Some(delta) = self.drain_safe_delta() {
            let mut out = delta;
            if !self.stopped
                && let Some(tail) = self.flush_remaining_tail()
            {
                out.push_str(&tail);
            }
            return Ok(if out.is_empty() { None } else { Some(out) });
        }
        Ok(self.flush_remaining_tail())
    }

    fn drain_safe_delta(&mut self) -> Option<String> {
        if self.pending_text.is_empty() {
            return None;
        }
        if !self.stop_words.is_empty() {
            let mut earliest: Option<usize> = None;
            for word in &self.stop_words {
                if word.is_empty() {
                    continue;
                }
                if let Some(pos) = self.pending_text.find(word.as_str()) {
                    earliest = Some(earliest.map_or(pos, |cur| cur.min(pos)));
                }
            }
            if let Some(pos) = earliest {
                let emit = self.pending_text[..pos].to_string();
                self.pending_text.clear();
                self.emitted_bytes += emit.len();
                self.stopped = true;
                return if emit.is_empty() { None } else { Some(emit) };
            }

            // Hold back the longest suffix matching any stop-word prefix.
            let mut hold = 0usize;
            for word in &self.stop_words {
                if word.is_empty() {
                    continue;
                }
                for (idx, ch) in word.char_indices() {
                    let prefix_len = idx + ch.len_utf8();
                    if prefix_len <= self.pending_text.len()
                        && self.pending_text.ends_with(&word[..prefix_len])
                    {
                        hold = hold.max(prefix_len);
                    }
                }
            }
            let safe_len = self.pending_text.len().saturating_sub(hold);
            // Snap `safe_len` to a valid UTF-8 char boundary.
            let mut cut = safe_len;
            while cut > 0 && !self.pending_text.is_char_boundary(cut) {
                cut -= 1;
            }
            if cut == 0 {
                return None;
            }
            let emit = self.pending_text[..cut].to_string();
            self.pending_text.drain(..cut);
            self.emitted_bytes += emit.len();
            return Some(emit);
        }

        // No stop words: special tokens are skipped by `decode(ids, true)`, so emit all!
        let _ = self.max_stop_bytes;
        let emit = std::mem::take(&mut self.pending_text);
        self.emitted_bytes += emit.len();
        Some(emit)
    }

    fn flush_remaining_tail(&mut self) -> Option<String> {
        if self.pending_text.is_empty() {
            return None;
        }
        let mut cleaned = self.pending_text.as_str();
        for special in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(stripped) = cleaned.strip_suffix(special) {
                cleaned = stripped;
            }
        }
        while let Some(stripped) = cleaned.strip_suffix('\u{FFFD}') {
            cleaned = stripped;
        }
        let out = cleaned.to_string();
        self.pending_text.clear();
        self.emitted_bytes += out.len();
        if out.is_empty() { None } else { Some(out) }
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

impl MessageContent {
    pub fn text(&self) -> String {
        match self {
            Self::Text(text) => text.clone(),
            Self::Parts(parts) => {
                let mut full = String::new();
                for part in parts {
                    if let ContentPart::Text { text } = part {
                        full.push_str(text);
                    }
                }
                full
            }
        }
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
#[serde(tag = "type")]
pub enum ContentPart {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(other)]
    Other,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: MessageContent,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: MessageContent::Text(content.into()),
            name: None,
        }
    }

    pub fn text(&self) -> String {
        self.content.text()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_message_content_deserialization() {
        let msg_constructed = ChatMessage::new("user", "constructed");
        assert_eq!(msg_constructed.role, "user");
        assert_eq!(msg_constructed.text(), "constructed");

        let json_str = r#"{"role":"user","content":"hello"}"#;
        let msg: ChatMessage = serde_json::from_str(json_str).unwrap();
        assert_eq!(msg.role, "user");
        assert_eq!(msg.text(), "hello");

        let json_parts = r#"{"role":"user","content":[{"type":"text","text":"hello "},{"type":"text","text":"world"}]}"#;
        let msg_parts: ChatMessage = serde_json::from_str(json_parts).unwrap();
        assert_eq!(msg_parts.text(), "hello world");
    }

    #[test]
    fn incremental_decoder_matches_full_decode_across_utf8_emoji_and_stops() -> Result<()> {
        let model_dir = Path::new("models/LFM2.5-1.2B-Instruct");
        if !model_dir.exists() {
            return Ok(());
        }
        let tokenizer = Lfm2Tokenizer::from_model_dir(model_dir)?;
        let samples = [
            "Hello, world! This tests ASCII punctuation & spacing: 12345.",
            "Trí tuệ nhân tạo giúp tăng hiệu suất lập trình rất nhiều 🚀✨🔥!",
            r#"{"city": "Hà Nội", "temp": 28.5, "ok": true}"#,
        ];
        for sample in samples {
            let ids = tokenizer.encode_text(sample)?;
            let expected = tokenizer.decode(&ids)?;
            let mut dec = IncrementalDecoder::new(Vec::new());
            let mut out = String::new();
            for &id in &ids {
                if let Some(chunk) = dec.push(&tokenizer, id)? {
                    out.push_str(&chunk);
                }
            }
            if let Some(tail) = dec.finish(&tokenizer)? {
                out.push_str(&tail);
            }
            assert_eq!(out, expected, "parity mismatch on {sample:?}");
        }

        // Stop string spanning token boundaries
        let text = "Prefix answer END_MARKER trailing garbage that must not emit";
        let ids = tokenizer.encode_text(text)?;
        let mut dec = IncrementalDecoder::new(vec!["END_MARKER".to_string()]);
        let mut out = String::new();
        for &id in &ids {
            if let Some(chunk) = dec.push(&tokenizer, id)? {
                out.push_str(&chunk);
            }
            if dec.stopped() {
                break;
            }
        }
        assert!(dec.stopped());
        assert_eq!(out, "Prefix answer ");
        Ok(())
    }

    #[test]
    fn encode_completion_prompt_prepends_single_bos() -> Result<()> {
        let model_dir = Path::new("models/LFM2.5-1.2B-Instruct");
        if !model_dir.exists() {
            return Ok(());
        }
        let tokenizer = Lfm2Tokenizer::from_model_dir(model_dir)?;
        let raw = tokenizer.encode_text("Artificial intelligence is")?;
        let comp = tokenizer.encode_completion_prompt("Artificial intelligence is")?;
        assert_eq!(comp.first().copied(), Some(1));
        assert_eq!(&comp[1..], raw.as_slice());
        let explicit =
            tokenizer.encode_completion_prompt("<|startoftext|>Artificial intelligence is")?;
        assert_eq!(explicit, comp);
        Ok(())
    }
}
