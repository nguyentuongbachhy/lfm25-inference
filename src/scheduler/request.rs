use anyhow::{Result, ensure};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestPhase {
    Free,
    Reserved,
    QueuedPrefill,
    Decoding,
    Released,
}

pub struct RequestInit<'a> {
    request_id: u64,
    prompt: &'a [u32],
    maximum_tokens: usize,
    now_us: u64,
    ttft_slo_us: u64,
    tpot_slo_us: u64,
    reserved_pages: usize,
}

impl<'a> RequestInit<'a> {
    pub fn new(
        request_id: u64,
        prompt: &'a [u32],
        maximum_tokens: usize,
        now_us: u64,
        ttft_slo_us: u64,
        tpot_slo_us: u64,
        reserved_pages: usize,
    ) -> Self {
        Self {
            request_id,
            prompt,
            maximum_tokens,
            now_us,
            ttft_slo_us,
            tpot_slo_us,
            reserved_pages,
        }
    }
}

pub struct SequenceRequest {
    pub request_id: u64,
    pub phase: RequestPhase,
    pub arrival_us: u64,
    pub first_token_deadline_us: u64,
    pub next_token_deadline_us: u64,
    pub prompt_len: usize,
    pub prefilled: usize,
    pub maximum_tokens: usize,
    pub reserved_pages: usize,
    tokens: Vec<u32>,
}

impl SequenceRequest {
    pub fn vacant(maximum_sequence_tokens: usize) -> Self {
        Self {
            request_id: 0,
            phase: RequestPhase::Free,
            arrival_us: 0,
            first_token_deadline_us: 0,
            next_token_deadline_us: 0,
            prompt_len: 0,
            prefilled: 0,
            maximum_tokens: maximum_sequence_tokens,
            reserved_pages: 0,
            tokens: Vec::with_capacity(maximum_sequence_tokens),
        }
    }

    pub(super) fn reserve(&mut self) -> Result<()> {
        ensure!(self.phase == RequestPhase::Free, "request slot is not free");
        self.phase = RequestPhase::Reserved;
        Ok(())
    }

    pub fn initialize(&mut self, init: RequestInit<'_>) -> Result<()> {
        ensure!(
            self.phase == RequestPhase::Reserved,
            "request slot must be reserved before initialization (phase={:?})",
            self.phase
        );
        ensure!(!init.prompt.is_empty(), "request prompt is empty");
        ensure!(
            init.maximum_tokens >= init.prompt.len()
                && init.maximum_tokens <= self.tokens.capacity(),
            "request exceeds fixed token capacity"
        );
        self.tokens.clear();
        self.tokens.extend_from_slice(init.prompt);
        self.request_id = init.request_id;
        self.phase = RequestPhase::QueuedPrefill;
        self.arrival_us = init.now_us;
        self.first_token_deadline_us = init.now_us.saturating_add(init.ttft_slo_us);
        self.next_token_deadline_us = init.now_us.saturating_add(init.tpot_slo_us);
        self.prompt_len = init.prompt.len();
        self.prefilled = 0;
        self.maximum_tokens = init.maximum_tokens;
        self.reserved_pages = init.reserved_pages;
        Ok(())
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn advance_prefill(&mut self, tokens: usize) -> Result<()> {
        ensure!(
            self.phase == RequestPhase::QueuedPrefill,
            "cannot advance prefill in phase {:?}",
            self.phase
        );
        let next = self
            .prefilled
            .checked_add(tokens)
            .ok_or_else(|| anyhow::anyhow!("prefill progress overflow"))?;
        ensure!(
            next <= self.prompt_len,
            "prefill progress {next} exceeds prompt length {}",
            self.prompt_len
        );
        self.prefilled = next;
        Ok(())
    }

    pub fn reduce_reservation(&mut self, released_pages: usize) -> Result<()> {
        self.reserved_pages = self
            .reserved_pages
            .checked_sub(released_pages)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "request reservation underflow: reserved={}, released={released_pages}",
                    self.reserved_pages
                )
            })?;
        Ok(())
    }

    pub fn push_token(&mut self, token: u32, now_us: u64, tpot_slo_us: u64) -> Result<()> {
        ensure!(
            matches!(
                self.phase,
                RequestPhase::QueuedPrefill | RequestPhase::Decoding
            ),
            "cannot push token in phase {:?}",
            self.phase
        );
        ensure!(
            self.tokens.len() < self.maximum_tokens,
            "request token capacity exhausted"
        );
        self.tokens.push(token);
        self.phase = RequestPhase::Decoding;
        self.next_token_deadline_us = now_us.saturating_add(tpot_slo_us);
        Ok(())
    }

    pub(super) fn mark_released(&mut self) -> Result<()> {
        ensure!(
            matches!(
                self.phase,
                RequestPhase::Reserved | RequestPhase::QueuedPrefill | RequestPhase::Decoding
            ),
            "cannot release request in phase {:?}",
            self.phase
        );
        self.phase = RequestPhase::Released;
        Ok(())
    }

    pub fn clear(&mut self) {
        self.tokens.clear();
        self.request_id = 0;
        self.phase = RequestPhase::Free;
        self.arrival_us = 0;
        self.first_token_deadline_us = 0;
        self.next_token_deadline_us = 0;
        self.prompt_len = 0;
        self.prefilled = 0;
        self.reserved_pages = 0;
    }
}
