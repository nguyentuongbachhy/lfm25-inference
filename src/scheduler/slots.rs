use anyhow::{Result, ensure};

use super::{RequestInit, RequestPhase, SequenceRequest};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct RequestSlotId(pub u32);

pub struct RequestSlots {
    entries: Vec<SequenceRequest>,
    free: Vec<u32>,
}

/// RAII rollback guard for transactional request-slot admission.
/// If dropped before `commit()`, the acquired slot is released back to the free list.
pub struct SlotAdmissionGuard<'a> {
    slots: &'a mut RequestSlots,
    slot: RequestSlotId,
    committed: bool,
}

impl<'a> SlotAdmissionGuard<'a> {
    pub fn slot(&self) -> RequestSlotId {
        self.slot
    }

    pub fn initialize(&mut self, init: RequestInit<'_>) -> Result<()> {
        self.slots.get_mut(self.slot)?.initialize(init)
    }

    pub fn request_mut(&mut self) -> Result<&mut SequenceRequest> {
        self.slots.get_mut(self.slot)
    }

    pub fn commit(mut self) -> RequestSlotId {
        self.committed = true;
        self.slot
    }
}

impl Drop for SlotAdmissionGuard<'_> {
    fn drop(&mut self) {
        if !self.committed {
            let result = self.slots.release(self.slot);
            debug_assert!(
                result.is_ok(),
                "slot admission rollback failed: {:?}",
                result.err()
            );
        }
    }
}

impl RequestSlots {
    pub fn new(capacity: usize, maximum_sequence_tokens: usize) -> Result<Self> {
        ensure!(capacity > 0, "request slot capacity must be positive");
        ensure!(
            capacity <= u32::MAX as usize,
            "request slot capacity exceeds u32"
        );
        let mut entries = Vec::with_capacity(capacity);
        let mut free = Vec::with_capacity(capacity);
        for slot in 0..capacity {
            entries.push(SequenceRequest::vacant(maximum_sequence_tokens));
            free.push((capacity - slot - 1) as u32);
        }
        Ok(Self { entries, free })
    }

    pub fn acquire(&mut self) -> Option<RequestSlotId> {
        let slot = self.free.pop()?;
        let index = slot as usize;
        let result = self.entries[index].reserve();
        debug_assert!(result.is_ok(), "free slot had non-Free phase");
        Some(RequestSlotId(slot))
    }

    pub fn begin_admission(&mut self) -> Option<SlotAdmissionGuard<'_>> {
        let slot = self.acquire()?;
        Some(SlotAdmissionGuard {
            slots: self,
            slot,
            committed: false,
        })
    }

    pub fn release(&mut self, slot: RequestSlotId) -> Result<()> {
        let index = slot.0 as usize;
        ensure!(index < self.entries.len(), "request slot out of range");
        ensure!(
            self.entries[index].phase != RequestPhase::Free,
            "request slot already free"
        );
        if self.entries[index].phase != RequestPhase::Released {
            self.entries[index].mark_released()?;
        }
        self.entries[index].clear();
        self.free.push(slot.0);
        Ok(())
    }

    pub fn get(&self, slot: RequestSlotId) -> Result<&SequenceRequest> {
        self.entries
            .get(slot.0 as usize)
            .ok_or_else(|| anyhow::anyhow!("request slot out of range"))
    }

    pub fn get_mut(&mut self, slot: RequestSlotId) -> Result<&mut SequenceRequest> {
        self.entries
            .get_mut(slot.0 as usize)
            .ok_or_else(|| anyhow::anyhow!("request slot out of range"))
    }

    pub fn entries(&self) -> &[SequenceRequest] {
        &self.entries
    }

    pub fn free_count(&self) -> usize {
        self.free.len()
    }

    #[cfg(test)]
    pub fn capacity(&self) -> usize {
        self.entries.len()
    }

    pub fn verify_invariants(&self) -> Result<()> {
        let mut in_free = vec![false; self.entries.len()];
        for &slot in &self.free {
            let index = slot as usize;
            ensure!(
                index < self.entries.len(),
                "free list contains out-of-range slot {slot}"
            );
            ensure!(!in_free[index], "free list contains duplicate slot {slot}");
            in_free[index] = true;
            ensure!(
                self.entries[index].phase == RequestPhase::Free,
                "free-list slot {slot} has phase {:?}",
                self.entries[index].phase
            );
            ensure!(
                self.entries[index].tokens().is_empty(),
                "free-list slot {slot} retained tokens"
            );
        }
        let mut active_count = 0usize;
        for (index, entry) in self.entries.iter().enumerate() {
            if in_free[index] {
                continue;
            }
            active_count += 1;
            ensure!(
                entry.phase != RequestPhase::Free,
                "slot {index} is Free but missing from free list"
            );
            if matches!(
                entry.phase,
                RequestPhase::QueuedPrefill | RequestPhase::Decoding
            ) {
                ensure!(
                    entry.prompt_len > 0 && !entry.tokens().is_empty(),
                    "active slot {index} has empty prompt"
                );
                ensure!(
                    entry.prefilled <= entry.prompt_len,
                    "active slot {index} prefilled exceeds prompt_len"
                );
                ensure!(
                    entry.tokens().len() <= entry.maximum_tokens,
                    "active slot {index} tokens exceed maximum_tokens"
                );
            }
        }
        ensure!(
            self.free.len() + active_count == self.entries.len(),
            "slot accounting mismatch: free={} active={} total={}",
            self.free.len(),
            active_count,
            self.entries.len()
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_reuse_preallocated_token_capacity() -> Result<()> {
        let mut slots = RequestSlots::new(2, 32)?;
        let slot = slots.acquire().expect("available slot");
        assert_eq!(slots.get(slot)?.phase, RequestPhase::Reserved);
        let capacity = slots.get(slot)?.tokens().len();
        slots
            .get_mut(slot)?
            .initialize(RequestInit::new(1, &[1, 2], 16, 0, 400_000, 50_000, 1))?;
        assert_eq!(slots.get(slot)?.phase, RequestPhase::QueuedPrefill);
        assert_eq!(slots.get(slot)?.tokens(), &[1, 2]);
        slots.verify_invariants()?;
        slots.release(slot)?;
        slots.verify_invariants()?;
        let reused = slots.acquire().expect("reused slot");
        assert_eq!(reused, slot);
        assert_eq!(slots.get(reused)?.tokens().len(), capacity);
        Ok(())
    }

    #[test]
    fn reserved_slot_can_be_released_before_initialization() -> Result<()> {
        let mut slots = RequestSlots::new(2, 32)?;
        let slot = slots.acquire().expect("available slot");
        assert_eq!(slots.get(slot)?.phase, RequestPhase::Reserved);
        assert_eq!(slots.free_count(), 1);
        slots.release(slot)?;
        assert_eq!(slots.free_count(), 2);
        assert_eq!(slots.get(slot)?.phase, RequestPhase::Free);
        assert!(slots.release(slot).is_err(), "duplicate release must fail");
        slots.verify_invariants()?;
        Ok(())
    }

    #[test]
    fn admission_guard_rolls_back_on_drop_and_keeps_on_commit() -> Result<()> {
        let mut slots = RequestSlots::new(1, 32)?;
        {
            let mut guard = slots.begin_admission().expect("slot available");
            let slot = guard.slot();
            assert_eq!(slot, RequestSlotId(0));
            // Simulate initialization error (empty prompt) followed by drop.
            assert!(
                guard
                    .initialize(RequestInit::new(1, &[], 16, 0, 400_000, 50_000, 1))
                    .is_err()
            );
        }
        assert_eq!(slots.free_count(), 1);
        slots.verify_invariants()?;

        let committed = {
            let mut guard = slots.begin_admission().expect("slot recovered");
            guard.initialize(RequestInit::new(2, &[7, 8], 16, 0, 400_000, 50_000, 1))?;
            guard.commit()
        };
        assert_eq!(slots.free_count(), 0);
        assert_eq!(slots.get(committed)?.phase, RequestPhase::QueuedPrefill);
        slots.verify_invariants()?;
        slots.release(committed)?;
        assert_eq!(slots.free_count(), 1);
        slots.verify_invariants()?;
        Ok(())
    }

    #[test]
    fn randomized_slot_state_machine_preserves_invariants() -> Result<()> {
        let mut slots = RequestSlots::new(8, 64)?;
        let mut active: Vec<RequestSlotId> = Vec::new();
        let mut rng: u64 = 0x5eed_cafe_1234_5678;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..500u64 {
            match next_u64() % 5 {
                0 => {
                    // Acquire and rollback (simulate KV reservation failure)
                    if let Some(slot) = slots.acquire() {
                        assert_eq!(slots.get(slot)?.phase, RequestPhase::Reserved);
                        slots.release(slot)?;
                    }
                }
                1 => {
                    // Full acquire + initialize
                    if let Some(mut guard) = slots.begin_admission() {
                        let ok = guard
                            .initialize(RequestInit::new(
                                step + 1,
                                &[1, 2, 3],
                                32,
                                step * 100,
                                400_000,
                                50_000,
                                2,
                            ))
                            .is_ok();
                        if ok {
                            active.push(guard.commit());
                        }
                    }
                }
                2 => {
                    // Progress prefill or decode on an active slot
                    if !active.is_empty() {
                        let idx = (next_u64() as usize) % active.len();
                        let slot = active[idx];
                        let req = slots.get_mut(slot)?;
                        if req.phase == RequestPhase::QueuedPrefill
                            && req.prefilled < req.prompt_len
                        {
                            req.advance_prefill(1)?;
                        } else if req.tokens().len() < req.maximum_tokens {
                            req.push_token(42, step * 100, 50_000)?;
                        }
                    }
                }
                3 => {
                    // Release random active slot
                    if !active.is_empty() {
                        let idx = (next_u64() as usize) % active.len();
                        let slot = active.swap_remove(idx);
                        slots.release(slot)?;
                        assert!(slots.release(slot).is_err());
                    }
                }
                _ => {
                    // Exhaust all slots then release half
                    while let Some(mut guard) = slots.begin_admission() {
                        guard.initialize(RequestInit::new(
                            step + 1,
                            &[5, 6],
                            16,
                            step * 100,
                            400_000,
                            50_000,
                            1,
                        ))?;
                        active.push(guard.commit());
                    }
                    assert!(slots.acquire().is_none());
                    let drain = active.len() / 2;
                    for _ in 0..drain {
                        let slot = active.pop().expect("non-empty");
                        slots.release(slot)?;
                    }
                }
            }
            slots.verify_invariants()?;
        }
        for slot in active {
            slots.release(slot)?;
        }
        assert_eq!(slots.free_count(), slots.capacity());
        slots.verify_invariants()?;
        Ok(())
    }
}
