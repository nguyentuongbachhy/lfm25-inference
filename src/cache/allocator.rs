use std::fmt;

use anyhow::{Result, ensure};

use super::KvPageSize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvAllocationError {
    PhysicalPagesExhausted,
    LogicalReservationExhausted,
    SequenceCapacityExceeded,
    InvalidPage,
    PageAlreadyPinned,
    PageNotPinned,
    ReservationUnderflow,
}

impl fmt::Display for KvAllocationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::PhysicalPagesExhausted => "physical KV pages exhausted",
            Self::LogicalReservationExhausted => "logical KV reservation exhausted",
            Self::SequenceCapacityExceeded => "sequence block table capacity exceeded",
            Self::InvalidPage => "invalid KV physical page reference",
            Self::PageAlreadyPinned => "KV physical page is already pinned by cache",
            Self::PageNotPinned => "KV physical page is not pinned by cache",
            Self::ReservationUnderflow => "KV reservation underflow",
        };
        formatter.write_str(message)
    }
}

impl std::error::Error for KvAllocationError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvPoolSnapshot {
    pub total_pages: usize,
    pub free_pages: usize,
    pub allocated_pages: usize,
    pub reserved_pages: usize,
    pub cached_pages: usize,
    pub peak_allocated_pages: usize,
}

/// Physical KV page allocator with request references plus long-lived radix
/// cache pins. All mutations happen on the single GPU-owner thread, so the
/// reference counts deliberately remain non-atomic.
///
/// Exact non-double-counting reservation invariant:
/// - `free_pages` holds every physical page with `page_refs[p] == 0`.
/// - `reserved_pages` tracks the sum of *remaining future private pages* that
///   active requests may still allocate before reaching `maximum_tokens`.
/// - Invariant: `reserved_pages <= free_pages.len()` at all times.
///   Growing a sequence by `k` pages pops `k` pages from `free_pages` AND
///   consumes `k` from `reserved_pages`, keeping `free_pages - reserved_pages`
///   unchanged. Pinning already-allocated pages into the cache does not double-
///   charge `reserved_pages`.
pub struct KvPageAllocator {
    page_size: KvPageSize,
    free_pages: Vec<u32>,
    page_refs: Vec<u32>,
    cache_pinned: Vec<bool>,
    total_pages: usize,
    reserved_pages: usize,
    cached_pages: usize,
    peak_allocated_pages: usize,
}

impl KvPageAllocator {
    pub fn new(total_pages: usize, page_size: KvPageSize) -> Result<Self> {
        ensure!(total_pages > 0, "KV page allocator requires physical pages");
        ensure!(
            total_pages <= u32::MAX as usize,
            "KV physical page count exceeds u32"
        );
        let mut free_pages = Vec::with_capacity(total_pages);
        for page in (0..total_pages).rev() {
            free_pages.push(page as u32);
        }
        Ok(Self {
            page_size,
            free_pages,
            page_refs: vec![0; total_pages],
            cache_pinned: vec![false; total_pages],
            total_pages,
            reserved_pages: 0,
            cached_pages: 0,
            peak_allocated_pages: 0,
        })
    }

    pub fn available_for_reservation(&self) -> usize {
        self.free_pages.len().saturating_sub(self.reserved_pages)
    }

    pub fn reservation_deficit(&self, pages: usize) -> usize {
        pages.saturating_sub(self.available_for_reservation())
    }

    pub fn try_reserve_tokens(
        &mut self,
        maximum_tokens: usize,
    ) -> Result<usize, KvAllocationError> {
        if maximum_tokens == 0 {
            return Err(KvAllocationError::SequenceCapacityExceeded);
        }
        self.try_reserve_pages(maximum_tokens.div_ceil(self.page_size.value()))
    }

    /// Reserves only pages that may need future private allocation. Shared
    /// immutable prefix pages already allocated and pinned in the cache are
    /// already excluded from `free_pages`, so checking `reserved_pages + pages <= free_pages.len()`
    /// guarantees zero collective growth OOM without double-counting.
    pub fn try_reserve_pages(&mut self, pages: usize) -> Result<usize, KvAllocationError> {
        let next = self
            .reserved_pages
            .checked_add(pages)
            .ok_or(KvAllocationError::LogicalReservationExhausted)?;
        if next > self.free_pages.len() {
            return Err(KvAllocationError::LogicalReservationExhausted);
        }
        self.reserved_pages = next;
        Ok(pages)
    }

    pub fn try_release_reservation(&mut self, pages: usize) -> Result<(), KvAllocationError> {
        self.reserved_pages = self
            .reserved_pages
            .checked_sub(pages)
            .ok_or(KvAllocationError::ReservationUnderflow)?;
        Ok(())
    }

    /// Atomically pins newly published cache pages. Validates every page before
    /// mutating any reference count so partial failure leaves state untouched.
    pub fn pin_cached_pages(&mut self, pages: &[u32]) -> Result<(), KvAllocationError> {
        if self
            .cached_pages
            .checked_add(pages.len())
            .is_none_or(|n| n > self.total_pages)
        {
            return Err(KvAllocationError::PhysicalPagesExhausted);
        }
        // Validate all pages and reject duplicates within `pages`.
        for (i, &page) in pages.iter().enumerate() {
            let idx = page as usize;
            let Some(&refs) = self.page_refs.get(idx) else {
                return Err(KvAllocationError::InvalidPage);
            };
            if refs == 0 || refs.checked_add(1).is_none() {
                return Err(KvAllocationError::PhysicalPagesExhausted);
            }
            if self.cache_pinned[idx] || pages[..i].contains(&page) {
                return Err(KvAllocationError::PageAlreadyPinned);
            }
        }
        for &page in pages {
            let idx = page as usize;
            self.page_refs[idx] += 1;
            self.cache_pinned[idx] = true;
        }
        self.cached_pages += pages.len();
        Ok(())
    }

    /// Atomically unpins evicted cache pages. Any page whose total refcount
    /// reaches 0 is returned to `free_pages`. Returns the number of physical
    /// pages actually freed back to `free_pages`.
    pub fn unpin_cached_pages(&mut self, pages: &[u32]) -> Result<usize, KvAllocationError> {
        if pages.len() > self.cached_pages {
            return Err(KvAllocationError::PageNotPinned);
        }
        for (i, &page) in pages.iter().enumerate() {
            let idx = page as usize;
            let Some(&refs) = self.page_refs.get(idx) else {
                return Err(KvAllocationError::InvalidPage);
            };
            if !self.cache_pinned[idx] || refs == 0 || pages[..i].contains(&page) {
                return Err(KvAllocationError::PageNotPinned);
            }
        }
        let mut freed = 0usize;
        for &page in pages {
            let idx = page as usize;
            self.cache_pinned[idx] = false;
            self.page_refs[idx] -= 1;
            if self.page_refs[idx] == 0 {
                self.free_pages.push(page);
                freed += 1;
            }
        }
        self.cached_pages -= pages.len();
        Ok(freed)
    }

    /// Returns true if the page is owned solely by the cache (no active request
    /// references it) and can therefore be safely evicted and freed immediately.
    pub fn is_page_evictable(&self, page: u32) -> bool {
        let idx = page as usize;
        self.cache_pinned.get(idx).copied().unwrap_or(false)
            && self.page_refs.get(idx).copied().unwrap_or(0) == 1
    }

    #[cfg(test)]
    pub fn request_ref_count(&self, page: u32) -> usize {
        let idx = page as usize;
        let total = self.page_refs.get(idx).copied().unwrap_or(0) as usize;
        let cache = usize::from(self.cache_pinned.get(idx).copied().unwrap_or(false));
        total.saturating_sub(cache)
    }

    /// Atomically increments request references on every page in `pages`.
    /// Validates all pages before mutating any count.
    pub fn retain_pages(&mut self, pages: &[u32]) -> Result<(), KvAllocationError> {
        for &page in pages {
            let idx = page as usize;
            let Some(&refs) = self.page_refs.get(idx) else {
                return Err(KvAllocationError::InvalidPage);
            };
            if refs == 0 {
                return Err(KvAllocationError::PhysicalPagesExhausted);
            }
            let added = pages.iter().filter(|&&p| p == page).count() as u32;
            if refs.checked_add(added).is_none() {
                return Err(KvAllocationError::PhysicalPagesExhausted);
            }
        }
        for &page in pages {
            self.page_refs[page as usize] += 1;
        }
        Ok(())
    }

    /// Allocates physical pages for sequence growth from `current_tokens` to
    /// `target_tokens` and atomically consumes those pages from both the
    /// caller's `remaining_reservation` and global `reserved_pages`.
    pub fn grow_sequence(
        &mut self,
        current_tokens: usize,
        target_tokens: usize,
        block_table: &mut [u32],
        remaining_reservation: &mut usize,
    ) -> Result<usize, KvAllocationError> {
        if target_tokens < current_tokens {
            return Err(KvAllocationError::SequenceCapacityExceeded);
        }
        let current_pages = current_tokens.div_ceil(self.page_size.value());
        let target_pages = target_tokens.div_ceil(self.page_size.value());
        if target_pages > block_table.len() {
            return Err(KvAllocationError::SequenceCapacityExceeded);
        }
        let needed = target_pages.saturating_sub(current_pages);
        if needed == 0 {
            return Ok(0);
        }
        if needed > *remaining_reservation || needed > self.reserved_pages {
            return Err(KvAllocationError::LogicalReservationExhausted);
        }
        if needed > self.free_pages.len() {
            return Err(KvAllocationError::PhysicalPagesExhausted);
        }
        if block_table[current_pages..target_pages]
            .iter()
            .any(|&entry| entry != u32::MAX)
        {
            return Err(KvAllocationError::InvalidPage);
        }
        for entry in block_table
            .iter_mut()
            .take(target_pages)
            .skip(current_pages)
        {
            let page = self
                .free_pages
                .pop()
                .ok_or(KvAllocationError::PhysicalPagesExhausted)?;
            let idx = page as usize;
            debug_assert_eq!(self.page_refs[idx], 0);
            self.page_refs[idx] = 1;
            *entry = page;
        }
        *remaining_reservation -= needed;
        self.reserved_pages -= needed;
        self.peak_allocated_pages = self
            .peak_allocated_pages
            .max(self.total_pages - self.free_pages.len());
        Ok(needed)
    }

    /// Keeps the historical infallible release API used by the model cache.
    /// Invalid page ownership is an internal invariant violation; in release
    /// builds we avoid panicking the serving process and simply leave the page
    /// unavailable rather than risking a double-free into `free_pages`.
    pub fn release_sequence(&mut self, tokens: usize, block_table: &mut [u32]) {
        let pages = tokens
            .div_ceil(self.page_size.value())
            .min(block_table.len());
        for entry in &mut block_table[..pages] {
            if *entry != u32::MAX {
                self.release_page(*entry);
                *entry = u32::MAX;
            }
        }
    }

    pub fn release_pages_slice(&mut self, pages: &[u32]) {
        for &page in pages {
            if page != u32::MAX {
                self.release_page(page);
            }
        }
    }

    fn release_page(&mut self, page: u32) {
        let Some(reference) = self.page_refs.get_mut(page as usize) else {
            debug_assert!(false, "KV page out of range during release");
            return;
        };
        if *reference == 0 {
            debug_assert!(false, "KV page double release");
            return;
        }
        *reference -= 1;
        if *reference == 0 {
            debug_assert!(!self.cache_pinned[page as usize]);
            self.free_pages.push(page);
        }
    }

    pub fn verify_invariants(&self) -> Result<()> {
        let mut seen_free = vec![false; self.total_pages];
        for &page in &self.free_pages {
            let idx = page as usize;
            ensure!(
                idx < self.total_pages,
                "free KV page {page} out of bounds ({})",
                self.total_pages
            );
            ensure!(!seen_free[idx], "duplicate free KV page {page}");
            seen_free[idx] = true;
            ensure!(
                self.page_refs[idx] == 0,
                "free KV page {page} has non-zero refcount {}",
                self.page_refs[idx]
            );
            ensure!(
                !self.cache_pinned[idx],
                "free KV page {page} is still marked cache_pinned"
            );
        }
        let mut pinned_count = 0usize;
        let mut allocated_count = 0usize;
        for (idx, &is_free) in seen_free.iter().enumerate() {
            if is_free {
                continue;
            }
            allocated_count += 1;
            ensure!(
                self.page_refs[idx] > 0,
                "page {idx} has refcount 0 but is missing from free_pages"
            );
            if self.cache_pinned[idx] {
                pinned_count += 1;
            }
        }
        ensure!(
            pinned_count == self.cached_pages,
            "cached_pages mismatch: tracked={} actual={pinned_count}",
            self.cached_pages
        );
        ensure!(
            self.free_pages.len() + allocated_count == self.total_pages,
            "page conservation violated"
        );
        ensure!(
            self.reserved_pages <= self.free_pages.len(),
            "reservation invariant violated: reserved={} > free={}",
            self.reserved_pages,
            self.free_pages.len()
        );
        Ok(())
    }

    pub fn snapshot(&self) -> KvPoolSnapshot {
        KvPoolSnapshot {
            total_pages: self.total_pages,
            free_pages: self.free_pages.len(),
            allocated_pages: self.total_pages - self.free_pages.len(),
            reserved_pages: self.reserved_pages,
            cached_pages: self.cached_pages,
            peak_allocated_pages: self.peak_allocated_pages,
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn reset_peak(&mut self) {
        self.peak_allocated_pages = self.total_pages - self.free_pages.len();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocator_grows_incrementally_and_reclaims_pages() -> Result<()> {
        let mut allocator = KvPageAllocator::new(8, KvPageSize::P16)?;
        let mut reserved = allocator.try_reserve_tokens(64)?;
        assert_eq!(reserved, 4);
        let mut table = [u32::MAX; 4];
        assert_eq!(
            allocator.grow_sequence(0, 17, &mut table, &mut reserved)?,
            2
        );
        assert_eq!(reserved, 2);
        assert_eq!(allocator.snapshot().allocated_pages, 2);
        assert_eq!(allocator.snapshot().reserved_pages, 2);
        assert_eq!(
            allocator.grow_sequence(17, 48, &mut table, &mut reserved)?,
            1
        );
        assert_eq!(reserved, 1);
        allocator.release_sequence(48, &mut table);
        allocator.try_release_reservation(reserved)?;
        assert_eq!(allocator.snapshot().free_pages, 8);
        assert_eq!(allocator.snapshot().reserved_pages, 0);
        assert!(table.iter().all(|page| *page == u32::MAX));
        allocator.verify_invariants()?;
        Ok(())
    }

    #[test]
    fn reservation_prevents_collective_growth_oom() -> Result<()> {
        let mut allocator = KvPageAllocator::new(4, KvPageSize::P16)?;
        assert_eq!(allocator.try_reserve_tokens(48)?, 3);
        assert_eq!(
            allocator.try_reserve_tokens(32),
            Err(KvAllocationError::LogicalReservationExhausted)
        );
        allocator.verify_invariants()?;
        Ok(())
    }

    #[test]
    fn cached_page_survives_request_release_and_can_be_shared_and_unpinned() -> Result<()> {
        let mut allocator = KvPageAllocator::new(4, KvPageSize::P16)?;
        let mut reserved = allocator.try_reserve_tokens(16)?;
        let mut first = [u32::MAX; 1];
        allocator.grow_sequence(0, 16, &mut first, &mut reserved)?;
        let page = first[0];
        allocator.pin_cached_pages(&[page])?;
        assert!(!allocator.is_page_evictable(page));
        allocator.release_sequence(16, &mut first);
        allocator.try_release_reservation(reserved)?;
        assert_eq!(allocator.snapshot().allocated_pages, 1);
        assert_eq!(allocator.snapshot().cached_pages, 1);
        assert!(allocator.is_page_evictable(page));

        allocator.retain_pages(&[page])?;
        assert!(!allocator.is_page_evictable(page));
        let mut second = [page];
        allocator.release_sequence(16, &mut second);
        assert_eq!(allocator.snapshot().allocated_pages, 1);
        assert!(allocator.is_page_evictable(page));

        let freed = allocator.unpin_cached_pages(&[page])?;
        assert_eq!(freed, 1);
        assert_eq!(allocator.snapshot().free_pages, 4);
        assert_eq!(allocator.snapshot().cached_pages, 0);
        allocator.verify_invariants()?;
        Ok(())
    }

    #[test]
    fn publishing_active_pages_does_not_double_count_reservations() -> Result<()> {
        let mut allocator = KvPageAllocator::new(4, KvPageSize::P16)?;
        let mut r1 = allocator.try_reserve_pages(2)?;
        let mut t1 = [u32::MAX; 2];
        allocator.grow_sequence(0, 32, &mut t1, &mut r1)?;
        assert_eq!(r1, 0);
        allocator.pin_cached_pages(&t1)?;
        // Remaining 2 free pages must STILL be reservable while r1 is active!
        let r2 = allocator.try_reserve_pages(2)?;
        assert_eq!(r2, 2);
        assert_eq!(
            allocator.try_reserve_pages(1),
            Err(KvAllocationError::LogicalReservationExhausted)
        );
        allocator.try_release_reservation(r2)?;
        allocator.release_sequence(32, &mut t1);
        allocator.try_release_reservation(r1)?;
        allocator.verify_invariants()?;
        Ok(())
    }

    #[test]
    fn pin_and_retain_are_atomic_on_error() -> Result<()> {
        let mut allocator = KvPageAllocator::new(4, KvPageSize::P16)?;
        let mut reserved = allocator.try_reserve_pages(1)?;
        let mut table = [u32::MAX; 1];
        allocator.grow_sequence(0, 16, &mut table, &mut reserved)?;
        let valid_page = table[0];
        let invalid_page = 999u32;

        // Second page invalid -> first page MUST NOT be mutated!
        assert_eq!(
            allocator.pin_cached_pages(&[valid_page, invalid_page]),
            Err(KvAllocationError::InvalidPage)
        );
        assert_eq!(allocator.snapshot().cached_pages, 0);
        assert_eq!(allocator.request_ref_count(valid_page), 1);

        assert_eq!(
            allocator.retain_pages(&[valid_page, invalid_page]),
            Err(KvAllocationError::InvalidPage)
        );
        assert_eq!(allocator.request_ref_count(valid_page), 1);

        // Duplicate page in single pin call -> rejected atomically
        assert_eq!(
            allocator.pin_cached_pages(&[valid_page, valid_page]),
            Err(KvAllocationError::PageAlreadyPinned)
        );
        assert_eq!(allocator.snapshot().cached_pages, 0);

        allocator.release_sequence(16, &mut table);
        allocator.verify_invariants()?;
        Ok(())
    }

    #[test]
    fn cached_pages_reduce_future_private_reservation_capacity() -> Result<()> {
        let mut allocator = KvPageAllocator::new(4, KvPageSize::P16)?;
        let mut reserved = allocator.try_reserve_tokens(16)?;
        let mut table = [u32::MAX; 1];
        allocator.grow_sequence(0, 16, &mut table, &mut reserved)?;
        allocator.pin_cached_pages(&[table[0]])?;
        allocator.release_sequence(16, &mut table);
        allocator.try_release_reservation(reserved)?;

        assert_eq!(allocator.try_reserve_pages(3)?, 3);
        assert_eq!(
            allocator.try_reserve_pages(1),
            Err(KvAllocationError::LogicalReservationExhausted)
        );
        allocator.verify_invariants()?;
        Ok(())
    }
}
