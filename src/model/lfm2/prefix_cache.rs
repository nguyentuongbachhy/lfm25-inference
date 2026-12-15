use anyhow::{Result, ensure};

use crate::cuda::CudaRuntime;

use super::{BatchLayerCache, BatchModelCache};
use crate::model::ConvCheckpointPool;

impl BatchModelCache {
    pub(crate) fn reservation_deficit(&self, pages: usize) -> usize {
        self.allocator.reservation_deficit(pages)
    }

    pub(crate) fn verify_allocator_invariants(&self) -> Result<()> {
        self.allocator.verify_invariants()
    }

    /// Evicts LRU unreferenced leaf entries from the radix cache to reclaim at
    /// least `target_pages` physical KV pages and/or `target_checkpoints`
    /// convolution checkpoint slots, excluding any page in `protected_pages`.
    pub(crate) fn evict_radix_entries(
        &mut self,
        radix: &mut crate::cache::PageRadixCache,
        checkpoints: &mut ConvCheckpointPool,
        target_pages: usize,
        target_checkpoints: usize,
        protected_pages: &[u32],
    ) -> Result<usize> {
        let evicted = radix.evict_lru(target_pages, target_checkpoints, |page| {
            self.allocator.is_page_evictable(page) && !protected_pages.contains(&page)
        });
        let freed = if evicted.pages.is_empty() {
            0
        } else {
            self.allocator
                .unpin_cached_pages(&evicted.pages)
                .map_err(anyhow::Error::new)?
        };
        for ckpt in evicted.checkpoint_slots {
            checkpoints.release(ckpt)?;
        }
        Ok(freed)
    }

    /// Reserve only physical pages that may need to be allocated privately by
    /// this request. Immutable prefix pages already pinned by the radix cache
    /// are not charged again.
    pub(crate) fn reserve_private_pages(
        &mut self,
        request_slot: usize,
        pages: usize,
    ) -> Result<()> {
        ensure!(
            request_slot < self.reservations.len(),
            "request slot out of range"
        );
        ensure!(
            !self.slot_active[request_slot],
            "request slot is already active"
        );
        ensure!(
            pages > 0,
            "request must reserve at least one private KV page"
        );
        let pages = self
            .allocator
            .try_reserve_pages(pages)
            .map_err(anyhow::Error::new)?;
        self.reservations[request_slot] = pages;
        self.slot_active[request_slot] = true;
        Ok(())
    }

    /// Attach immutable prefix pages to an empty request slot and restore the
    /// recurrent convolution state captured at the same token boundary.
    /// Transactional: if GPU update or checkpoint restore fails, retained page
    /// references and block-table entries are rolled back cleanly.
    pub(crate) fn attach_prefix(
        &mut self,
        runtime: &CudaRuntime,
        request_slot: usize,
        prefix_tokens: usize,
        physical_pages: &[u32],
        checkpoints: &ConvCheckpointPool,
        checkpoint_slot: u32,
    ) -> Result<()> {
        ensure!(prefix_tokens > 0, "attached prefix cannot be empty");
        ensure!(
            prefix_tokens.is_multiple_of(self.page_size.value()),
            "attached prefix must be page aligned"
        );
        ensure!(
            physical_pages.len() == prefix_tokens / self.page_size.value(),
            "attached prefix page count mismatch"
        );
        ensure!(
            request_slot < self.allocated_tokens.len(),
            "request slot out of range"
        );
        ensure!(
            self.allocated_tokens[request_slot] == 0,
            "prefix can only attach to an empty request slot"
        );
        ensure!(
            self.slot_active[request_slot],
            "request slot has no active KV reservation"
        );
        {
            let table = self.block_tables.slot(request_slot)?;
            ensure!(
                physical_pages.len() <= table.len(),
                "attached prefix exceeds block table capacity"
            );
            ensure!(
                table[..physical_pages.len()]
                    .iter()
                    .all(|page| *page == u32::MAX),
                "prefix destination block table is not empty"
            );
        }

        self.allocator
            .retain_pages(physical_pages)
            .map_err(anyhow::Error::new)?;

        let apply_result = (|| -> Result<()> {
            self.gpu_batch
                .update_block_table_range(runtime, request_slot, 0, physical_pages)?;
            let mut convolution_index = 0usize;
            for layer in &mut self.layers {
                if let BatchLayerCache::Conv(states) = layer {
                    checkpoints.restore_layer(
                        runtime,
                        checkpoint_slot,
                        convolution_index,
                        states,
                        request_slot,
                    )?;
                    convolution_index += 1;
                }
            }
            Ok(())
        })();

        if let Err(error) = apply_result {
            self.allocator.release_pages_slice(physical_pages);
            return Err(error);
        }

        let table = self.block_tables.slot_mut(request_slot)?;
        table[..physical_pages.len()].copy_from_slice(physical_pages);
        self.allocated_tokens[request_slot] = prefix_tokens;
        Ok(())
    }

    /// Extends an already-attached immutable prefix for a request that has not
    /// executed any suffix prefill yet. Transactional: rolls back retained
    /// references if GPU block-table update or checkpoint restore fails.
    pub(crate) fn extend_attached_prefix(
        &mut self,
        runtime: &CudaRuntime,
        request_slot: usize,
        prefix_tokens: std::ops::Range<usize>,
        physical_pages: &[u32],
        checkpoints: &ConvCheckpointPool,
        checkpoint_slot: u32,
    ) -> Result<usize> {
        let current_prefix_tokens = prefix_tokens.start;
        let new_prefix_tokens = prefix_tokens.end;
        ensure!(
            request_slot < self.allocated_tokens.len(),
            "request slot out of range"
        );
        ensure!(
            self.slot_active[request_slot],
            "prefix refresh requires an active request slot"
        );
        ensure!(
            current_prefix_tokens.is_multiple_of(self.page_size.value())
                && new_prefix_tokens.is_multiple_of(self.page_size.value()),
            "prefix refresh boundaries must be page aligned"
        );
        ensure!(
            new_prefix_tokens > current_prefix_tokens,
            "prefix refresh must extend the current prefix"
        );
        ensure!(
            self.allocated_tokens[request_slot] == current_prefix_tokens,
            "prefix refresh requires an untouched attached prefix"
        );

        let page_size = self.page_size.value();
        let current_pages = current_prefix_tokens / page_size;
        let new_pages = new_prefix_tokens / page_size;
        ensure!(
            physical_pages.len() == new_pages,
            "refreshed prefix physical page count mismatch"
        );
        let released = new_pages - current_pages;
        ensure!(
            self.reservations[request_slot] >= released,
            "refreshed prefix exceeds private reservation"
        );

        {
            let table = self.block_tables.slot(request_slot)?;
            ensure!(
                new_pages <= table.len(),
                "refreshed prefix exceeds block table capacity"
            );
            ensure!(
                table[..current_pages] == physical_pages[..current_pages],
                "refreshed prefix does not extend the currently attached path"
            );
            ensure!(
                table[current_pages..new_pages]
                    .iter()
                    .all(|page| *page == u32::MAX),
                "refreshed prefix overlaps already allocated private pages"
            );
        }

        let added_pages = &physical_pages[current_pages..new_pages];
        self.allocator
            .retain_pages(added_pages)
            .map_err(anyhow::Error::new)?;

        let apply_result = (|| -> Result<()> {
            self.gpu_batch.update_block_table_range(
                runtime,
                request_slot,
                current_pages,
                added_pages,
            )?;
            let mut convolution_index = 0usize;
            for layer in &mut self.layers {
                if let BatchLayerCache::Conv(states) = layer {
                    checkpoints.restore_layer(
                        runtime,
                        checkpoint_slot,
                        convolution_index,
                        states,
                        request_slot,
                    )?;
                    convolution_index += 1;
                }
            }
            Ok(())
        })();

        if let Err(error) = apply_result {
            self.allocator.release_pages_slice(added_pages);
            return Err(error);
        }

        let table = self.block_tables.slot_mut(request_slot)?;
        table[current_pages..new_pages].copy_from_slice(added_pages);
        self.allocated_tokens[request_slot] = new_prefix_tokens;
        self.allocator
            .try_release_reservation(released)
            .map_err(anyhow::Error::new)?;
        self.reservations[request_slot] -= released;
        Ok(released)
    }

    /// Transactionally publishes a page-aligned, already-computed prefix.
    /// Evicts stale unreferenced LRU radix leaves on page-budget or checkpoint
    /// exhaustion. Pins KV pages BEFORE radix insertion and rolls back pins and
    /// checkpoint slot on any partial failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn publish_prefix_checkpoint(
        &mut self,
        runtime: &CudaRuntime,
        request_slot: usize,
        cache_namespace: u64,
        tokens: &[u32],
        prefix_tokens: usize,
        radix: &mut crate::cache::PageRadixCache,
        checkpoints: &mut ConvCheckpointPool,
    ) -> Result<bool> {
        let Some(mut plan) =
            radix.plan_publish_in_namespace(cache_namespace, tokens, prefix_tokens)
        else {
            return Ok(false);
        };
        if plan.already_has_checkpoint {
            return Ok(false);
        }
        ensure!(
            request_slot < self.allocated_tokens.len(),
            "request slot out of range"
        );
        ensure!(
            self.allocated_tokens[request_slot] >= prefix_tokens,
            "cannot publish prefix beyond allocated KV"
        );

        let page_count = prefix_tokens / self.page_size.value();
        let physical_pages = self.block_tables.slot(request_slot)?[..page_count].to_vec();
        ensure!(
            physical_pages.iter().all(|page| *page != u32::MAX),
            "published prefix contains unallocated KV pages"
        );

        let need_ckpt = usize::from(checkpoints.available() == 0);
        if plan.pages_over_budget > 0 || need_ckpt > 0 {
            self.evict_radix_entries(
                radix,
                checkpoints,
                plan.pages_over_budget,
                need_ckpt,
                &physical_pages,
            )?;
            let Some(updated_plan) =
                radix.plan_publish_in_namespace(cache_namespace, tokens, prefix_tokens)
            else {
                return Ok(false);
            };
            plan = updated_plan;
            if plan.already_has_checkpoint || plan.pages_over_budget > 0 {
                return Ok(false);
            }
        }

        let Some(checkpoint_slot) = checkpoints.acquire() else {
            return Ok(false);
        };

        let newly_cached = &physical_pages[plan.existing_pages..page_count];
        // Pin pages BEFORE modifying the radix tree so partial failure never
        // leaves unpinned pages published in the tree.
        if let Err(error) = self.allocator.pin_cached_pages(newly_cached) {
            let _ = checkpoints.release(checkpoint_slot);
            return Err(anyhow::Error::new(error));
        }

        let mut convolution_index = 0usize;
        for layer in &self.layers {
            if let BatchLayerCache::Conv(states) = layer {
                if let Err(error) = checkpoints.capture_layer(
                    runtime,
                    checkpoint_slot,
                    convolution_index,
                    states,
                    request_slot,
                ) {
                    let _ = self.allocator.unpin_cached_pages(newly_cached);
                    let _ = checkpoints.release(checkpoint_slot);
                    return Err(error);
                }
                convolution_index += 1;
            }
        }

        match radix.insert_checkpoint_in_namespace(
            cache_namespace,
            tokens,
            prefix_tokens,
            &physical_pages,
            checkpoint_slot,
        ) {
            Ok(inserted) => {
                debug_assert_eq!(inserted, newly_cached);
                Ok(true)
            }
            Err(error) => {
                let _ = self.allocator.unpin_cached_pages(newly_cached);
                let _ = checkpoints.release(checkpoint_slot);
                Err(error)
            }
        }
    }
}
