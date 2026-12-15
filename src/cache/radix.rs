use std::collections::HashMap;

use anyhow::{Result, ensure};
use serde::Serialize;

use super::KvPageSize;

pub const DEFAULT_CACHE_NAMESPACE: u64 = 0;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct PrefixCacheSnapshot {
    pub nodes: usize,
    pub cached_pages: usize,
    pub checkpoints: usize,
    pub hits: u64,
    pub misses: u64,
    pub matched_tokens: u64,
    pub evicted_pages: u64,
    pub evicted_checkpoints: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixMatch {
    pub token_len: usize,
    pub checkpoint_slot: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PublishPlan {
    pub existing_pages: usize,
    pub new_pages: usize,
    pub pages_over_budget: usize,
    pub already_has_checkpoint: bool,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct EvictedResources {
    pub pages: Vec<u32>,
    pub checkpoint_slots: Vec<u32>,
}

struct RadixNode {
    namespace: Option<u64>,
    parent: Option<usize>,
    parent_key: Option<Box<[u32]>>,
    children: HashMap<Box<[u32]>, usize>,
    physical_page: Option<u32>,
    checkpoint_slot: Option<u32>,
    token_len: usize,
    last_access: u64,
}

impl RadixNode {
    fn root(namespace: u64) -> Self {
        Self {
            namespace: Some(namespace),
            parent: None,
            parent_key: None,
            children: HashMap::new(),
            physical_page: None,
            checkpoint_slot: None,
            token_len: 0,
            last_access: 0,
        }
    }

    fn page(
        parent: usize,
        parent_key: Box<[u32]>,
        physical_page: u32,
        token_len: usize,
        last_access: u64,
    ) -> Self {
        Self {
            namespace: None,
            parent: Some(parent),
            parent_key: Some(parent_key),
            children: HashMap::new(),
            physical_page: Some(physical_page),
            checkpoint_slot: None,
            token_len,
            last_access,
        }
    }
}

/// CPU-side radix index over page-sized token blocks with bounded leaf-LRU
/// eviction and per-namespace root isolation.
///
/// The radix tree never owns GPU tensors itself. Each non-root node owns one
/// immutable physical KV page through `KvPageAllocator::pin_cached_pages`, and
/// selected nodes additionally reference a GPU convolution-state checkpoint.
/// Distinct namespaces have disjoint root nodes so tenants never share KV
/// pages, radix lookups, or recurrent checkpoints, while global LRU eviction
/// reclaims cold unreferenced leaves across all namespaces under VRAM pressure.
pub struct PageRadixCache {
    page_size: usize,
    namespace_roots: HashMap<u64, usize>,
    nodes: Vec<Option<RadixNode>>,
    free_nodes: Vec<usize>,
    live_nodes: usize,
    max_cached_pages: usize,
    cached_pages: usize,
    checkpoints: usize,
    clock: u64,
    hits: u64,
    misses: u64,
    matched_tokens: u64,
    evicted_pages: u64,
    evicted_checkpoints: u64,
}

impl PageRadixCache {
    pub fn new(page_size: KvPageSize, max_cached_pages: usize) -> Result<Self> {
        ensure!(
            max_cached_pages > 0,
            "radix cache requires a positive page budget"
        );
        let mut namespace_roots = HashMap::new();
        namespace_roots.insert(DEFAULT_CACHE_NAMESPACE, 0);
        Ok(Self {
            page_size: page_size.value(),
            namespace_roots,
            nodes: vec![Some(RadixNode::root(DEFAULT_CACHE_NAMESPACE))],
            free_nodes: Vec::new(),
            live_nodes: 1,
            max_cached_pages,
            cached_pages: 0,
            checkpoints: 0,
            clock: 0,
            hits: 0,
            misses: 0,
            matched_tokens: 0,
            evicted_pages: 0,
            evicted_checkpoints: 0,
        })
    }

    fn root_for_namespace(&self, namespace: u64) -> Option<usize> {
        self.namespace_roots.get(&namespace).copied()
    }

    fn get_or_create_namespace_root(&mut self, namespace: u64) -> usize {
        if let Some(&id) = self.namespace_roots.get(&namespace) {
            return id;
        }
        let id = self.alloc_node(RadixNode::root(namespace));
        self.namespace_roots.insert(namespace, id);
        id
    }

    fn node(&self, id: usize) -> &RadixNode {
        self.nodes[id]
            .as_ref()
            .expect("radix node id must reference a live node")
    }

    fn node_mut(&mut self, id: usize) -> &mut RadixNode {
        self.nodes[id]
            .as_mut()
            .expect("radix node id must reference a live node")
    }

    fn alloc_node(&mut self, node: RadixNode) -> usize {
        self.live_nodes += 1;
        if let Some(id) = self.free_nodes.pop() {
            debug_assert!(self.nodes[id].is_none());
            self.nodes[id] = Some(node);
            id
        } else {
            let id = self.nodes.len();
            self.nodes.push(Some(node));
            id
        }
    }

    /// Finds the deepest prefix that has both immutable KV pages and a matching
    /// convolution-state checkpoint. Updates admission hit/miss statistics.
    #[cfg(test)]
    pub fn longest_checkpoint(
        &mut self,
        tokens: &[u32],
        maximum_tokens: usize,
        physical_pages: &mut Vec<u32>,
    ) -> Option<PrefixMatch> {
        let hit = self.probe_checkpoint(tokens, maximum_tokens, physical_pages);
        self.record_admission_lookup(hit);
        hit
    }

    /// Records admission hit/miss statistics after a request is actually
    /// admitted so rejected requests do not distort prefix-cache telemetry.
    pub fn record_admission_lookup(&mut self, hit: Option<PrefixMatch>) {
        if let Some(hit) = hit {
            self.hits = self.hits.saturating_add(1);
            self.matched_tokens = self
                .matched_tokens
                .saturating_add(u64::try_from(hit.token_len).unwrap_or(u64::MAX));
        } else {
            self.misses = self.misses.saturating_add(1);
        }
    }

    /// Looks up the deepest matching checkpoint in the default namespace.
    pub fn probe_checkpoint(
        &mut self,
        tokens: &[u32],
        maximum_tokens: usize,
        physical_pages: &mut Vec<u32>,
    ) -> Option<PrefixMatch> {
        self.probe_checkpoint_in_namespace(
            DEFAULT_CACHE_NAMESPACE,
            tokens,
            maximum_tokens,
            physical_pages,
        )
    }

    /// Looks up the deepest matching checkpoint within `namespace` without
    /// altering admission hit/miss counters. Access timestamps are updated for
    /// LRU eviction.
    pub fn probe_checkpoint_in_namespace(
        &mut self,
        namespace: u64,
        tokens: &[u32],
        maximum_tokens: usize,
        physical_pages: &mut Vec<u32>,
    ) -> Option<PrefixMatch> {
        physical_pages.clear();
        let usable_tokens = tokens.len().min(maximum_tokens);
        let page_count = usable_tokens / self.page_size;
        if page_count == 0 {
            return None;
        }
        let mut node_id = self.root_for_namespace(namespace)?;

        self.clock = self.clock.saturating_add(1);
        let access = self.clock;
        let mut best = None;
        let mut best_pages = 0usize;

        for page_index in 0..page_count {
            let start = page_index * self.page_size;
            let end = start + self.page_size;
            let block = &tokens[start..end];
            let Some(&child) = self.node(node_id).children.get(block) else {
                break;
            };
            node_id = child;
            let node = self.node_mut(node_id);
            node.last_access = access;
            physical_pages.push(
                node.physical_page
                    .expect("non-root radix node must own a physical page"),
            );
            if let Some(checkpoint_slot) = node.checkpoint_slot {
                best = Some(PrefixMatch {
                    token_len: node.token_len,
                    checkpoint_slot,
                });
                best_pages = physical_pages.len();
            }
        }

        if let Some(hit) = best {
            physical_pages.truncate(best_pages);
            Some(hit)
        } else {
            physical_pages.clear();
            None
        }
    }

    /// Computes how many existing/new pages a prefix publication would need
    /// in the default namespace without mutating the tree.
    pub fn plan_publish(&self, tokens: &[u32], prefix_tokens: usize) -> Option<PublishPlan> {
        self.plan_publish_in_namespace(DEFAULT_CACHE_NAMESPACE, tokens, prefix_tokens)
    }

    /// Computes how many existing/new pages a prefix publication would need
    /// within `namespace` without mutating the tree.
    pub fn plan_publish_in_namespace(
        &self,
        namespace: u64,
        tokens: &[u32],
        prefix_tokens: usize,
    ) -> Option<PublishPlan> {
        if prefix_tokens == 0
            || prefix_tokens > tokens.len()
            || !prefix_tokens.is_multiple_of(self.page_size)
        {
            return None;
        }
        let page_count = prefix_tokens / self.page_size;
        let mut existing_pages = 0usize;
        let mut already_has_checkpoint = false;
        if let Some(mut node_id) = self.root_for_namespace(namespace) {
            for page_index in 0..page_count {
                let start = page_index * self.page_size;
                let end = start + self.page_size;
                let block = &tokens[start..end];
                let Some(&child) = self.node(node_id).children.get(block) else {
                    break;
                };
                node_id = child;
                existing_pages += 1;
            }
            already_has_checkpoint =
                existing_pages == page_count && self.node(node_id).checkpoint_slot.is_some();
        }
        let new_pages = page_count - existing_pages;
        let pages_over_budget = self
            .cached_pages
            .saturating_add(new_pages)
            .saturating_sub(self.max_cached_pages);
        Some(PublishPlan {
            existing_pages,
            new_pages,
            pages_over_budget,
            already_has_checkpoint,
        })
    }

    /// Returns whether a page-aligned prefix can be published without eviction
    /// within the fixed radix page budget.
    pub fn can_publish(&self, tokens: &[u32], prefix_tokens: usize) -> bool {
        self.can_publish_in_namespace(DEFAULT_CACHE_NAMESPACE, tokens, prefix_tokens)
    }

    pub fn can_publish_in_namespace(
        &self,
        namespace: u64,
        tokens: &[u32],
        prefix_tokens: usize,
    ) -> bool {
        self.plan_publish_in_namespace(namespace, tokens, prefix_tokens)
            .is_some_and(|plan| !plan.already_has_checkpoint && plan.pages_over_budget == 0)
    }

    /// Evicts LRU unreferenced leaf nodes until at least `target_pages` physical
    /// pages and at least `target_checkpoints` checkpoint slots have been
    /// reclaimed, or no further evictable leaves exist.
    ///
    /// `can_evict_page(page)` must return true ONLY when no active request
    /// holds a reference to `page` (and the page is not protected by an
    /// in-progress admission).
    pub fn evict_lru(
        &mut self,
        target_pages: usize,
        target_checkpoints: usize,
        can_evict_page: impl Fn(u32) -> bool,
    ) -> EvictedResources {
        let mut evicted = EvictedResources::default();
        while evicted.pages.len() < target_pages
            || evicted.checkpoint_slots.len() < target_checkpoints
        {
            let mut victim: Option<(usize, u64)> = None;
            for (id, slot) in self.nodes.iter().enumerate().skip(1) {
                let Some(node) = slot.as_ref() else {
                    continue;
                };
                if !node.children.is_empty() {
                    continue;
                }
                let Some(page) = node.physical_page else {
                    continue;
                };
                if !can_evict_page(page) {
                    continue;
                }
                if victim.is_none_or(|(_, best_access)| node.last_access < best_access) {
                    victim = Some((id, node.last_access));
                }
            }

            let Some((victim_id, _)) = victim else {
                break;
            };
            self.remove_leaf_and_prune_orphans(victim_id, &can_evict_page, &mut evicted);
        }
        evicted
    }

    fn remove_leaf_and_prune_orphans(
        &mut self,
        start_id: usize,
        can_evict_page: &impl Fn(u32) -> bool,
        evicted: &mut EvictedResources,
    ) {
        let mut current = start_id;
        while current != 0 {
            let node = self.nodes[current]
                .take()
                .expect("victim radix node must exist");
            debug_assert!(node.children.is_empty());
            self.live_nodes -= 1;
            self.free_nodes.push(current);

            if let Some(page) = node.physical_page {
                self.cached_pages -= 1;
                self.evicted_pages = self.evicted_pages.saturating_add(1);
                evicted.pages.push(page);
            }
            if let Some(checkpoint_slot) = node.checkpoint_slot {
                self.checkpoints -= 1;
                self.evicted_checkpoints = self.evicted_checkpoints.saturating_add(1);
                evicted.checkpoint_slots.push(checkpoint_slot);
            }

            let Some(parent_id) = node.parent else {
                break;
            };
            let key = node
                .parent_key
                .expect("non-root radix node must record parent key");
            let removed = self.node_mut(parent_id).children.remove(&key);
            debug_assert_eq!(removed, Some(current));

            // Immediately prune parent if it became a checkpoint-less evictable
            // orphan leaf, or reclaim an empty non-default namespace root.
            if parent_id == 0 {
                break;
            }
            let parent = self.node(parent_id);
            if parent.parent.is_none() {
                if parent.children.is_empty()
                    && let Some(ns) = parent.namespace
                    && ns != DEFAULT_CACHE_NAMESPACE
                {
                    let removed_root = self.namespace_roots.remove(&ns);
                    debug_assert_eq!(removed_root, Some(parent_id));
                    self.nodes[parent_id] = None;
                    self.live_nodes -= 1;
                    self.free_nodes.push(parent_id);
                }
                break;
            }
            let is_orphan = parent.children.is_empty()
                && parent.checkpoint_slot.is_none()
                && parent.physical_page.is_some_and(can_evict_page);
            if is_orphan {
                current = parent_id;
            } else {
                break;
            }
        }
    }

    /// Inserts a checkpoint in the default namespace.
    pub fn insert_checkpoint(
        &mut self,
        tokens: &[u32],
        prefix_tokens: usize,
        physical_pages: &[u32],
        checkpoint_slot: u32,
    ) -> Result<Vec<u32>> {
        self.insert_checkpoint_in_namespace(
            DEFAULT_CACHE_NAMESPACE,
            tokens,
            prefix_tokens,
            physical_pages,
            checkpoint_slot,
        )
    }

    /// Inserts a checkpoint within `namespace` and returns only physical pages
    /// that became newly owned by radix nodes. Callers should validate and pin
    /// those pages before or transactionally with insertion.
    pub fn insert_checkpoint_in_namespace(
        &mut self,
        namespace: u64,
        tokens: &[u32],
        prefix_tokens: usize,
        physical_pages: &[u32],
        checkpoint_slot: u32,
    ) -> Result<Vec<u32>> {
        ensure!(prefix_tokens > 0, "cached prefix cannot be empty");
        ensure!(
            prefix_tokens <= tokens.len(),
            "cached prefix exceeds token input"
        );
        ensure!(
            prefix_tokens.is_multiple_of(self.page_size),
            "cached prefix must be page aligned"
        );
        let page_count = prefix_tokens / self.page_size;
        ensure!(
            physical_pages.len() == page_count,
            "cached prefix physical page count mismatch"
        );
        ensure!(
            self.can_publish_in_namespace(namespace, tokens, prefix_tokens),
            "radix cache prefix cannot be published"
        );

        self.clock = self.clock.saturating_add(1);
        let access = self.clock;
        let mut node_id = self.get_or_create_namespace_root(namespace);
        let mut newly_cached_pages = Vec::new();

        for (page_index, &physical_page) in physical_pages.iter().enumerate() {
            let start = page_index * self.page_size;
            let end = start + self.page_size;
            let block = &tokens[start..end];
            if let Some(&child) = self.node(node_id).children.get(block) {
                node_id = child;
                self.node_mut(node_id).last_access = access;
                continue;
            }

            let key: Box<[u32]> = block.to_vec().into_boxed_slice();
            let child = self.alloc_node(RadixNode::page(
                node_id,
                key.clone(),
                physical_page,
                end,
                access,
            ));
            self.node_mut(node_id).children.insert(key, child);
            node_id = child;
            newly_cached_pages.push(physical_page);
        }

        ensure!(
            self.node(node_id).checkpoint_slot.is_none(),
            "radix checkpoint already exists"
        );
        let target = self.node_mut(node_id);
        target.checkpoint_slot = Some(checkpoint_slot);
        target.last_access = access;
        self.cached_pages = self
            .cached_pages
            .checked_add(newly_cached_pages.len())
            .ok_or_else(|| anyhow::anyhow!("radix cached page count overflow"))?;
        self.checkpoints = self.checkpoints.saturating_add(1);
        Ok(newly_cached_pages)
    }

    pub fn verify_invariants(&self) -> Result<()> {
        ensure!(self.nodes[0].is_some(), "radix root node missing");
        let mut live = 0usize;
        let mut pages = 0usize;
        let mut checkpoints = 0usize;
        for (id, slot) in self.nodes.iter().enumerate() {
            let Some(node) = slot.as_ref() else {
                continue;
            };
            live += 1;
            if let Some(ns) = node.namespace {
                ensure!(
                    node.parent.is_none(),
                    "namespace root node {id} must not have parent"
                );
                ensure!(
                    node.physical_page.is_none(),
                    "namespace root node {id} must not own physical page"
                );
                ensure!(
                    self.namespace_roots.get(&ns) == Some(&id),
                    "namespace root map mismatch for ns={ns} node={id}"
                );
            } else {
                let parent_id = node
                    .parent
                    .ok_or_else(|| anyhow::anyhow!("non-root node {id} missing parent"))?;
                let parent = self
                    .nodes
                    .get(parent_id)
                    .and_then(|s| s.as_ref())
                    .ok_or_else(|| {
                        anyhow::anyhow!("node {id} references dead parent {parent_id}")
                    })?;
                let key = node
                    .parent_key
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("non-root node {id} missing parent key"))?;
                ensure!(
                    parent.children.get(key) == Some(&id),
                    "parent {parent_id} missing child link to {id}"
                );
                ensure!(
                    node.physical_page.is_some(),
                    "non-root node {id} missing physical page"
                );
                pages += 1;
            }
            if node.checkpoint_slot.is_some() {
                checkpoints += 1;
            }
            for &child_id in node.children.values() {
                let child = self
                    .nodes
                    .get(child_id)
                    .and_then(|s| s.as_ref())
                    .ok_or_else(|| anyhow::anyhow!("node {id} references dead child {child_id}"))?;
                ensure!(child.parent == Some(id), "child {child_id} parent mismatch");
            }
        }
        ensure!(
            live == self.live_nodes,
            "live node count mismatch: tracked={} actual={live}",
            self.live_nodes
        );
        ensure!(
            live + self.free_nodes.len() == self.nodes.len(),
            "radix slab accounting mismatch"
        );
        ensure!(
            pages == self.cached_pages,
            "cached_pages mismatch: tracked={} actual={pages}",
            self.cached_pages
        );
        ensure!(
            self.cached_pages <= self.max_cached_pages,
            "cached_pages {} exceeds budget {}",
            self.cached_pages,
            self.max_cached_pages
        );
        ensure!(
            checkpoints == self.checkpoints,
            "checkpoints mismatch: tracked={} actual={checkpoints}",
            self.checkpoints
        );
        Ok(())
    }

    pub fn snapshot(&self) -> PrefixCacheSnapshot {
        PrefixCacheSnapshot {
            nodes: self.live_nodes,
            cached_pages: self.cached_pages,
            checkpoints: self.checkpoints,
            hits: self.hits,
            misses: self.misses,
            matched_tokens: self.matched_tokens,
            evicted_pages: self.evicted_pages,
            evicted_checkpoints: self.evicted_checkpoints,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(pages: usize) -> Vec<u32> {
        (0..pages * 16).map(|value| value as u32).collect()
    }

    fn tokens_offset(offset: u32, pages: usize) -> Vec<u32> {
        (0..pages * 16).map(|value| offset + value as u32).collect()
    }

    #[test]
    fn longest_match_stops_at_deepest_checkpoint() -> Result<()> {
        let mut cache = PageRadixCache::new(KvPageSize::P16, 16)?;
        let input = tokens(4);
        assert!(cache.can_publish(&input, 32));
        assert_eq!(cache.insert_checkpoint(&input, 32, &[4, 5], 7)?, vec![4, 5]);
        assert!(cache.can_publish(&input, 64));
        assert_eq!(
            cache.insert_checkpoint(&input, 64, &[99, 98, 6, 7], 8)?,
            vec![6, 7]
        );

        let mut pages = Vec::new();
        let hit = cache
            .longest_checkpoint(&input, 63, &mut pages)
            .expect("prefix hit");
        assert_eq!(hit.token_len, 32);
        assert_eq!(hit.checkpoint_slot, 7);
        assert_eq!(pages, [4, 5]);

        let hit = cache
            .longest_checkpoint(&input, 64, &mut pages)
            .expect("long prefix hit");
        assert_eq!(hit.token_len, 64);
        assert_eq!(hit.checkpoint_slot, 8);
        assert_eq!(pages, [4, 5, 6, 7]);
        cache.verify_invariants()?;
        Ok(())
    }

    #[test]
    fn refresh_probe_does_not_change_admission_statistics() -> Result<()> {
        let mut cache = PageRadixCache::new(KvPageSize::P16, 16)?;
        let input = tokens(2);
        cache.insert_checkpoint(&input, 32, &[1, 2], 3)?;
        let mut pages = Vec::new();
        assert!(cache.probe_checkpoint(&input, 32, &mut pages).is_some());
        assert_eq!(cache.snapshot().hits, 0);
        assert_eq!(cache.snapshot().misses, 0);
        assert_eq!(cache.snapshot().matched_tokens, 0);
        cache.verify_invariants()?;
        Ok(())
    }

    #[test]
    fn page_budget_counts_only_new_radix_nodes() -> Result<()> {
        let mut cache = PageRadixCache::new(KvPageSize::P16, 3)?;
        let input = tokens(4);
        cache.insert_checkpoint(&input, 32, &[1, 2], 1)?;
        assert!(cache.can_publish(&input, 48));
        cache.insert_checkpoint(&input, 48, &[9, 9, 3], 2)?;
        assert!(!cache.can_publish(&input, 64));
        assert_eq!(cache.snapshot().cached_pages, 3);
        cache.verify_invariants()?;
        Ok(())
    }

    #[test]
    fn lru_eviction_reclaims_coldest_leaves_and_prunes_orphans() -> Result<()> {
        let mut cache = PageRadixCache::new(KvPageSize::P16, 4)?;
        let a = tokens_offset(100, 2); // 2 pages: [10, 11], checkpoint 0
        let b = tokens_offset(200, 2); // 2 pages: [20, 21], checkpoint 1
        cache.insert_checkpoint(&a, 32, &[10, 11], 0)?;
        cache.insert_checkpoint(&b, 32, &[20, 21], 1)?;
        // Touch `a` so `b` becomes LRU
        let mut matched = Vec::new();
        assert!(cache.probe_checkpoint(&a, 32, &mut matched).is_some());

        // Evict 2 pages -> should evict leaf page 21 (checkpoint 1) and prune orphan page 20
        let evicted = cache.evict_lru(2, 0, |_| true);
        assert_eq!(evicted.pages, vec![21, 20]);
        assert_eq!(evicted.checkpoint_slots, vec![1]);
        assert_eq!(cache.snapshot().cached_pages, 2);
        assert_eq!(cache.snapshot().checkpoints, 1);
        assert!(cache.probe_checkpoint(&b, 32, &mut matched).is_none());
        assert!(cache.probe_checkpoint(&a, 32, &mut matched).is_some());
        cache.verify_invariants()?;
        Ok(())
    }

    #[test]
    fn eviction_never_reclaims_active_or_internal_nodes() -> Result<()> {
        let mut cache = PageRadixCache::new(KvPageSize::P16, 6)?;
        let shared = tokens(3);
        // Checkpoint at 16 tokens (page 1, ckpt 0) and 48 tokens (pages 1,2,3, ckpt 1)
        cache.insert_checkpoint(&shared, 16, &[1], 0)?;
        cache.insert_checkpoint(&shared, 48, &[1, 2, 3], 1)?;

        // If leaf page 3 is actively referenced by a running request, NOTHING can be evicted
        let evicted = cache.evict_lru(1, 1, |p| p != 3);
        assert!(evicted.pages.is_empty());
        assert!(evicted.checkpoint_slots.is_empty());
        assert_eq!(cache.snapshot().cached_pages, 3);

        // Once page 3 is released, evicting 1 checkpoint evicts leaf 3 and prunes orphan 2,
        // while keeping internal checkpoint node 1 intact!
        let evicted = cache.evict_lru(1, 1, |_| true);
        assert_eq!(evicted.pages, vec![3, 2]);
        assert_eq!(evicted.checkpoint_slots, vec![1]);
        assert_eq!(cache.snapshot().cached_pages, 1);
        assert_eq!(cache.snapshot().checkpoints, 1);

        let mut matched = Vec::new();
        let hit = cache
            .probe_checkpoint(&shared, 48, &mut matched)
            .expect("prefix 16 must remain intact");
        assert_eq!(hit.token_len, 16);
        assert_eq!(hit.checkpoint_slot, 0);
        assert_eq!(matched, vec![1]);
        cache.verify_invariants()?;
        Ok(())
    }

    #[test]
    fn high_churn_eviction_reuses_node_slab_without_unbounded_growth() -> Result<()> {
        let mut cache = PageRadixCache::new(KvPageSize::P16, 8)?;
        for i in 0..200u32 {
            let prompt = tokens_offset(i * 1000, 2);
            let plan = cache.plan_publish(&prompt, 32).expect("valid plan");
            if plan.pages_over_budget > 0 {
                let evicted = cache.evict_lru(plan.pages_over_budget, 0, |_| true);
                assert!(!evicted.pages.is_empty());
            }
            cache.insert_checkpoint(&prompt, 32, &[i * 2, i * 2 + 1], i % 4)?;
            cache.verify_invariants()?;
        }
        assert!(
            cache.nodes.len() <= 16,
            "slab must reuse evicted node slots"
        );
        assert!(cache.snapshot().cached_pages <= 8);
        Ok(())
    }

    #[test]
    fn namespace_isolation_prevents_cross_tenant_reuse_and_prunes_empty_roots() -> Result<()> {
        let mut cache = PageRadixCache::new(KvPageSize::P16, 4)?;
        let shared_prompt = tokens(2);

        // Tenant 1 publishes prefix on pages [10, 11], ckpt 0.
        cache.insert_checkpoint_in_namespace(1, &shared_prompt, 32, &[10, 11], 0)?;
        cache.verify_invariants()?;

        // Tenant 2 with identical tokens MUST miss completely.
        let mut matched = Vec::new();
        assert!(
            cache
                .probe_checkpoint_in_namespace(2, &shared_prompt, 32, &mut matched)
                .is_none()
        );
        assert!(matched.is_empty());

        // Tenant 1 hits its own prefix.
        let hit1 = cache
            .probe_checkpoint_in_namespace(1, &shared_prompt, 32, &mut matched)
            .expect("tenant 1 must hit");
        assert_eq!(hit1.token_len, 32);
        assert_eq!(hit1.checkpoint_slot, 0);
        assert_eq!(matched, vec![10, 11]);

        // Tenant 2 publishes the exact same tokens under distinct pages [20, 21], ckpt 1.
        cache.insert_checkpoint_in_namespace(2, &shared_prompt, 32, &[20, 21], 1)?;
        cache.verify_invariants()?;

        // Tenant 2 hits ONLY its own pages & checkpoint.
        let hit2 = cache
            .probe_checkpoint_in_namespace(2, &shared_prompt, 32, &mut matched)
            .expect("tenant 2 must hit");
        assert_eq!(hit2.checkpoint_slot, 1);
        assert_eq!(matched, vec![20, 21]);

        // Evicting 2 pages reclaims older tenant 1 (pages [11, 10], ckpt 0) AND prunes tenant 1's empty root!
        let evicted = cache.evict_lru(2, 0, |_| true);
        assert_eq!(evicted.pages, vec![11, 10]);
        assert_eq!(evicted.checkpoint_slots, vec![0]);
        assert!(!cache.namespace_roots.contains_key(&1));
        assert!(cache.namespace_roots.contains_key(&2));
        assert!(
            cache
                .probe_checkpoint_in_namespace(1, &shared_prompt, 32, &mut matched)
                .is_none()
        );
        assert!(
            cache
                .probe_checkpoint_in_namespace(2, &shared_prompt, 32, &mut matched)
                .is_some()
        );
        cache.verify_invariants()?;
        Ok(())
    }
}
