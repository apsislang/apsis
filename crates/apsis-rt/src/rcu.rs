//! Epoch-based read-copy-update (RCU) cells.
//!
//! Readers are wait-free: entering a read section is one `SeqCst` store of the current epoch into
//! the reader's own slot plus one pointer load, and leaving is one store. Writers publish a new
//! value with an atomic pointer swap, advance the global epoch, and reclaim the old value only
//! once every reader that could still see it has left its read section (a grace period).
//!
//! Correctness argument (all operations `SeqCst`): a writer swaps the pointer, then increments
//! the epoch to `e`, then scans reader slots. A reader stores its observed epoch, then loads the
//! pointer. If the writer's scan sees the reader's slot as idle, the reader's store comes later
//! in the total order, so its pointer load also comes after the swap and returns the new value.
//! If the scan sees an epoch `< e`, the reader may hold the old value and the writer waits. An
//! epoch `>= e` was loaded after the increment, hence after the swap.

use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const UNCLAIMED: u64 = u64::MAX;
const IDLE: u64 = 0;

#[repr(align(128))]
struct Slot(AtomicU64);

/// Shared epoch clock and reader registry.
pub struct RcuDomain {
    epoch: AtomicU64,
    slots: Box<[Slot]>,
}

impl RcuDomain {
    /// A domain supporting up to `max_readers` concurrently registered reader threads.
    pub fn new(max_readers: usize) -> Arc<Self> {
        Arc::new(Self {
            epoch: AtomicU64::new(1),
            slots: (0..max_readers.max(1))
                .map(|_| Slot(AtomicU64::new(UNCLAIMED)))
                .collect(),
        })
    }

    /// Claims a reader slot. Each thread that reads RCU cells needs its own token.
    pub fn register(self: &Arc<Self>) -> Option<ReaderToken> {
        for (i, s) in self.slots.iter().enumerate() {
            if s.0
                .compare_exchange(UNCLAIMED, IDLE, Ordering::SeqCst, Ordering::Relaxed)
                .is_ok()
            {
                return Some(ReaderToken {
                    domain: Arc::clone(self),
                    slot: i,
                });
            }
        }
        None
    }

    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::SeqCst)
    }

    /// Advances the epoch and returns the new value.
    fn advance(&self) -> u64 {
        self.epoch.fetch_add(1, Ordering::SeqCst) + 1
    }

    /// Whether every reader that entered before `epoch` has left.
    fn grace_elapsed(&self, epoch: u64) -> bool {
        self.slots.iter().all(|s| {
            let v = s.0.load(Ordering::SeqCst);
            v == UNCLAIMED || v == IDLE || v >= epoch
        })
    }

    /// Blocks until all pre-existing read sections have finished.
    pub fn synchronize(&self) {
        let e = self.advance();
        let mut spins = 0u32;
        while !self.grace_elapsed(e) {
            spins += 1;
            if spins < 128 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }

    /// Readers currently inside a read section.
    pub fn active_readers(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| !matches!(s.0.load(Ordering::SeqCst), UNCLAIMED | IDLE))
            .count()
    }
}

/// A registered reader. Not `Clone`: one per thread.
pub struct ReaderToken {
    domain: Arc<RcuDomain>,
    slot: usize,
}

impl ReaderToken {
    /// Enters a read section on `cell`. The guard dereferences to the current value.
    pub fn read<'a, T>(&'a mut self, cell: &'a RcuCell<T>) -> RcuGuard<'a, T> {
        debug_assert!(
            Arc::ptr_eq(&self.domain, &cell.domain),
            "token from another domain"
        );
        let slot = &self.domain.slots[self.slot].0;
        slot.store(self.domain.epoch.load(Ordering::SeqCst), Ordering::SeqCst);
        let ptr = cell.ptr.load(Ordering::SeqCst);
        RcuGuard {
            slot,
            ptr,
            _cell: cell,
        }
    }
}

impl Drop for ReaderToken {
    fn drop(&mut self) {
        self.domain.slots[self.slot]
            .0
            .store(UNCLAIMED, Ordering::SeqCst);
    }
}

/// An active read section.
pub struct RcuGuard<'a, T> {
    slot: &'a AtomicU64,
    ptr: *const T,
    _cell: &'a RcuCell<T>,
}

impl<T> std::ops::Deref for RcuGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        // SAFETY: the value cannot be reclaimed while this reader's slot holds an epoch older
        // than the writer's retirement epoch (see module docs).
        unsafe { &*self.ptr }
    }
}

impl<T> Drop for RcuGuard<'_, T> {
    fn drop(&mut self) {
        self.slot.store(IDLE, Ordering::SeqCst);
    }
}

/// A pointer-sized cell whose value can be replaced while readers keep using the old one.
pub struct RcuCell<T> {
    ptr: AtomicPtr<T>,
    domain: Arc<RcuDomain>,
    retired: Mutex<Vec<(u64, Box<T>)>>,
    swaps: AtomicU64,
}

// SAFETY: readers only get `&T`; writers move `T` across threads.
unsafe impl<T: Send + Sync> Send for RcuCell<T> {}
unsafe impl<T: Send + Sync> Sync for RcuCell<T> {}

impl<T> RcuCell<T> {
    pub fn new(domain: &Arc<RcuDomain>, value: T) -> Self {
        Self {
            ptr: AtomicPtr::new(Box::into_raw(Box::new(value))),
            domain: Arc::clone(domain),
            retired: Mutex::new(Vec::new()),
            swaps: AtomicU64::new(0),
        }
    }

    /// Publishes `value` without blocking. The previous value is retired and freed by a later
    /// `replace`/`reclaim` once its grace period has elapsed.
    pub fn replace(&self, value: T) {
        let old = self
            .ptr
            .swap(Box::into_raw(Box::new(value)), Ordering::SeqCst);
        let e = self.domain.advance();
        // SAFETY: `old` came from `Box::into_raw` and is no longer reachable from the cell.
        let boxed = unsafe { Box::from_raw(old) };
        if let Ok(mut r) = self.retired.lock() {
            r.push((e, boxed));
        }
        self.swaps.fetch_add(1, Ordering::Relaxed);
        self.reclaim();
    }

    /// Publishes `value` and blocks until no reader can still observe the previous one.
    pub fn replace_sync(&self, value: T) {
        self.replace(value);
        self.domain.synchronize();
        self.reclaim();
    }

    /// Frees retired values whose grace period has elapsed. Returns how many remain pending.
    pub fn reclaim(&self) -> usize {
        let Ok(mut r) = self.retired.lock() else {
            return 0;
        };
        r.retain(|(e, _)| !self.domain.grace_elapsed(*e));
        r.len()
    }

    /// Number of successful publications.
    pub fn swaps(&self) -> u64 {
        self.swaps.load(Ordering::Relaxed)
    }
}

impl<T> Drop for RcuCell<T> {
    fn drop(&mut self) {
        // SAFETY: `&mut self` proves no guard borrows this cell any more.
        unsafe { drop(Box::from_raw(self.ptr.load(Ordering::SeqCst))) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn readers_see_old_value_until_guard_drops_then_it_is_freed() {
        struct Tracked(u64, Arc<AtomicU64>);
        impl Drop for Tracked {
            fn drop(&mut self) {
                self.1.fetch_add(1, Ordering::SeqCst);
            }
        }
        let drops = Arc::new(AtomicU64::new(0));
        let d = RcuDomain::new(4);
        let cell = RcuCell::new(&d, Tracked(1, drops.clone()));
        let mut tok = d.register().unwrap();
        let g = tok.read(&cell);
        assert_eq!(g.0, 1);
        cell.replace(Tracked(2, drops.clone()));
        assert_eq!(g.0, 1, "reader keeps its snapshot");
        assert_eq!(
            drops.load(Ordering::SeqCst),
            0,
            "old value must not be freed under a reader"
        );
        assert_eq!(cell.reclaim(), 1);
        drop(g);
        assert_eq!(cell.reclaim(), 0);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert_eq!(tok.read(&cell).0, 2);
    }

    #[test]
    fn concurrent_readers_never_observe_torn_or_freed_values() {
        let d = RcuDomain::new(16);
        let cell = Arc::new(RcuCell::new(&d, vec![0u64; 64]));
        let stop = Arc::new(AtomicBool::new(false));
        // Ensure the publisher cannot finish before the readers get scheduled.
        let ready = Arc::new(std::sync::Barrier::new(5));
        let mut readers = Vec::new();
        for _ in 0..4 {
            let ready = Arc::clone(&ready);
            let mut tok = d.register().unwrap();
            let cell = Arc::clone(&cell);
            let stop = Arc::clone(&stop);
            readers.push(std::thread::spawn(move || {
                let mut reads = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    let g = tok.read(&cell);
                    if reads == 0 {
                        ready.wait();
                    }
                    let first = g[0];
                    assert!(g.iter().all(|&x| x == first), "torn snapshot");
                    reads += 1;
                }
                reads
            }));
        }
        ready.wait();
        for gen in 1..=2_000u64 {
            cell.replace(vec![gen; 64]);
        }
        cell.replace_sync(vec![u64::MAX; 64]);
        stop.store(true, Ordering::Relaxed);
        let total: u64 = readers.into_iter().map(|h| h.join().unwrap()).sum();
        assert!(total >= 4);
        assert_eq!(cell.reclaim(), 0);
        assert_eq!(cell.swaps(), 2_001);
    }

    #[test]
    fn reader_slots_are_bounded_and_recycled() {
        let d = RcuDomain::new(2);
        let a = d.register().unwrap();
        let _b = d.register().unwrap();
        assert!(d.register().is_none());
        drop(a);
        assert!(d.register().is_some());
    }
}
