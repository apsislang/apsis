//! Zero-copy DMA arenas and lock-free single-producer/single-consumer frame rings.
//!
//! A [`DmaRing`] owns one contiguous, page-aligned, zero-initialised arena split into fixed-size
//! slots. The producer side (a CSI-2 receiver, a LiDAR socket, or a V4L2 dequeue loop) writes
//! each frame straight into a slot. The consumer leases the slot as a borrowed `&[u8]`: no copy,
//! no allocation. Dropping the lease hands the slot back to the producer.
//!
//! The ring is wait-free on both sides. The only shared state is two monotonically increasing
//! counters, `head` (frames published) and `tail` (frames released), plus per-slot metadata that
//! is written before `head` is published with `Release` ordering and read after an `Acquire`.
//! When the consumer falls behind, the producer reports an overrun and drops the newest frame
//! instead of tearing a frame the consumer may still be reading.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::cell::UnsafeCell;
use std::io;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Page-aligned, zero-initialised memory region used as a DMA target.
pub struct DmaArena {
    ptr: NonNull<u8>,
    layout: Layout,
}

// SAFETY: the arena is a plain owned allocation. Concurrent access is mediated by `DmaRing`.
unsafe impl Send for DmaArena {}
unsafe impl Sync for DmaArena {}

impl DmaArena {
    /// Allocates `len` bytes aligned to `align` (a power of two, at least 64).
    pub fn new(len: usize, align: usize) -> io::Result<Self> {
        let align = align.max(64);
        let layout = Layout::from_size_align(len.max(1), align)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
        // SAFETY: layout has non-zero size.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw)
            .ok_or_else(|| io::Error::new(io::ErrorKind::OutOfMemory, "DMA arena allocation"))?;
        Ok(Self { ptr, layout })
    }

    pub fn len(&self) -> usize {
        self.layout.size()
    }

    pub fn is_empty(&self) -> bool {
        self.layout.size() == 0
    }

    pub fn align(&self) -> usize {
        self.layout.align()
    }

    /// Base address of the arena (for registering with an IOMMU or an RDMA memory region).
    pub fn base_addr(&self) -> usize {
        self.ptr.as_ptr() as usize
    }

    fn slot_ptr(&self, offset: usize) -> *mut u8 {
        debug_assert!(offset <= self.layout.size());
        // SAFETY: callers keep `offset` inside the allocation.
        unsafe { self.ptr.as_ptr().add(offset) }
    }
}

impl Drop for DmaArena {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with the same layout.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) }
    }
}

/// Per-frame metadata published alongside each slot.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FrameMeta {
    /// Source sequence number (CSI-2 frame number, V4L2 sequence, LiDAR rotation index).
    pub seq: u64,
    /// Monotonic capture timestamp in nanoseconds.
    pub timestamp_ns: u64,
    /// Valid bytes in the slot.
    pub len: u32,
    pub width: u32,
    pub height: u32,
    /// FourCC or MIPI data type of the payload.
    pub format: u32,
    /// Units (lines, packets) that arrived intact.
    pub units_ok: u32,
    /// Units the frame should contain.
    pub units_expected: u32,
    /// Header bit errors fixed in flight (CSI-2 ECC).
    pub corrected: u32,
    /// Units that failed integrity checks (CRC, truncation).
    pub errors: u32,
}

impl FrameMeta {
    /// Fraction of the frame that arrived intact, in `[0, 1]`.
    ///
    /// This is the confidence attached to the `Claim[Frame]` a `@perceive` function returns.
    pub fn integrity(&self) -> f64 {
        if self.units_expected == 0 {
            return if self.errors == 0 { 1.0 } else { 0.0 };
        }
        let ok = self.units_ok.min(self.units_expected) as f64;
        ok / self.units_expected as f64
    }
}

/// Counters exposed by both ring handles.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RingStats {
    pub published: u64,
    pub released: u64,
    pub overruns: u64,
    pub slots: usize,
    pub slot_size: usize,
}

struct RingShared {
    arena: DmaArena,
    slot_size: usize,
    slots: usize,
    meta: Box<[UnsafeCell<FrameMeta>]>,
    head: AtomicU64,
    tail: AtomicU64,
    overruns: AtomicU64,
}

// SAFETY: slot payload and metadata access is partitioned by the head/tail protocol: the producer
// only touches slot `head % slots` while `head - tail < slots`, and the consumer only touches
// slot `tail % slots` while `tail < head`.
unsafe impl Send for RingShared {}
unsafe impl Sync for RingShared {}

/// Constructor namespace for SPSC DMA rings.
pub struct DmaRing;

impl DmaRing {
    /// Allocates a ring of `slots` slots of `slot_size` bytes each, every slot aligned to 4 KiB.
    pub fn with_capacity(
        slots: usize,
        slot_size: usize,
    ) -> io::Result<(RingProducer, RingConsumer)> {
        if slots == 0 || slot_size == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "DMA ring needs at least one non-empty slot",
            ));
        }
        let stride = slot_size.div_ceil(4096) * 4096;
        let total = stride
            .checked_mul(slots)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "DMA ring too large"))?;
        let arena = DmaArena::new(total, 4096)?;
        let meta = (0..slots)
            .map(|_| UnsafeCell::new(FrameMeta::default()))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let shared = Arc::new(RingShared {
            arena,
            slot_size: stride,
            slots,
            meta,
            head: AtomicU64::new(0),
            tail: AtomicU64::new(0),
            overruns: AtomicU64::new(0),
        });
        Ok((
            RingProducer {
                shared: Arc::clone(&shared),
                open: false,
            },
            RingConsumer { shared },
        ))
    }
}

fn stats_of(s: &RingShared) -> RingStats {
    RingStats {
        published: s.head.load(Ordering::Acquire),
        released: s.tail.load(Ordering::Acquire),
        overruns: s.overruns.load(Ordering::Relaxed),
        slots: s.slots,
        slot_size: s.slot_size,
    }
}

/// Writer half of a [`DmaRing`]. Owned by exactly one capture thread.
pub struct RingProducer {
    shared: Arc<RingShared>,
    open: bool,
}

impl RingProducer {
    /// Usable bytes per slot (rounded up to a 4 KiB multiple).
    pub fn slot_size(&self) -> usize {
        self.shared.slot_size
    }

    /// Opens the next free slot for writing and returns it, or `None` if the consumer still holds
    /// every slot. Calling `begin` again while a slot is open returns the same slot.
    pub fn begin(&mut self) -> Option<&mut [u8]> {
        if !self.open {
            let head = self.shared.head.load(Ordering::Relaxed);
            let tail = self.shared.tail.load(Ordering::Acquire);
            if head - tail >= self.shared.slots as u64 {
                return None;
            }
            self.open = true;
        }
        self.current()
    }

    /// Whether a slot is currently open.
    pub fn is_open(&self) -> bool {
        self.open
    }

    /// The open slot, if any.
    pub fn current(&mut self) -> Option<&mut [u8]> {
        if !self.open {
            return None;
        }
        let head = self.shared.head.load(Ordering::Relaxed);
        let idx = (head % self.shared.slots as u64) as usize;
        let ptr = self.shared.arena.slot_ptr(idx * self.shared.slot_size);
        // SAFETY: the slot at `head % slots` is exclusively owned by the producer until `commit`
        // publishes it (see the protocol on `RingShared`), and `&mut self` prevents aliasing.
        Some(unsafe { std::slice::from_raw_parts_mut(ptr, self.shared.slot_size) })
    }

    /// Publishes the open slot with `meta`. `meta.len` is clamped to the slot size.
    pub fn commit(&mut self, mut meta: FrameMeta) -> bool {
        if !self.open {
            return false;
        }
        meta.len = meta.len.min(self.shared.slot_size as u32);
        let head = self.shared.head.load(Ordering::Relaxed);
        let idx = (head % self.shared.slots as u64) as usize;
        // SAFETY: producer-owned slot, see `current`.
        unsafe { *self.shared.meta[idx].get() = meta };
        self.shared.head.store(head + 1, Ordering::Release);
        self.open = false;
        true
    }

    /// Discards the open slot without publishing it.
    pub fn abort(&mut self) {
        self.open = false;
    }

    /// Records a frame that was dropped because the ring was full.
    pub fn record_overrun(&self) {
        self.shared.overruns.fetch_add(1, Ordering::Relaxed);
    }

    pub fn stats(&self) -> RingStats {
        stats_of(&self.shared)
    }
}

/// Reader half of a [`DmaRing`].
pub struct RingConsumer {
    shared: Arc<RingShared>,
}

impl RingConsumer {
    /// Leases the oldest published frame, if any, without copying it.
    pub fn try_lease(&mut self) -> Option<FrameLease<'_>> {
        let tail = self.shared.tail.load(Ordering::Relaxed);
        let head = self.shared.head.load(Ordering::Acquire);
        if tail >= head {
            return None;
        }
        let idx = (tail % self.shared.slots as u64) as usize;
        // SAFETY: published slot owned by the consumer until `tail` advances.
        let meta = unsafe { *self.shared.meta[idx].get() };
        let ptr = self.shared.arena.slot_ptr(idx * self.shared.slot_size);
        // SAFETY: as above; `len` was clamped to the slot size on commit.
        let data = unsafe { std::slice::from_raw_parts(ptr, meta.len as usize) };
        Some(FrameLease {
            data,
            meta,
            tail: &self.shared.tail,
            next: tail + 1,
        })
    }

    /// Leases the next frame, spinning briefly and then sleeping until `timeout` elapses.
    pub fn lease_timeout(&mut self, timeout: Duration) -> Option<FrameLease<'_>> {
        let deadline = Instant::now() + timeout;
        let mut spins = 0u32;
        loop {
            let tail = self.shared.tail.load(Ordering::Relaxed);
            if self.shared.head.load(Ordering::Acquire) > tail {
                return self.try_lease();
            }
            if Instant::now() >= deadline {
                return None;
            }
            spins += 1;
            if spins < 64 {
                std::hint::spin_loop();
            } else if spins < 128 {
                std::thread::yield_now();
            } else {
                std::thread::sleep(Duration::from_micros(50));
            }
        }
    }

    /// Frames published but not yet released.
    pub fn pending(&self) -> u64 {
        self.shared.head.load(Ordering::Acquire) - self.shared.tail.load(Ordering::Relaxed)
    }

    pub fn stats(&self) -> RingStats {
        stats_of(&self.shared)
    }
}

/// A borrowed view of one frame inside the DMA arena. Dropping it returns the slot.
pub struct FrameLease<'a> {
    data: &'a [u8],
    meta: FrameMeta,
    tail: &'a AtomicU64,
    next: u64,
}

impl FrameLease<'_> {
    pub fn data(&self) -> &[u8] {
        self.data
    }

    pub fn meta(&self) -> &FrameMeta {
        &self.meta
    }

    /// Address of the payload inside the arena (proves the lease is zero-copy).
    pub fn addr(&self) -> usize {
        self.data.as_ptr() as usize
    }
}

impl Drop for FrameLease<'_> {
    fn drop(&mut self) {
        self.tail.store(self.next, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leases_are_zero_copy_and_page_aligned() {
        let (mut tx, mut rx) = DmaRing::with_capacity(4, 1000).unwrap();
        assert_eq!(tx.slot_size(), 4096);
        let slot = tx.begin().unwrap();
        slot[..5].copy_from_slice(b"hello");
        let slot_addr = slot.as_ptr() as usize;
        assert!(tx.commit(FrameMeta {
            seq: 7,
            len: 5,
            ..Default::default()
        }));
        let lease = rx.try_lease().unwrap();
        assert_eq!(lease.data(), b"hello");
        assert_eq!(lease.addr(), slot_addr);
        assert_eq!(lease.addr() % 4096, 0);
        assert_eq!(lease.meta().seq, 7);
        drop(lease);
        assert_eq!(rx.pending(), 0);
    }

    #[test]
    fn full_ring_reports_overrun_instead_of_tearing() {
        let (mut tx, mut rx) = DmaRing::with_capacity(2, 64).unwrap();
        for seq in 0..2 {
            tx.begin().unwrap()[0] = seq as u8;
            tx.commit(FrameMeta {
                seq,
                len: 1,
                ..Default::default()
            });
        }
        assert!(tx.begin().is_none());
        tx.record_overrun();
        {
            let lease = rx.try_lease().unwrap();
            assert_eq!(lease.data()[0], 0);
            // Still leased: producer must not reuse the slot.
            assert!(tx.begin().is_none());
        }
        assert!(tx.begin().is_some());
        assert_eq!(tx.stats().overruns, 1);
    }

    #[test]
    fn spsc_threads_deliver_every_frame_in_order() {
        let (mut tx, mut rx) = DmaRing::with_capacity(8, 256).unwrap();
        const N: u64 = 20_000;
        let producer = std::thread::spawn(move || {
            let mut seq = 0;
            while seq < N {
                if let Some(slot) = tx.begin() {
                    slot[..8].copy_from_slice(&seq.to_le_bytes());
                    tx.commit(FrameMeta {
                        seq,
                        len: 8,
                        ..Default::default()
                    });
                    seq += 1;
                } else {
                    std::hint::spin_loop();
                }
            }
        });
        let mut expect = 0;
        while expect < N {
            if let Some(lease) = rx.lease_timeout(Duration::from_secs(5)) {
                let got = u64::from_le_bytes(lease.data()[..8].try_into().unwrap());
                assert_eq!(got, expect);
                assert_eq!(lease.meta().seq, expect);
                expect += 1;
            } else {
                panic!("producer stalled at {expect}");
            }
        }
        producer.join().unwrap();
    }
}
