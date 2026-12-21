//! `libapsis_rt`: the Stage-3 silicon and cluster runtime behind `@perceive`, `@shard` and
//! `@crystallize`. Pure Rust `std`, zero external crates.
//!
//! * **Sensors** ([`dma`], [`csi2`], [`lidar`], [`v4l2`], [`perceive`]): page-aligned DMA arenas
//!   with wait-free SPSC frame rings, a MIPI CSI-2 depacketizer (ECC SEC-DED headers, CRC-16
//!   payloads, RAW10/12 unpacking), a Velodyne VLP-16 rotation assembler, and Linux V4L2 `MMAP`
//!   capture. Each leased frame is wrapped as a `Claim[Frame]` whose confidence comes from wire
//!   integrity.
//! * **Cluster** ([`rdma`]): RoCEv2/InfiniBand transport packets (BTH/RETH/AETH/ImmDt + ICRC,
//!   IB LRH + VCRC), reliable-connected queue pairs with go-back-N recovery over a loopback or
//!   UDP fabric, and an α-β cost-model collective scheduler for `@shard(tp, dp)` meshes that
//!   executes ring / recursive halving-doubling all-reduce as real RDMA WRITE-with-immediate
//!   traffic.
//! * **apsisd** ([`rcu`], [`drift`], [`apsisd`]): epoch-based lock-free RCU cells, split-conformal
//!   calibration with an exchangeability-martingale drift alarm, and the always-on daemon that
//!   hot-swaps `@crystallize` student kernels and exports Prometheus telemetry.

pub mod apsisd;
pub mod crc;
pub mod csi2;
pub mod dma;
pub mod drift;
pub mod lidar;
pub mod perceive;
pub mod rcu;
pub mod rdma;
pub mod v4l2;
