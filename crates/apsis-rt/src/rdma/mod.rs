//! Multi-node RDMA: RoCEv2 / InfiniBand wire format, reliable-connected queue pairs, fabrics,
//! and the `@shard(tp, dp)` collective scheduler.

pub mod collective;
pub mod fabric;
pub mod qp;
pub mod shard;
pub mod wire;

pub use collective::{Algo, Cluster, LinkProfile, Mesh};
pub use fabric::{FabricPort, LoopbackFabric, UdpPort};
pub use qp::{Access, Completion, MrKey, RdmaConfig, RdmaNode};
pub use shard::{plan_shard, shard_specs, simulate_plan, ShardPlan, ShardSpec};
