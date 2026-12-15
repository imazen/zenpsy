//! Resource-planned, full-reference quality evaluation. One run shares one
//! reference across an ordered set of candidates and one or more metrics.
//!
//! A score sink can borrow each evaluation without copying maps.
//!
//! ```
//! use zenpsy_runner::{api::*, Backend, ResourceBudget, Runner};
//!
//! fn compare(metric: Box<dyn DynPrepareReference>, reference: &FrameView<'_>,
//!            candidates: &[FrameView<'_>]) -> MetricResult<()> {
//!     let mut runner = Runner::new(ResourceBudget::probe())
//!         .with_metric(Backend::Warm(metric), vec![]);
//!     runner.run(reference, candidates.len(), |i| Ok(candidates[i].clone()),
//!         &how_far::NoPulse, &|index, _, result| {
//!             if let Some(score) = result.primary_score() {
//!                 println!("{index} {}", score.value);
//!             }
//!             Ok(())
//!         })?;
//!     Ok(())
//! }
//! ```
#![forbid(unsafe_code)]

whereat::define_at_crate_info!(path = "crates/zenpsy-runner/");

mod plan;
mod run;
pub use plan::{Backend, Plan, ResourceBudget, Runner};
pub use run::Frame;
pub use zenpsy_api as api;

#[cfg(feature = "imijset")]
pub mod archive;
#[cfg(feature = "disk-cache")]
pub mod cache;
#[cfg(feature = "http")]
pub mod range;
#[cfg(feature = "http")]
mod transport;
