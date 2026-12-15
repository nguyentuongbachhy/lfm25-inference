//! LFM2.5 hardware-specialized hybrid inference runtime.
//!
//! Architectural dependency direction:
//! `CLI / server -> engine -> {scheduler, cache, model} -> ops -> cuda`
//!
//! Pure-CPU state management, configuration, precision-policy validation,
//! scheduler planning, radix indexing, tokenizer, and JSON grammar modules
//! compile and test cleanly with `--no-default-features` (without NVCC, CUDA,
//! or a GPU).

#[cfg(feature = "cuda")]
pub mod benchmark;
pub mod cache;
pub mod config;
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "cuda")]
pub mod engine;
pub mod generation;
#[cfg(feature = "cuda")]
pub mod model;
#[cfg(feature = "cuda")]
pub mod ops;
pub mod precision;
pub mod scheduler;
#[cfg(feature = "cuda")]
pub mod server;
pub mod tensor;
pub mod tokenizer;
#[cfg(feature = "cuda")]
pub mod weights;
