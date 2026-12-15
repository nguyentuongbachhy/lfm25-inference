#[cfg(feature = "cuda")]
mod gpu_tensor;
pub mod shape;

#[cfg(feature = "cuda")]
pub use gpu_tensor::Tensor;
#[cfg(feature = "cuda")]
pub(crate) use gpu_tensor::{BufferPool, BufferPoolStats};
pub use shape::Shape;
