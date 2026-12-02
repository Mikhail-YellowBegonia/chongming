//! Error types for the Center fusion hot path.

use thiserror::Error;

/// Unified error type returned by Center math, validation, and fusion stages.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CenterError {
    #[error("invalid input or policy: {0}")]
    InvalidInput(String),

    #[error("unsupported operation: {0}")]
    Unsupported(String),

    #[error("linear algebra failure: {0}")]
    LinAlg(String),

    #[error("serialization failure: {0}")]
    Serialization(String),
}
