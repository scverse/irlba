//! ## Feature flags
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(all(doc, feature = "document-features"), doc = document_features::document_features!())]

mod aarand;
pub mod utils;

pub mod parallel;
mod subpar;

pub mod options;
pub use options::Options;

pub mod lanczos;
pub mod matrix;

pub mod compute;

pub mod pca;

#[cfg(feature = "pyo3")]
mod python;
