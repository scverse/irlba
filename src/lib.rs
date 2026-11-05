//! ## Feature flags
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(all(doc, feature = "document-features"), doc = document_features::document_features!())]

mod aarand;
pub mod utils;

mod subpar;
pub mod parallel;

pub mod options;
pub use options::Options;

#[cfg(feature = "pyo3")]
mod python;

#[cfg(feature = "pyo3")]
pub use python::stub_info;
