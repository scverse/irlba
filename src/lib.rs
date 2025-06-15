//! ## Feature flags
#![cfg_attr(all(doc, feature = "document-features"), doc = document_features::document_features!())]

#[cfg(feature = "pyo3")]
mod python;

#[cfg(feature = "pyo3")]
pub use python::stub_info;
