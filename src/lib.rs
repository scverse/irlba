//! ## Feature flags
#![cfg_attr(all(doc, feature = "document-features"), doc = document_features::document_features!())]

mod svd;

#[cfg(feature = "pyo3")]
mod python;

#[cfg(feature = "pyo3")]
pub use python::stub_info;

pub use svd::svd;
