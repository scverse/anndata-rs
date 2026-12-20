// Doc comments here are Python docstrings (numpydoc), not rustdoc Markdown.
#![allow(
    clippy::doc_markdown,
    clippy::doc_link_with_quotes,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc
)]

pub mod anndata;
pub mod config;
pub mod container;
pub mod data;

pub use crate::anndata::{AnnData, AnnDataSet, PyAnnData, concat, read, read_dataset, read_mtx};
pub use crate::config::{PyCompression, py_get_default_write_config, py_set_default_write_config};
pub use crate::container::{
    PyArrayElem, PyAxisArrays, PyChunkedArray, PyDataFrameElem, PyElem, PyElemCollection,
};
