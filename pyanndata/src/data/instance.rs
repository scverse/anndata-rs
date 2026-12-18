use pyo3::{PyResult, prelude::*};

/// Check if `obj` is an instance of `module.name`.
fn isinstance_of(obj: &Bound<'_, PyAny>, module: &str, name: &str) -> PyResult<bool> {
    obj.is_instance(&obj.py().import(module)?.getattr(name)?)
}

pub fn isinstance_of_csr(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    isinstance_of(obj, "scipy.sparse", "csr_matrix")
}

pub fn isinstance_of_csc(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    isinstance_of(obj, "scipy.sparse", "csc_matrix")
}

pub fn isinstance_of_arr(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    isinstance_of(obj, "numpy", "ndarray")
}

pub fn isinstance_of_pyanndata(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    isinstance_of(obj, "anndata", "AnnData")
}

pub fn isinstance_of_pandas(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    isinstance_of(obj, "pandas", "DataFrame")
}

pub fn isinstance_of_polars(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    isinstance_of(obj, "polars", "DataFrame")
}

pub fn is_none_slice<'py>(obj: &Bound<'py, PyAny>) -> PyResult<bool> {
    let py = obj.py();
    Ok(obj.is_none()
        || obj.is(py.Ellipsis())
        || (is_slice(obj)
            && obj.eq(py.eval(
                &std::ffi::CString::new("slice(None, None, None)")?,
                None,
                None,
            )?)?))
}

fn is_slice<'py>(obj: &Bound<'py, PyAny>) -> bool {
    obj.is_instance_of::<pyo3::types::PySlice>()
}
