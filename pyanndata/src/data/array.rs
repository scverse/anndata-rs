use anndata::data::{
    CsrNonCanonical, DynArray, DynCsrNonCanonical, DynIndSparseMatrix, DynSparseMatrix,
};
use ndarray::{ArrayD, ArrayViewD};
use numpy::{IntoPyArray, PyArrayMethods, PyReadonlyArrayDyn};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::PyString,
};
use sprs::CsMatI;

macro_rules! proc_py_numeric {
    ($dtype:expr, $data:expr, $ty_anno:ident $(, $($gen:tt),*)?) => {
        match $dtype {
            "int8" => {
                let x: $ty_anno<i8 $(, $($gen),*)?> = $data;
                x.into()
            }
            "int16" => {
                let x: $ty_anno<i16 $(, $($gen),*)?> = $data;
                x.into()
            }
            "int32" => {
                let x: $ty_anno<i32 $(, $($gen),*)?> = $data;
                x.into()
            }
            "int64" => {
                let x: $ty_anno<i64 $(, $($gen),*)?> = $data;
                x.into()
            }
            "uint8" => {
                let x: $ty_anno<u8 $(, $($gen),*)?> = $data;
                x.into()
            }
            "uint16" => {
                let x: $ty_anno<u16 $(, $($gen),*)?> = $data;
                x.into()
            }
            "uint32" => {
                let x: $ty_anno<u32 $(, $($gen),*)?> = $data;
                x.into()
            }
            "uint64" => {
                let x: $ty_anno<u64 $(, $($gen),*)?> = $data;
                x.into()
            }
            "float32" => {
                let x: $ty_anno<f32 $(, $($gen),*)?> = $data;
                x.into()
            }
            "float64" => {
                let x: $ty_anno<f64 $(, $($gen),*)?> = $data;
                x.into()
            }
            "bool" => {
                let x: $ty_anno<bool $(, $($gen),*)?> = $data;
                x.into()
            }
            other => {
                return Err(PyTypeError::new_err(format!(
                    "converting python type '{other}' is not supported"
                )))
            }
        }
    };
}

/// Extract each element as a string, returning the first error.
fn extract_strings(py: Python<'_>, arr: ArrayViewD<'_, Py<PyAny>>) -> PyResult<ArrayD<String>> {
    let mut err = None;
    let out = arr.map(|x| {
        x.extract::<String>(py).unwrap_or_else(|e| {
            err.get_or_insert(e);
            String::new()
        })
    });
    err.map_or(Ok(out), Err)
}

pub(super) fn to_array(ob: &Bound<'_, PyAny>) -> PyResult<DynArray> {
    let py = ob.py();
    let dtype = ob.getattr("dtype")?.getattr("char")?;
    let dtype = dtype.extract::<&str>()?;
    let arr = if dtype == "U" || dtype == "S" {
        let arr = ob
            .getattr("astype")?
            .call1(("object",))?
            .extract::<PyReadonlyArrayDyn<Py<PyAny>>>()?;
        extract_strings(py, arr.as_array())?.into()
    } else if dtype == "O" {
        let arr = ob.extract::<PyReadonlyArrayDyn<Py<PyAny>>>()?;
        extract_strings(py, arr.as_array())?.into()
    } else {
        let ty = ob.getattr("dtype")?.getattr("name")?;
        let ty = ty.extract::<&str>()?;
        proc_py_numeric!(
            ty,
            ob.extract::<PyReadonlyArrayDyn<_>>()?.to_owned_array(),
            ArrayD
        )
    };
    Ok(arr)
}
fn astype<T: numpy::Element>(arr: &Bound<'_, PyAny>, dtype: &str) -> PyResult<Vec<T>> {
    data_vec(&arr.call_method1("astype", (dtype,))?)
}

fn data_vec<T: numpy::Element>(data: &Bound<'_, PyAny>) -> PyResult<Vec<T>> {
    Ok(data.extract::<PyReadonlyArrayDyn<T>>()?.to_vec()?)
}

/// Convert a canonical scipy `csr_matrix` (`csr`) or `csc_matrix`.
pub(super) fn to_sparse(ob: &Bound<'_, PyAny>, csr: bool) -> PyResult<DynIndSparseMatrix> {
    // sprs requires sorted indices, scipy doesn't
    let sorted;
    let ob = if ob.getattr("has_sorted_indices")?.extract()? {
        ob
    } else {
        sorted = ob.call_method0("sorted_indices")?;
        &sorted
    };
    let shape: (usize, usize) = ob.getattr("shape")?.extract()?;
    let indptr: Vec<u64> = astype(&ob.getattr("indptr")?, "uint64")?;
    let indices = ob.getattr("indices")?;
    let data = ob.getattr("data")?;
    let ty_ob = data.getattr("dtype")?.getattr("name")?;
    let ty = ty_ob.extract::<&str>()?;
    let ind_ty_ob = indices.getattr("dtype")?.getattr("name")?;

    macro_rules! build {
        ($ix:ty, $variant:ident, $np_ix:literal) => {{
            let indices: Vec<$ix> = astype(&indices, $np_ix)?;
            let mat = proc_py_numeric!(
                ty,
                {
                    let data = data_vec(&data)?;
                    if csr {
                        CsMatI::try_new(shape, indptr, indices, data)
                    } else {
                        CsMatI::try_new_csc(shape, indptr, indices, data)
                    }
                    .map_err(|(.., e)| PyValueError::new_err(e.to_string()))?
                },
                CsMatI,
                $ix,
                u64
            );
            Ok(DynIndSparseMatrix::$variant(mat))
        }};
    }
    if ind_ty_ob.extract::<&str>()? == "int32" {
        build!(i32, I32, "int32")
    } else {
        build!(i64, I64, "int64")
    }
}

pub(super) fn to_csr_noncanonical(ob: &Bound<'_, PyAny>) -> PyResult<DynCsrNonCanonical> {
    let shape: (usize, usize) = ob.getattr("shape")?.extract()?;
    let indices = astype(&ob.getattr("indices")?, "uint64")?;
    let indptr = astype(&ob.getattr("indptr")?, "uint64")?;
    let data = ob.getattr("data")?;
    let ty_ob = data.getattr("dtype")?.getattr("name")?;
    let ty = ty_ob.extract::<&str>()?;

    let csr = proc_py_numeric!(
        ty,
        CsrNonCanonical::from_csr_data(shape.0, shape.1, indptr, indices, data_vec(&data)?)?,
        CsrNonCanonical
    );
    Ok(csr)
}

pub(super) fn arr_to_py<'py>(arr: DynArray, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
    let res = match arr {
        DynArray::I8(arr) => arr.into_pyarray(py).into_any(),
        DynArray::I16(arr) => arr.into_pyarray(py).into_any(),
        DynArray::I32(arr) => arr.into_pyarray(py).into_any(),
        DynArray::I64(arr) => arr.into_pyarray(py).into_any(),
        DynArray::U8(arr) => arr.into_pyarray(py).into_any(),
        DynArray::U16(arr) => arr.into_pyarray(py).into_any(),
        DynArray::U32(arr) => arr.into_pyarray(py).into_any(),
        DynArray::U64(arr) => arr.into_pyarray(py).into_any(),
        DynArray::F32(arr) => arr.into_pyarray(py).into_any(),
        DynArray::F64(arr) => arr.into_pyarray(py).into_any(),
        DynArray::Bool(arr) => arr.into_pyarray(py).into_any(),
        DynArray::String(arr) => arr
            .mapv(|x| PyString::new(py, &x).into_any().unbind())
            .into_pyarray(py)
            .into_any(),
    };
    Ok(res)
}

/// Build a `scipy.sparse.{format}_matrix` from its raw parts.
fn scipy_sparse<'py, T: numpy::Element, Ix: numpy::Element>(
    py: Python<'py>,
    format: &str,
    shape: (usize, usize),
    (indptr, indices, data): (Vec<u64>, Vec<Ix>, Vec<T>),
) -> PyResult<Bound<'py, PyAny>> {
    PyModule::import(py, "scipy.sparse")?
        .getattr(format!("{format}_matrix"))?
        .call1((
            (
                data.into_pyarray(py),
                indices.into_pyarray(py),
                indptr.into_pyarray(py),
            ),
            shape,
        ))
}

/// Convert a CSR or CSC matrix to the matching scipy type.
pub(super) fn sparse_to_py<'py>(
    mat: DynIndSparseMatrix,
    py: Python<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    fn helper<'py, T: numpy::Element, Ix: numpy::Element + sprs::SpIndex>(
        mat: CsMatI<T, Ix, u64>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let format = if mat.is_csr() { "csr" } else { "csc" };
        scipy_sparse(py, format, mat.shape(), mat.into_raw_storage())
    }
    macro_rules! match_inner {
        ($mat:expr) => {
            match $mat {
                DynSparseMatrix::I8(m) => helper(m, py),
                DynSparseMatrix::I16(m) => helper(m, py),
                DynSparseMatrix::I32(m) => helper(m, py),
                DynSparseMatrix::I64(m) => helper(m, py),
                DynSparseMatrix::U8(m) => helper(m, py),
                DynSparseMatrix::U16(m) => helper(m, py),
                DynSparseMatrix::U32(m) => helper(m, py),
                DynSparseMatrix::U64(m) => helper(m, py),
                DynSparseMatrix::F32(m) => helper(m, py),
                DynSparseMatrix::F64(m) => helper(m, py),
                DynSparseMatrix::Bool(m) => helper(m, py),
                DynSparseMatrix::String(_) => Err(no_string_sparse()),
            }
        };
    }
    match mat {
        DynIndSparseMatrix::I16(m) => match_inner!(m),
        DynIndSparseMatrix::I32(m) => match_inner!(m),
        DynIndSparseMatrix::I64(m) => match_inner!(m),
        DynIndSparseMatrix::U16(m) => match_inner!(m),
        DynIndSparseMatrix::U32(m) => match_inner!(m),
        DynIndSparseMatrix::U64(m) => match_inner!(m),
    }
}

pub(super) fn csr_noncanonical_to_py<'py>(
    csr: DynCsrNonCanonical,
    py: Python<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    fn helper<'py, T: numpy::Element>(
        csr: CsrNonCanonical<T>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let shape = (csr.nrows(), csr.ncols());
        scipy_sparse(py, "csr", shape, csr.disassemble())
    }

    match csr {
        DynCsrNonCanonical::I8(csr) => helper(csr, py),
        DynCsrNonCanonical::I16(csr) => helper(csr, py),
        DynCsrNonCanonical::I32(csr) => helper(csr, py),
        DynCsrNonCanonical::I64(csr) => helper(csr, py),
        DynCsrNonCanonical::U8(csr) => helper(csr, py),
        DynCsrNonCanonical::U16(csr) => helper(csr, py),
        DynCsrNonCanonical::U32(csr) => helper(csr, py),
        DynCsrNonCanonical::U64(csr) => helper(csr, py),
        DynCsrNonCanonical::F32(csr) => helper(csr, py),
        DynCsrNonCanonical::F64(csr) => helper(csr, py),
        DynCsrNonCanonical::Bool(csr) => helper(csr, py),
        DynCsrNonCanonical::String(_) => Err(no_string_sparse()),
    }
}

fn no_string_sparse() -> PyErr {
    PyTypeError::new_err("scipy.sparse does not support string matrices")
}
