mod backed;
mod dataset;
pub mod memory;

pub use backed::AnnData;
pub use dataset::AnnDataSet;
pub use memory::PyAnnData;

use crate::data::to_select_elem;
use anndata;
use anndata::concat::JoinType;
use anndata::data::{DataFrameIndex, SelectInfoElem};
use anndata::{ArrayData, ArrayElemOp, AxisArraysOp, Backend, Data, ElemCollectionOp};
use anndata_hdf5::H5;
use anyhow::{Result, bail};
use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
};

pub(crate) fn get_backend<P: AsRef<Path>>(_filename: P, backend: Option<&str>) -> &str {
    // HDF5 is the only supported backend for now, whatever the file extension.
    backend.unwrap_or(H5::NAME)
}

/// Extract an iterable of strings.
pub(crate) fn extract_strings(ob: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    ob.try_iter()?.map(|x| x?.extract()).collect()
}

/// Parse the `partial` argument: a field name or an iterable of field names.
pub(crate) fn parse_partial(
    partial: Option<Bound<'_, PyAny>>,
) -> PyResult<Option<HashSet<String>>> {
    partial
        .map(|p| match p.extract::<String>() {
            Ok(field) => Ok(HashSet::from([field])),
            Err(_) => Ok(extract_strings(&p)?.into_iter().collect()),
        })
        .transpose()
}

/// Select by names from `index` if `ix` is an iterable of strings, else by position, slice or mask.
pub(crate) fn select_by_names(
    ix: &Bound<'_, PyAny>,
    index: impl FnOnce() -> Result<DataFrameIndex>,
    n: usize,
) -> PyResult<SelectInfoElem> {
    let Ok(names) = extract_strings(ix) else {
        return to_select_elem(ix, n);
    };
    let index = index()?;
    names
        .iter()
        .map(|name| {
            index
                .get_index(name)
                .ok_or_else(|| PyKeyError::new_err(format!("unknown name: {name}")))
        })
        .collect::<PyResult<Vec<_>>>()
        .map(Into::into)
}

/// Copy all items of an element collection.
pub(crate) fn copy_uns(src: impl ElemCollectionOp, dst: impl ElemCollectionOp) -> Result<()> {
    for item in src.iter_item::<Data>()? {
        let (key, data) = item?;
        dst.add(&key, data)?;
    }
    Ok(())
}

/// Copy all arrays, selecting `select[i]` (if given) along axis `i`.
pub(crate) fn copy_axis_arrays(
    src: impl AxisArraysOp,
    dst: impl AxisArraysOp,
    select: [Option<&SelectInfoElem>; 2],
) -> Result<()> {
    for (key, elem) in src.elems()? {
        let data = if select.iter().all(Option::is_none) {
            elem.read::<ArrayData>()?
        } else {
            let Some(shape) = elem.shape() else {
                continue;
            };
            let mut full = vec![SelectInfoElem::full(); shape.ndim()];
            for (axis, s) in full.iter_mut().zip(select) {
                if let Some(s) = s {
                    *axis = s.clone();
                }
            }
            elem.slice::<ArrayData, _>(full)?
        };
        if let Some(data) = data {
            dst.add(&key, data)?;
        }
    }
    Ok(())
}

/// Read `.h5ad`-formatted hdf5 file.
///
/// Parameters
/// ----------
///
/// filename: Path
///     File name of data file.
/// backed: Literal['r', 'r+'] | None
///     Default is `r+`.
///     If `'r'`, the file is opened in read-only mode.
///     If `'r+'`, the file is opened in read/write mode.
///     If `None`, the `AnnData` object is read into memory.
/// backend: Literal['hdf5']
///
/// # Errors
///
/// Returns an error if the file cannot be opened with the given mode or backend, or `anndata` fails to read it into memory.
#[pyfunction]
#[pyo3(
    signature = (filename, backed="r+", backend=None),
    text_signature = "(filename, backed='r+', backend=None)",
)]
pub fn read<'py>(
    py: Python<'py>,
    filename: PathBuf,
    backed: Option<&str>,
    backend: Option<&str>,
) -> Result<Bound<'py, PyAny>> {
    let adata = match backed {
        Some(m) => {
            let backend = get_backend(&filename, backend);
            AnnData::new_from(filename, m, backend)?
                .into_pyobject(py)?
                .into_any()
        }
        None => PyModule::import(py, "anndata")?
            .getattr("read_h5ad")?
            .call1((filename,))?
            .into_pyobject(py)?
            .into_any(),
    };
    Ok(adata)
}

/// Concatenates `AnnData` objects.
///
/// When `file` is provided, this function saves the merged `AnnData` object on disk
/// in a streaming fashion. This is memory efficient and allows merging large datasets
/// that do not fit into memory.
///
/// Parameters
/// ----------
///
/// adatas: list[AnnData]
///     List of `AnnData` objects to concatenate.
/// join: Literal['inner', 'outer']
///     How to handle observations and variables that are not shared between all `AnnData` objects.
/// label: str | None
///     Column in axis annotation (i.e. .obs or .var) to place batch information in. If it’s None, no column is added.
/// keys
///     Names for each object being added. These values are used for column values for label.
/// file: Path | None
///     If provided, the concatenated `AnnData` will be saved to this file.
/// backend: Literal['hdf5']
///     Backend to use for writing the output file.
///
/// Returns
/// -------
///
/// AnnData
///     The concatenated `AnnData` object.
///
/// See Also
/// --------
/// `AnnDataSet`
///
/// # Errors
///
/// Returns an error if the join type or backend is unknown or unsupported, an input is closed or cannot be read, or concatenation fails.
#[pyfunction]
#[pyo3(
    signature = (adatas, *, join="inner", label=None, keys=None, file=None, backend=None),
    text_signature = "(adatas, *, join='inner', label=None, keys=None, file=None, backend=None)",
)]
pub fn concat<'py>(
    py: Python<'py>,
    adatas: Vec<Py<PyAny>>,
    join: &str,
    label: Option<&str>,
    keys: Option<Vec<String>>,
    file: Option<PathBuf>,
    backend: Option<&str>,
) -> Result<Bound<'py, PyAny>> {
    let join = match join {
        "inner" => JoinType::Inner,
        "outer" => JoinType::Outer,
        _ => bail!("Unknown join type: {join}"),
    };

    enum T<'a> {
        H5(anndata::AnnData<H5>),
        Py(PyAnnData<'a>),
    }

    let keys = keys.as_deref();
    let out = if let Some(file) = file {
        let backend = get_backend(&file, backend);
        match backend {
            H5::NAME => {
                let adata = anndata::AnnData::<H5>::new(file)?;
                T::H5(adata)
            }
            backend => bail!("Backend {backend} is not supported yet"),
        }
    } else {
        T::Py(PyAnnData::new(py)?)
    };

    if !adatas.is_empty() {
        if let Ok(adata) = adatas[0].extract::<AnnData>(py) {
            match adata.backend().as_str() {
                H5::NAME => {
                    let adatas = adatas
                        .into_iter()
                        .map(|x| x.extract::<AnnData>(py).map_err(PyErr::from))
                        .collect::<PyResult<Vec<_>>>()?;
                    let adatas = adatas
                        .iter()
                        .map(backed::AnnData::inner_ref::<H5>)
                        .collect::<Result<Vec<_>>>()?;
                    let adatas: Vec<_> = adatas.iter().map(|x| &**x).collect();
                    match &out {
                        T::H5(out) => anndata::concat::concat(&adatas, join, label, keys, out)?,
                        T::Py(out) => anndata::concat::concat(&adatas, join, label, keys, out)?,
                    }
                }
                backend => bail!("Backend {backend} is not supported yet"),
            }
        } else {
            let adatas = adatas
                .into_iter()
                .map(|x| x.extract::<PyAnnData>(py))
                .collect::<PyResult<Vec<_>>>()?;
            match &out {
                T::H5(out) => anndata::concat::concat(&adatas, join, label, keys, out)?,
                T::Py(out) => anndata::concat::concat(&adatas, join, label, keys, out)?,
            }
        }
    }

    match out {
        T::H5(adata) => Ok(AnnData::from(adata).into_pyobject(py)?.into_any()),
        T::Py(adata) => Ok(adata.into_pyobject(py)?.into_any()),
    }
}

/// Read Matrix Market file.
///
/// Parameters
/// ----------
///
/// `mtx_file`
///     File name of the input matrix market file.
/// `obs_names`
///     File that stores the observation names.
/// `var_names`
///     File that stores the variable names.
/// file
///     File name of the output ".h5ad" file.
/// backend: Literal['hdf5']
///     Backend to use for writing the output file.
/// sorted
///     If true, the input matrix is assumed to be sorted by rows.
///     Sorted input matrix can be read faster.
///
/// # Errors
///
/// Returns an error if the matrix market or names files cannot be read, the backend is not supported, or writing the output fails.
#[pyfunction]
#[pyo3(
    signature = (mtx_file, *, obs_names=None, var_names=None, file=None, backend=None, sorted=false),
    text_signature = "(mtx_file, *, obs_names=None, var_names=None, file=None, backend=None, sorted=False)",
)]
pub fn read_mtx<'py>(
    py: Python<'py>,
    mtx_file: PathBuf,
    obs_names: Option<PathBuf>,
    var_names: Option<PathBuf>,
    file: Option<PathBuf>,
    backend: Option<&str>,
    sorted: bool,
) -> Result<Bound<'py, PyAny>> {
    let mut reader = anndata::reader::MMReader::from_path(mtx_file)?;
    if let Some(obs_names) = obs_names {
        reader = reader.obs_names(obs_names)?;
    }
    if let Some(var_names) = var_names {
        reader = reader.var_names(var_names)?;
    }
    if sorted {
        reader = reader.is_sorted();
    }
    if let Some(file) = file {
        let backend = get_backend(&file, backend);
        match backend {
            H5::NAME => {
                let adata = anndata::AnnData::<H5>::new(file)?;
                reader.finish(&adata)?;
                Ok(AnnData::from(adata).into_pyobject(py)?.into_any())
            }
            backend => bail!("Backend {backend} is not supported yet"),
        }
    } else {
        let adata = PyAnnData::new(py)?;
        reader.finish(&adata)?;
        Ok(adata.into_pyobject(py)?)
    }
}

/// Read `AnnDataSet` object.
///
/// Read `AnnDataSet` from .h5ads file. If the file paths stored in `AnnDataSet`
/// object are relative paths, it will look for component .h5ad files in .h5ads file's parent directory.
///
/// Parameters
/// ----------
/// filename: Path
///     File name.
/// `adata_files_update`: Mapping[str, Path] | Path | None
///     `AnnDataSet` internally stores links to component anndata files.
///     You can find this information in `.uns['AnnDataSet']`.
///     These links may be invalid if the anndata files are moved to a different location.
///     This parameter provides a way to update the locations of component anndata files.
///     The value of this parameter can be either a mapping from component anndata file names to their new locations,
///     or a directory containing component anndata files.
/// mode: str
///     "r": Read-only mode; "r+": can modify annotation file but not component anndata files.
/// backend: Literal['hdf5']
///     Backend to use for reading the annotation file.
///
/// Returns
/// -------
/// AnnDataSet
///
/// # Errors
///
/// Returns an error if the mode or backend is unknown or unsupported, or the file cannot be opened as an `AnnDataSet`.
#[pyfunction]
#[pyo3(
    signature = (filename, *, adata_files_update=None, mode="r+", backend=None),
    text_signature = "(filename, *, adata_files_update=None, mode='r+', backend=None)",
)]
pub fn read_dataset(
    filename: PathBuf,
    adata_files_update: Option<LocationUpdate>,
    mode: &str,
    backend: Option<&str>,
) -> Result<AnnDataSet> {
    let adata_files_update = match adata_files_update {
        Some(LocationUpdate::Map(map)) => Some(Ok(map)),
        Some(LocationUpdate::Dir(dir)) => Some(Err(dir)),
        None => None,
    };
    let backend = get_backend(&filename, backend);
    match backend {
        H5::NAME => {
            let file = match mode {
                "r" => H5::open(filename)?,
                "r+" => H5::open_rw(filename)?,
                _ => bail!("Unknown mode: {mode}"),
            };
            Ok(anndata::AnnDataSet::<H5>::open(file, adata_files_update)?.into())
        }
        backend => bail!("Backend {backend} is not supported yet"),
    }
}

#[derive(FromPyObject)]
pub enum LocationUpdate {
    Map(HashMap<String, PathBuf>),
    Dir(PathBuf),
}
