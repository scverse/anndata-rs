use crate::container::{
    PyArrayElem, PyAxisArrays, PyChunkedArray, PyDataFrameElem, PyElemCollection,
};
use crate::data::{PyArrayData, PyData, isinstance_of_pandas};
use crate::{AnnData, PyAnnData};

use anndata::container::Slot;
use anndata::data::{ArrayData, DataFrameIndex, SelectInfoElem, SelectInfoElemBounds};
use anndata::{self, ArrayElemOp, Selectable};
use anndata::{AnnDataOp, Backend};
use anndata_hdf5::H5;
use anyhow::{Context, Result, bail};
use downcast_rs::{Downcast, impl_downcast};
use pyo3::prelude::*;
use pyo3_polars::PyDataFrame;
use std::collections::HashMap;
use std::path::PathBuf;

use super::backed::StackedAnnData;
use super::{copy_axis_arrays, copy_uns, extract_strings, get_backend, select_by_names};

/** Similar to `AnnData`, `AnnDataSet` contains annotations of
    observations `obs` (`obsm`, `obsp`), variables `var` (`varm`, `varp`),
    and unstructured annotations `uns`. Additionally it provides lazy access to
    concatenated component `AnnData` objects, including `X`, `obs`, `obsm`, `obsp`.

    Parameters
    ----------
    adatas: list[(str, Path)] | list[(str, `AnnData`)]
        List of key and file name (or backed `AnnData` object) pairs.
    filename: Path
        File name of the output file containing the `AnnDataSet` object.
    `add_key`: str
        The column name in obs to store the keys
    `use_abolute_path`: bool
        Whether to store absolute paths of the component anndata files.
    backend: Literal['hdf5']
        The backend to use for the `AnnDataSet` object.

    Note
    ----
    - `AnnDataSet` does not copy underlying `AnnData` objects. It stores the references
      to individual anndata files. If you move the anndata files to a new location,
      remember to update the anndata file locations when opening an `AnnDataSet` object.
    - `AnnDataSet` requires all component anndata files to have the same set of var names.
      To concatenate `AnnData` objects with different var names, please use `concat` function.

    See Also
    --------
    `read_dataset`
    concat
*/
#[pyclass(from_py_object)]
#[repr(transparent)]
pub struct AnnDataSet(Box<dyn AnnDataSetTrait>);

impl Clone for AnnDataSet {
    fn clone(&self) -> Self {
        AnnDataSet(self.0.clone_ref())
    }
}

impl<B: Backend> From<anndata::AnnDataSet<B>> for AnnDataSet {
    fn from(adata: anndata::AnnDataSet<B>) -> Self {
        AnnDataSet(Box::new(Slot::new(adata)))
    }
}

impl AnnDataSet {
    #[must_use]
    pub fn take_inner<B: Backend>(&self) -> Option<anndata::AnnDataSet<B>> {
        self.0
            .downcast_ref::<Slot<anndata::AnnDataSet<B>>>()
            .expect("downcast to AnnDataSet failed")
            .extract()
    }

    /// Borrow the inner Rust `AnnDataSet` for the backend `B`.
    ///
    /// # Errors
    ///
    /// Returns an error if the `AnnDataSet` object has been closed.
    pub fn inner_ref<B: Backend>(
        &self,
    ) -> Result<anndata::container::Inner<'_, anndata::AnnDataSet<B>>> {
        self.0
            .downcast_ref::<Slot<anndata::AnnDataSet<B>>>()
            .expect("downcast to AnnDataSet failed")
            .inner()
    }

    fn select_obs(&self, ix: &Bound<'_, PyAny>) -> PyResult<SelectInfoElem> {
        select_by_names(ix, || self.0.obs_names(), self.n_obs()?)
    }

    fn select_var(&self, ix: &Bound<'_, PyAny>) -> PyResult<SelectInfoElem> {
        select_by_names(ix, || self.0.var_names(), self.n_vars()?)
    }
}

#[derive(FromPyObject)]
pub enum AnnDataFile<'py> {
    Path(PathBuf),
    Data(Bound<'py, AnnData>),
}

#[pymethods]
impl AnnDataSet {
    /// Create a new `AnnDataSet` from component `AnnData` objects or files.
    ///
    /// # Errors
    ///
    /// Returns an error if the backend is unsupported, a component `AnnData` is closed or cannot be opened, or creating the dataset fails.
    #[new]
    #[pyo3(signature = (adatas, *, filename, add_key="sample", use_absolute_path=false, backend=None))]
    pub fn new(
        adatas: Vec<(String, AnnDataFile)>,
        filename: PathBuf,
        add_key: &str,
        use_absolute_path: bool,
        backend: Option<&str>,
    ) -> Result<Self> {
        let backend = get_backend(&filename, backend);
        match backend {
            H5::NAME => {
                let anndatas = adatas
                    .into_iter()
                    .map(|(key, data_file)| {
                        let adata = match data_file {
                            AnnDataFile::Data(data) => data
                                .borrow()
                                .take_inner::<H5>()
                                .context("AnnData object is closed")?,
                            AnnDataFile::Path(path) => anndata::AnnData::open(H5::open(path)?)?,
                        };
                        Ok((key, adata))
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(
                    anndata::AnnDataSet::new(anndatas, filename, add_key, use_absolute_path)?
                        .into(),
                )
            }
            backend => bail!("Backend {backend} is not supported yet"),
        }
    }

    /// Shape of data matrix (`n_obs`, `n_vars`).
    ///
    /// Returns
    /// -------
    /// tuple[int, int]
    ///
    /// # Errors
    ///
    /// Returns an error if the `AnnDataSet` object is closed or the backend fails to read the shape.
    #[getter]
    pub fn shape(&self) -> Result<(usize, usize)> {
        self.0.shape()
    }

    /// Number of observations.
    ///
    /// Returns
    /// -------
    /// int
    ///
    /// # Errors
    ///
    /// Returns an error if the `AnnDataSet` object is closed or the backend fails to read the shape.
    #[getter]
    pub fn n_obs(&self) -> Result<usize> {
        Ok(self.shape()?.0)
    }

    /// Number of variables/features.
    ///
    /// Returns
    /// -------
    /// int
    ///
    /// # Errors
    ///
    /// Returns an error if the `AnnDataSet` object is closed or the backend fails to read the shape.
    #[getter]
    pub fn n_vars(&self) -> Result<usize> {
        Ok(self.shape()?.1)
    }

    /// Names of observations.
    ///
    /// Returns
    /// -------
    /// list[str]
    ///
    /// # Errors
    ///
    /// Returns an error if the `AnnDataSet` object is closed or the backend fails to read the observation names.
    #[getter]
    pub fn obs_names(&self) -> Result<Vec<String>> {
        Ok(self.0.obs_names()?.into_vec())
    }
    /// Set the names of observations.
    ///
    /// # Errors
    ///
    /// Returns an error if the `AnnDataSet` object is closed or `names` cannot be converted, or the backend fails to write the observation names.
    #[setter(obs_names)]
    pub fn set_obs_names(&self, names: Bound<'_, PyAny>) -> Result<()> {
        self.0.set_obs_names(names)
    }

    #[pyo3(text_signature = "($self, names)")]
    fn obs_ix(&self, names: &Bound<'_, PyAny>) -> Result<Vec<usize>> {
        self.0.obs_ix(names)
    }

    /// Names of variables.
    ///
    /// Returns
    /// -------
    /// list[str]
    ///
    /// # Errors
    ///
    /// Returns an error if the `AnnDataSet` object is closed or the backend fails to read the variable names.
    #[getter]
    pub fn var_names(&self) -> Result<Vec<String>> {
        Ok(self.0.var_names()?.into_vec())
    }
    /// Set the names of variables.
    ///
    /// # Errors
    ///
    /// Returns an error if the `AnnDataSet` object is closed or `names` cannot be converted, or the backend fails to write the variable names.
    #[setter(var_names)]
    pub fn set_var_names(&self, names: Bound<'_, PyAny>) -> Result<()> {
        self.0.set_var_names(names)
    }

    #[pyo3(text_signature = "($self, names)")]
    fn var_ix(&self, names: Bound<'_, PyAny>) -> Result<Vec<usize>> {
        self.0.var_ix(names)
    }

    /// Data matrix of shape `n_obs` × `n_vars`.
    ///
    /// Returns
    /// -------
    /// `PyArrayElem`
    ///
    /// # Errors
    ///
    /// Returns an error if the `AnnDataSet` object is closed or the backend fails to read `X`.
    #[getter(X)]
    pub fn get_x(&self) -> Result<Option<PyArrayElem>> {
        self.0.get_x()
    }

    /// Observation annotations.
    ///
    /// Returns
    /// -------
    /// `PyDataFrameElem`
    #[getter(obs)]
    fn get_obs(&self) -> Result<Option<PyDataFrameElem>> {
        self.0.get_obs()
    }
    #[setter(obs)]
    fn set_obs(&self, obs: Option<Bound<'_, PyAny>>) -> Result<()> {
        self.0.set_obs(obs)
    }

    /// Variable annotations.
    ///
    /// Returns
    /// -------
    /// `PyDataFrameElem`
    #[getter(var)]
    fn get_var(&self) -> Result<Option<PyDataFrameElem>> {
        self.0.get_var()
    }
    #[setter(var)]
    fn set_var(&self, var: Option<Bound<'_, PyAny>>) -> Result<()> {
        self.0.set_var(var)
    }

    /// Unstructured annotation (ordered dictionary).
    ///
    /// Returns
    /// -------
    /// `PyElemCollection`
    ///
    /// # Errors
    ///
    /// Returns an error if the `AnnDataSet` object is closed or the backend fails to read `uns`.
    #[getter(uns)]
    pub fn get_uns(&self) -> Result<Option<PyElemCollection>> {
        self.0.get_uns()
    }
    /// Set the unstructured annotation.
    ///
    /// # Errors
    ///
    /// Returns an error if the `AnnDataSet` object is closed or `uns` cannot be converted, or the backend fails to write `uns`.
    #[setter(uns)]
    pub fn set_uns(&self, uns: Option<HashMap<String, PyData>>) -> Result<()> {
        self.0.set_uns(uns)
    }

    /// Get `obsm`.
    ///
    /// # Errors
    ///
    /// Returns an error if the `AnnDataSet` object is closed or the backend fails to read `obsm`.
    #[getter(obsm)]
    pub fn get_obsm(&self) -> Result<Option<PyAxisArrays>> {
        self.0.get_obsm()
    }
    /// Set `obsm`.
    ///
    /// # Errors
    ///
    /// Returns an error if the `AnnDataSet` object is closed or `obsm` cannot be converted, or the backend fails to write `obsm`.
    #[setter(obsm)]
    pub fn set_obsm(&self, obsm: Option<HashMap<String, PyArrayData>>) -> Result<()> {
        self.0.set_obsm(obsm)
    }

    /// Get `obsp`.
    ///
    /// # Errors
    ///
    /// Returns an error if the `AnnDataSet` object is closed or the backend fails to read `obsp`.
    #[getter(obsp)]
    pub fn get_obsp(&self) -> Result<Option<PyAxisArrays>> {
        self.0.get_obsp()
    }
    /// Set `obsp`.
    ///
    /// # Errors
    ///
    /// Returns an error if the `AnnDataSet` object is closed or `obsp` cannot be converted, or the backend fails to write `obsp`.
    #[setter(obsp)]
    pub fn set_obsp(&self, obsp: Option<HashMap<String, PyArrayData>>) -> Result<()> {
        self.0.set_obsp(obsp)
    }

    /// Get `varm`.
    ///
    /// # Errors
    ///
    /// Returns an error if the `AnnDataSet` object is closed or the backend fails to read `varm`.
    #[getter(varm)]
    pub fn get_varm(&self) -> Result<Option<PyAxisArrays>> {
        self.0.get_varm()
    }
    /// Set `varm`.
    ///
    /// # Errors
    ///
    /// Returns an error if the `AnnDataSet` object is closed or `varm` cannot be converted, or the backend fails to write `varm`.
    #[setter(varm)]
    pub fn set_varm(&self, varm: Option<HashMap<String, PyArrayData>>) -> Result<()> {
        self.0.set_varm(varm)
    }

    /// Get `varp`.
    ///
    /// # Errors
    ///
    /// Returns an error if the `AnnDataSet` object is closed or the backend fails to read `varp`.
    #[getter(varp)]
    pub fn get_varp(&self) -> Result<Option<PyAxisArrays>> {
        self.0.get_varp()
    }
    /// Set `varp`.
    ///
    /// # Errors
    ///
    /// Returns an error if the `AnnDataSet` object is closed or `varp` cannot be converted, or the backend fails to write `varp`.
    #[setter(varp)]
    pub fn set_varp(&self, varp: Option<HashMap<String, PyArrayData>>) -> Result<()> {
        self.0.set_varp(varp)
    }

    /// View into the component `AnnData` objects.
    ///
    /// Returns
    /// -------
    /// `StackedAnnData`
    ///
    /// # Errors
    ///
    /// Returns an error if the `AnnDataSet` object is closed or the component `AnnData` objects cannot be accessed.
    #[getter(adatas)]
    pub fn adatas(&self) -> Result<StackedAnnData> {
        self.0.get_adatas()
    }

    /// Convert `AnnDataSet` to `AnnData` object.
    ///
    /// # Errors
    ///
    /// Returns an error if an index is invalid, the backend is unsupported, or reading or writing the data fails.
    #[pyo3(
        signature = (obs_indices=None, var_indices=None, copy_x=true, file=None, backend=None),
        text_signature = "($self, obs_indices=None, var_indices=None, copy_x=True, file=None, backed=None)",
    )]
    pub fn to_adata<'py>(
        &self,
        py: Python<'py>,
        obs_indices: Option<&Bound<'_, PyAny>>,
        var_indices: Option<&Bound<'_, PyAny>>,
        copy_x: bool,
        file: Option<PathBuf>,
        backend: Option<&str>,
    ) -> Result<Bound<'py, PyAny>> {
        let i = obs_indices
            .map(|x| self.select_obs(x))
            .transpose()?
            .unwrap_or(SelectInfoElem::full());
        let j = var_indices
            .map(|x| self.select_var(x))
            .transpose()?
            .unwrap_or(SelectInfoElem::full());
        self.0.to_adata(py, &[i, j], copy_x, file, backend)
    }

    /// Split the `AnnDataSet` object into multiple `AnnData` objects based on grouping keys.
    /// The length of the grouping keys must match the number of observations.
    ///
    /// Parameters
    /// ----------
    /// key: str | list[str]
    ///     Grouping key(s). Can be a single column name or a list of column names in `obs`.
    ///     The grouping keys may contain `None` values, in which case the corresponding
    ///     observations are ignored.
    /// `out_dir`: Path
    ///     Output directory to save the split `AnnData` files.
    ///
    /// Returns
    /// -------
    /// dict[str, `AnnData`]
    ///     A dictionary mapping each unique key to its corresponding `AnnData` object.
    ///
    /// # Errors
    ///
    /// Returns an error if `key` is not a valid grouping, or splitting or writing the output files fails.
    #[pyo3(
        signature = (key, out_dir="./".into()),
        text_signature = "($self, key, out_dir='./')",
    )]
    pub fn split_obs_by(
        &self,
        key: Bound<'_, PyAny>,
        out_dir: PathBuf,
    ) -> Result<HashMap<String, AnnData>> {
        self.0.split_obs_by(key, out_dir)
    }

    /// Parameters
    /// ----------
    /// `chunk_size` : int
    ///     Row size of a single chunk. Default: 500.
    ///
    /// # Errors
    ///
    /// Returns an error if the `AnnDataSet` object is closed or `X` cannot be read in chunks.
    #[pyo3(
        signature = (chunk_size=500, /),
        text_signature = "($self, chunk_size=500, /)",
        name = "chunked_X",
    )]
    pub fn chunked_x(&self, chunk_size: usize) -> Result<PyChunkedArray> {
        self.0.chunked_x(chunk_size)
    }

    /// Whether the `AnnDataSet` object is backed. This is always true.
    ///
    /// Returns
    /// -------
    /// bool
    #[getter]
    #[must_use]
    pub fn isbacked(&self) -> bool {
        true
    }

    /// Close the `AnnDataSet` object.
    ///
    /// # Errors
    ///
    /// Returns an error if closing the underlying file fails.
    #[pyo3(text_signature = "($self)")]
    pub fn close(&self) -> Result<()> {
        self.0.close()
    }

    /// If the `AnnDataSet` object has been closed.
    ///
    /// Returns
    /// -------
    /// bool
    #[pyo3(text_signature = "($self)")]
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.0.is_closed()
    }

    #[getter]
    #[must_use]
    pub fn backend(&self) -> String {
        self.0.backend().to_string()
    }

    fn __repr__(&self) -> String {
        self.0.show()
    }

    fn __str__(&self) -> String {
        self.__repr__()
    }
}

/*
/// Lazily concatenated AnnData objects.
#[pyclass]
#[repr(transparent)]
pub struct StackedAnnData(pub Slot<anndata::StackedAnnData>);
*/

trait AnnDataSetTrait: Send + Sync + Downcast {
    fn shape(&self) -> Result<(usize, usize)>;
    fn obs_names(&self) -> Result<DataFrameIndex>;
    fn set_obs_names(&self, names: Bound<'_, PyAny>) -> Result<()>;
    fn obs_ix(&self, index: &Bound<'_, PyAny>) -> Result<Vec<usize>>;
    fn var_names(&self) -> Result<DataFrameIndex>;
    fn set_var_names(&self, names: Bound<'_, PyAny>) -> Result<()>;
    fn var_ix(&self, index: Bound<'_, PyAny>) -> Result<Vec<usize>>;

    fn get_x(&self) -> Result<Option<PyArrayElem>>;
    fn get_obs(&self) -> Result<Option<PyDataFrameElem>>;
    fn get_var(&self) -> Result<Option<PyDataFrameElem>>;
    fn get_uns(&self) -> Result<Option<PyElemCollection>>;
    fn get_obsm(&self) -> Result<Option<PyAxisArrays>>;
    fn get_obsp(&self) -> Result<Option<PyAxisArrays>>;
    fn get_varm(&self) -> Result<Option<PyAxisArrays>>;
    fn get_varp(&self) -> Result<Option<PyAxisArrays>>;

    fn set_obs(&self, obs: Option<Bound<'_, PyAny>>) -> Result<()>;
    fn set_var(&self, var: Option<Bound<'_, PyAny>>) -> Result<()>;
    fn set_uns(&self, uns: Option<HashMap<String, PyData>>) -> Result<()>;
    fn set_obsm(&self, obsm: Option<HashMap<String, PyArrayData>>) -> Result<()>;
    fn set_obsp(&self, obsp: Option<HashMap<String, PyArrayData>>) -> Result<()>;
    fn set_varm(&self, varm: Option<HashMap<String, PyArrayData>>) -> Result<()>;
    fn set_varp(&self, varp: Option<HashMap<String, PyArrayData>>) -> Result<()>;

    fn get_adatas(&self) -> Result<StackedAnnData>;

    fn to_adata<'py>(
        &self,
        py: Python<'py>,
        slice: &[SelectInfoElem],
        copy_x: bool,
        file: Option<PathBuf>,
        backend: Option<&str>,
    ) -> Result<Bound<'py, PyAny>>;

    fn split_obs_by(
        &self,
        key: Bound<'_, PyAny>,
        out_dir: PathBuf,
    ) -> Result<HashMap<String, AnnData>>;

    fn chunked_x(&self, chunk_size: usize) -> Result<PyChunkedArray>;

    fn backend(&self) -> &str;
    fn is_closed(&self) -> bool;
    fn show(&self) -> String;

    fn close(&self) -> Result<()>;
    fn clone_ref(&self) -> Box<dyn AnnDataSetTrait>;
}
impl_downcast!(AnnDataSetTrait);

impl<B: Backend> AnnDataSetTrait for Slot<anndata::AnnDataSet<B>> {
    fn shape(&self) -> Result<(usize, usize)> {
        let inner = self.inner()?;
        Ok((inner.n_obs()?, inner.n_vars()?))
    }

    fn obs_names(&self) -> Result<DataFrameIndex> {
        self.inner()?.obs_names()
    }

    fn set_obs_names(&self, names: Bound<'_, PyAny>) -> Result<()> {
        let obs_names: Result<DataFrameIndex> = Ok(extract_strings(&names)?.into());
        self.inner()?.set_obs_names(obs_names?)
    }

    fn obs_ix(&self, index: &Bound<'_, PyAny>) -> Result<Vec<usize>> {
        let names = extract_strings(index)?;
        self.inner()?.obs_ix(names.iter().map(String::as_str))
    }

    fn var_names(&self) -> Result<DataFrameIndex> {
        self.inner()?.var_names()
    }

    fn set_var_names(&self, names: Bound<'_, PyAny>) -> Result<()> {
        let var_names: Result<DataFrameIndex> = Ok(extract_strings(&names)?.into());
        self.inner()?.set_var_names(var_names?)
    }

    fn var_ix(&self, index: Bound<'_, PyAny>) -> Result<Vec<usize>> {
        let names = extract_strings(&index)?;
        self.inner()?.var_ix(names.iter().map(String::as_str))
    }

    fn get_x(&self) -> Result<Option<PyArrayElem>> {
        Ok(self.inner()?.x()?.map(Into::into))
    }
    fn get_obs(&self) -> Result<Option<PyDataFrameElem>> {
        let inner = self.inner()?;
        let obs = inner.get_anno().get_obs();
        Ok((!obs.is_none()).then(|| obs.clone().into()))
    }
    fn get_var(&self) -> Result<Option<PyDataFrameElem>> {
        let inner = self.inner()?;
        let var = inner.get_anno().get_var();
        Ok((!var.is_none()).then(|| var.clone().into()))
    }
    fn get_uns(&self) -> Result<Option<PyElemCollection>> {
        let inner = self.inner()?;
        let uns = inner.get_anno().uns()?;
        Ok((!uns.is_none()).then(|| uns.clone().into()))
    }
    fn get_obsm(&self) -> Result<Option<PyAxisArrays>> {
        let inner = self.inner()?;
        let obsm = inner.get_anno().obsm()?;
        Ok((!obsm.is_none()).then(|| obsm.clone().into()))
    }
    fn get_obsp(&self) -> Result<Option<PyAxisArrays>> {
        let inner = self.inner()?;
        let obsp = inner.get_anno().obsp()?;
        Ok((!obsp.is_none()).then(|| obsp.clone().into()))
    }
    fn get_varm(&self) -> Result<Option<PyAxisArrays>> {
        let inner = self.inner()?;
        let varm = inner.get_anno().varm()?;
        Ok((!varm.is_none()).then(|| varm.clone().into()))
    }
    fn get_varp(&self) -> Result<Option<PyAxisArrays>> {
        let inner = self.inner()?;
        let varp = inner.get_anno().varp()?;
        Ok((!varp.is_none()).then(|| varp.clone().into()))
    }

    fn set_obs(&self, obs: Option<Bound<'_, PyAny>>) -> Result<()> {
        let inner = self.inner()?;
        if let Some(x) = obs {
            let py = x.py();
            let ob = if isinstance_of_pandas(&x)? {
                py.import("polars")?.call_method1("from_pandas", (x,))?
            } else if x.is_instance_of::<pyo3::types::PyDict>() {
                py.import("polars")?.call_method1("from_dict", (x,))?
            } else {
                x
            };
            inner.set_obs(ob.extract::<PyDataFrame>()?.0)?;
        } else {
            inner.del_obs()?;
        }
        Ok(())
    }
    fn set_var(&self, var: Option<Bound<'_, PyAny>>) -> Result<()> {
        let inner = self.inner()?;
        if let Some(x) = var {
            let py = x.py();
            let ob = if isinstance_of_pandas(&x)? {
                py.import("polars")?.call_method1("from_pandas", (x,))?
            } else if x.is_instance_of::<pyo3::types::PyDict>() {
                py.import("polars")?.call_method1("from_dict", (x,))?
            } else {
                x
            };
            inner.set_var(ob.extract::<PyDataFrame>()?.0)?;
        } else {
            inner.del_var()?;
        }
        Ok(())
    }
    fn set_uns(&self, uns: Option<HashMap<String, PyData>>) -> Result<()> {
        let inner = self.inner()?;
        if let Some(u) = uns {
            inner.set_uns(u)?;
        } else {
            inner.del_uns()?;
        }
        Ok(())
    }
    fn set_obsm(&self, obsm: Option<HashMap<String, PyArrayData>>) -> Result<()> {
        let inner = self.inner()?;
        if let Some(o) = obsm {
            inner.set_obsm(o)?;
        } else {
            inner.del_obsm()?;
        }
        Ok(())
    }
    fn set_obsp(&self, obsp: Option<HashMap<String, PyArrayData>>) -> Result<()> {
        let inner = self.inner()?;
        if let Some(o) = obsp {
            inner.set_obsp(o)?;
        } else {
            inner.del_obsp()?;
        }
        Ok(())
    }
    fn set_varm(&self, varm: Option<HashMap<String, PyArrayData>>) -> Result<()> {
        let inner = self.inner()?;
        if let Some(v) = varm {
            inner.set_varm(v)?;
        } else {
            inner.del_varm()?;
        }
        Ok(())
    }
    fn set_varp(&self, varp: Option<HashMap<String, PyArrayData>>) -> Result<()> {
        let inner = self.inner()?;
        if let Some(v) = varp {
            inner.set_varp(v)?;
        } else {
            inner.del_varp()?;
        }
        Ok(())
    }

    fn get_adatas(&self) -> Result<StackedAnnData> {
        Ok(self.inner()?.adatas().clone().into())
    }

    fn to_adata<'py>(
        &self,
        py: Python<'py>,
        slice: &[SelectInfoElem],
        copy_x: bool,
        file: Option<PathBuf>,
        backend: Option<&str>,
    ) -> Result<Bound<'py, PyAny>> {
        let inner = self.inner()?;
        if let Some(file) = file {
            let backend = get_backend(&file, backend);
            match backend {
                H5::NAME => {
                    let adata = inner.to_adata_select::<H5, _, _>(slice, file, copy_x)?;
                    Ok(AnnData::from(adata).into_pyobject(py)?.into_any())
                }
                x => bail!("Unsupported backend: {x}"),
            }
        } else {
            let adata = PyAnnData::new(py)?;
            let obs_slice = SelectInfoElemBounds::new(&slice[0], inner.n_obs()?)?;
            let var_slice = SelectInfoElemBounds::new(&slice[1], inner.n_vars()?)?;
            let n_obs = obs_slice.len();
            let n_vars = var_slice.len();
            adata.set_n_obs(n_obs)?;
            adata.set_n_vars(n_vars)?;

            if copy_x {
                // Set X
                if let Some(x) = inner.x()?.slice::<ArrayData, _>(slice)? {
                    adata.set_x(x)?;
                }
            }
            {
                // Set obs and var
                adata.set_obs_names(inner.obs_names()?.select(&slice[0])?)?;
                adata.set_obs(inner.read_obs()?.select_axis(0, &slice[0])?)?;
                adata.set_var_names(inner.var_names()?.select(&slice[1])?)?;
                adata.set_var(inner.read_var()?.select_axis(0, &slice[1])?)?;
            }
            copy_uns(inner.uns()?, adata.uns()?)?;
            copy_axis_arrays(inner.obsm()?, adata.obsm()?, [Some(&slice[0]), None])?;
            copy_axis_arrays(
                inner.obsp()?,
                adata.obsp()?,
                [Some(&slice[0]), Some(&slice[0])],
            )?;
            copy_axis_arrays(inner.varm()?, adata.varm()?, [Some(&slice[1]), None])?;
            copy_axis_arrays(
                inner.varp()?,
                adata.varp()?,
                [Some(&slice[1]), Some(&slice[1])],
            )?;
            Ok(adata.into_pyobject(py)?)
        }
    }

    fn split_obs_by(
        &self,
        key: Bound<'_, PyAny>,
        out_dir: PathBuf,
    ) -> Result<HashMap<String, AnnData>> {
        let inner = self.inner()?;

        let keys = if let Ok(key) = key.extract::<String>() {
            let obs = inner.read_obs()?;
            obs.column(&key)?
                .str()?
                .iter()
                .map(|x| x.map(ToString::to_string))
                .collect()
        } else {
            key.extract::<Vec<Option<String>>>()?
        };

        let split_data = inner.split_obs_by::<H5, _>(&keys, &out_dir)?;
        split_data
            .into_iter()
            .map(|(k, v)| Ok((k, AnnData::from(v))))
            .collect()
    }

    fn chunked_x(&self, chunk_size: usize) -> Result<PyChunkedArray> {
        Ok(match self.inner()?.x()? {
            Some(x) => x.chunked(chunk_size)?.into(),
            None => std::iter::empty().into(),
        })
    }

    fn backend(&self) -> &str {
        B::NAME
    }

    fn is_closed(&self) -> bool {
        self.is_none()
    }

    fn show(&self) -> String {
        if self.is_none() {
            "Closed AnnDataSet object".to_string()
        } else {
            format!("{self}")
        }
    }

    fn close(&self) -> Result<()> {
        if let Some(inner) = self.extract() {
            inner.close()?;
        }
        Ok(())
    }

    fn clone_ref(&self) -> Box<dyn AnnDataSetTrait> {
        Box::new(self.clone())
    }
}
