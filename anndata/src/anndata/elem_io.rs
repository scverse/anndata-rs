use crate::{
    DataFrameElem, ElemCollection,
    backend::{Backend, DataContainer, GroupOp, IoError},
    container::{
        Axis, AxisArrays, Collection, Dim, InnerCollection, Slot, collection::IndexedAxis,
    },
    data::MAPPING_ENCODING,
};

use anyhow::Result;
use std::sync::Arc;

pub(crate) fn open_df<B: Backend>(root: &B::Store, name: &str) -> Result<DataFrameElem<B>> {
    match DataContainer::open(root, name) {
        Ok(container) => DataFrameElem::try_from(container),
        Err(IoError::NotFound(_)) => Ok(Slot::none()),
        Err(e) => Err(e.into()),
    }
}

// Helper function to create a new observation matrix (obsm)
// Dataframes stored in obsm are indexed by the obs names.
pub(crate) fn open_obsm<B: Backend>(group: B::Group, n_obs: Option<&Dim>) -> Result<AxisArrays<B>> {
    AxisArrays::new(group, Axis::Row, n_obs, None, Some(IndexedAxis::Obs))
}

// Helper function to create a new pairwise observation matrix (obsp)
pub(crate) fn open_obsp<B: Backend>(group: B::Group, n_obs: Option<&Dim>) -> Result<AxisArrays<B>> {
    AxisArrays::new(group, Axis::Pairwise, n_obs, None, None)
}

// Helper function to create a new variable matrix (varm)
pub(crate) fn open_varm<B: Backend>(
    group: B::Group,
    n_vars: Option<&Dim>,
) -> Result<AxisArrays<B>> {
    AxisArrays::new(group, Axis::Row, n_vars, None, Some(IndexedAxis::Var))
}

// Helper function to create a new pairwise variable matrix (varp)
pub(crate) fn open_varp<B: Backend>(
    group: B::Group,
    n_vars: Option<&Dim>,
) -> Result<AxisArrays<B>> {
    AxisArrays::new(group, Axis::Pairwise, n_vars, None, None)
}

// Helper function to create new layers of data
pub(crate) fn open_layers<B: Backend>(
    group: B::Group,
    n_obs: Option<&Dim>,
    n_vars: Option<&Dim>,
) -> Result<AxisArrays<B>> {
    AxisArrays::new(group, Axis::RowColumn, n_obs, n_vars, None)
}

pub(crate) fn new_mapping<G: GroupOp<B>, B: Backend>(store: &G, name: &str) -> Result<B::Group> {
    let mut g = store.new_group(name)?;
    MAPPING_ENCODING.save(&mut g)?;
    Ok(g)
}

/// Open the mapping `name` if it exists, else leave it empty without writing (so read-only files work).
/// Either way, it creates the group again on the first write.
pub(crate) fn open_mapping<B: Backend, T: InnerCollection + 'static>(
    file: &B::Store,
    name: &'static str,
    open: impl Fn(B::Group) -> Result<Collection<T>> + Send + Sync + 'static,
) -> Result<Collection<T>> {
    let collection = match file.open_group(name) {
        Ok(group) => open(group)?,
        Err(IoError::NotFound(_)) => Collection::empty(),
        Err(e) => return Err(e.into()),
    };
    let file = file.clone();
    Ok(collection.with_init(Arc::new(move || open(new_mapping(&file, name)?))))
}

type Mappings<B> = (
    AxisArrays<B>,
    AxisArrays<B>,
    AxisArrays<B>,
    AxisArrays<B>,
    ElemCollection<B>,
    AxisArrays<B>,
);

/// Open `obsm`, `obsp`, `varm`, `varp`, `uns` and `layers` with [`open_mapping`].
pub(crate) fn open_mappings<B: Backend>(
    file: &B::Store,
    n_obs: &Dim,
    n_vars: &Dim,
) -> Result<Mappings<B>> {
    let (o, v) = (n_obs.clone(), n_vars.clone());
    let obsm = open_mapping::<B, _>(file, "obsm", move |g| open_obsm(g, Some(&o)))?;
    let o = n_obs.clone();
    let obsp = open_mapping::<B, _>(file, "obsp", move |g| open_obsp(g, Some(&o)))?;
    let varm = open_mapping::<B, _>(file, "varm", move |g| open_varm(g, Some(&v)))?;
    let v = n_vars.clone();
    let varp = open_mapping::<B, _>(file, "varp", move |g| open_varp(g, Some(&v)))?;
    let uns = open_mapping::<B, _>(file, "uns", ElemCollection::new)?;
    let (o, v) = (n_obs.clone(), n_vars.clone());
    let layers = open_mapping::<B, _>(file, "layers", move |g| open_layers(g, Some(&o), Some(&v)))?;
    Ok((obsm, obsp, varm, varp, uns, layers))
}
