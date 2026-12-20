use crate::data::utils::array_major_minor_index_default;
use crate::data::utils::to_usize;
use crate::data::{
    ArrayData, Data, DataFrameIndex, DynArray, DynIndSparseMatrix, DynSparseMatrix, Element,
};
use crate::{AnnDataOp, ArrayElemOp, AxisArraysOp, ElemCollectionOp, HasShape};
use anyhow::{Context, Result, bail, ensure};
use indexmap::IndexSet;
use itertools::Itertools;
use log::warn;
use mitsein::slice1::Slice1;
use polars::chunked_array::builder::CategoricalChunkedBuilder;
use polars::frame::DataFrame;
use polars::prelude::{AnyValue, Categorical32Type, Column, DataType, IntoLazy, NamedFrom};
use polars::series::{IntoSeries, Series};
use sprs::{CsMatI, SpIndex};

#[derive(Debug, Clone, Copy)]
pub enum JoinType {
    Inner,
    Outer,
}

/// Concatenate multiple `AnnData` objects into one.
///
/// This function concatenates multiple `AnnData` objects along the observation axis (`obs`),
/// aligning the variable axis (`var`) according to the specified join type (inner or outer).
/// It also concatenates associated data structures such as `obsm`, `obsp`, `layers`, and shared `uns` elements.
///
/// # Arguments
/// - `adatas`: A non-empty slice of `AnnData` objects to concatenate.
/// - `join`: The type of join to perform on the variables (`var`).
/// - `label`: An optional label for the keys column in `obs`.
/// - `keys`: An optional slice of keys to label each `AnnData` object in `obs`.
/// - `out`: The output `AnnData` object to store the concatenated result.
///
/// # Errors
///
/// Returns an error if the inputs are empty or inconsistent, or reading from the inputs or writing to `out` fails.
pub fn concat<A: AnnDataOp, O: AnnDataOp, S: ToString>(
    adatas: &[A],
    join: JoinType,
    label: Option<&str>,
    keys: Option<&[S]>,
    out: &O,
) -> Result<()> {
    let adatas = Slice1::try_from_slice(adatas)
        .map_err(|_| anyhow::anyhow!("need at least one AnnData object to concatenate"))?;

    // Concatenate var_names
    let common_vars = adatas
        .iter1()
        .map(|x| anyhow::Ok(x.var_names()?.into_iter().collect::<IndexSet<_>>()));
    let common_vars: IndexSet<String> = match join {
        JoinType::Inner => common_vars.reduce(|a, b| Ok(a?.intersection(&b?).cloned().collect())),
        JoinType::Outer => common_vars.reduce(|a, b| Ok(a?.union(&b?).cloned().collect())),
    }?;
    out.set_var_names(common_vars.iter().cloned().collect())?;

    concat_vars(out, adatas, &common_vars)?;
    concat_obs(join, label, keys, out, adatas)?;
    concat_x(out, adatas, &common_vars)?;
    concat_obsm(out, adatas)?;
    concat_obsp(out, adatas)?;
    concat_layers(out, adatas, &common_vars)?;
    merge_uns(out, adatas)?;

    Ok(())
}

fn concat_vars<A: AnnDataOp, O: AnnDataOp>(
    out: &O,
    adatas: &mitsein::NonEmpty<[A]>,
    common_vars: &IndexSet<String>,
) -> Result<()> {
    let df_var = adatas
        .iter1()
        .map(|adata| {
            let var = adata.read_var()?;
            let var_names = adata.var_names()?;
            // Creating the series
            let columns: Vec<_> = var
                .columns()
                .iter()
                .map(|s| align_series(s, &var_names, common_vars))
                .try_collect()?;
            Ok(DataFrame::new_infer_height(columns)?)
        })
        .reduce(|a, b| {
            let mut a = a?;
            merge_df(&mut a, &b?)?;
            anyhow::Ok(a)
        })?;
    out.set_var(df_var)?;
    Ok(())
}

fn concat_obs<A: AnnDataOp, O: AnnDataOp, S: ToString>(
    join: JoinType,
    label: Option<&str>,
    keys: Option<&[S]>,
    out: &O,
    adatas: &mitsein::NonEmpty<[A]>,
) -> Result<()> {
    let obs_names = adatas
        .iter()
        .map(AnnDataOp::obs_names)
        .flatten_ok()
        .try_collect()?;
    out.set_obs_names(obs_names)?;
    let mut dfs: Vec<DataFrame> = adatas.iter().map(AnnDataOp::read_obs).try_collect()?;
    if let Some(keys) = keys {
        for (df, key) in dfs.iter_mut().zip_eq(keys.iter()) {
            let s = Series::new(
                label.unwrap_or("label").into(),
                vec![key.to_string(); df.height()],
            );
            df.insert_column(0, s.into())?;
        }
    }
    let dfs = dfs.into_iter().map(IntoLazy::lazy).collect::<Vec<_>>();
    let mut args = polars::prelude::UnionArgs::default();
    match join {
        JoinType::Inner => args.diagonal = false,
        JoinType::Outer => args.diagonal = true,
    }
    let df_obs = polars::prelude::concat(&dfs, args)?.collect()?;
    out.set_obs(df_obs)?;
    Ok(())
}

fn concat_x<A: AnnDataOp, O: AnnDataOp>(
    out: &O,
    adatas: &mitsein::NonEmpty<[A]>,
    common_vars: &IndexSet<String>,
) -> Result<()> {
    if adatas
        .iter()
        .map(AnnDataOp::x)
        .process_results(|mut xs| xs.any(|x| x.is_none()))?
    {
        warn!("Some AnnData objects have no X matrix. The concatenated X matrix will be None.");
    } else {
        // the writer gets an iterator that stops at the first error, which is then returned
        let xs = align_vars(adatas, common_vars, |adata| adata.x()?.read());
        itertools::process_results(xs, |iter| out.set_x_from_iter(iter))??;
    }
    Ok(())
}

fn concat_obsm<A: AnnDataOp, O: AnnDataOp>(out: &O, adatas: &mitsein::NonEmpty<[A]>) -> Result<()> {
    let obsm: Vec<_> = adatas.iter().map(|x| x.obsm()).try_collect()?;
    let common_keys = common_keys(adatas, |x| x.obsm()?.keys())?;
    for key in common_keys {
        let arrs = concat_axis_arrays(&obsm, &key)?;
        itertools::process_results(arrs, |arrs| out.obsm()?.add_iter(&key, arrs))??;
    }
    Ok(())
}

/// Concatenate obsp block-diagonally: pairs from different objects stay empty
fn concat_obsp<A: AnnDataOp, O: AnnDataOp>(out: &O, adatas: &mitsein::NonEmpty<[A]>) -> Result<()> {
    let common_keys = common_keys(adatas, |x| x.obsp()?.keys())?;
    let n_obs_total: usize = adatas.iter().map(AnnDataOp::n_obs).sum::<Result<_>>()?;
    for key in common_keys {
        let mut offset = 0;
        let blocks = adatas.iter().map(|adata| {
            let n_obs = adata.n_obs()?;
            let cols: Vec<_> = (0..n_obs_total)
                .map(|i| (offset..offset + n_obs).contains(&i).then(|| i - offset))
                .collect();
            offset += n_obs;
            let arr: ArrayData = adata
                .obsp()?
                .get_item(&key)?
                .with_context(|| format!("obsp[{key:?}] disappeared during concatenation"))?;
            ensure!(
                arr.shape().as_ref() == [n_obs, n_obs],
                "obsp[{key:?}] has shape {}, expected ({n_obs}, {n_obs})",
                arr.shape()
            );
            index_array(arr, &(0..n_obs).map(Some).collect::<Vec<_>>(), &cols)
        });
        itertools::process_results(blocks, |blocks| out.obsp()?.add_iter(&key, blocks))??;
    }
    Ok(())
}

/// Concat layers, aligned to the joined vars like X
fn concat_layers<A: AnnDataOp, O: AnnDataOp>(
    out: &O,
    adatas: &mitsein::NonEmpty<[A]>,
    common_vars: &IndexSet<String>,
) -> Result<()> {
    let common_keys = common_keys(adatas, |x| x.layers()?.keys())?;
    for key in common_keys {
        let arrs = align_vars(adatas, common_vars, |adata| adata.layers()?.get_item(&key));
        itertools::process_results(arrs, |arrs| out.layers()?.add_iter(&key, arrs))??;
    }
    Ok(())
}

/// Add shared uns elements.
fn merge_uns<A: AnnDataOp, O: AnnDataOp>(out: &O, adatas: &mitsein::NonEmpty<[A]>) -> Result<()> {
    let (first, rest) = adatas.split_first();
    let first = first.uns()?;
    let rest: Vec<_> = rest.iter().map(|x| x.uns()).try_collect()?;
    let common_keys = common_keys(adatas, |x| x.uns()?.keys())?;
    for key in common_keys {
        let Some(value) = first.get_item::<Data>(&key)? else {
            continue;
        };
        // stops reading at the first error or mismatch
        let all_equal = itertools::process_results(
            rest.iter().map(|x| x.get_item::<Data>(&key)),
            |mut items| items.all(|v| v.as_ref() == Some(&value)),
        )?;
        if all_equal {
            out.uns()?.add(&key, value)?;
        }
    }
    Ok(())
}

/// Keys present in the collection `keys` returns for each of `adatas`.
fn common_keys<A: AnnDataOp>(
    adatas: &Slice1<A>,
    keys: impl Fn(&A) -> Result<Vec<String>>,
) -> Result<IndexSet<String>> {
    adatas
        .iter1()
        .map(|x| anyhow::Ok(keys(x)?.into_iter().collect::<IndexSet<_>>()))
        .reduce(|a, b| Ok(a?.intersection(&b?).cloned().collect()))
}

fn merge_df(this: &mut DataFrame, other: &DataFrame) -> Result<()> {
    if other.height() == 0 {
        return Ok(());
    }
    ensure!(
        this.height() == other.height(),
        "DataFrames must have the same number of rows"
    );
    for other_s in other.columns() {
        let name = other_s.name();
        if let Some(i) = this.get_column_index(name) {
            let this_s = this.column(name)?;
            let new_column = this_s
                .as_materialized_series()
                .iter()
                .zip(other_s.as_materialized_series().iter())
                .map(|(this_v, other_v)| {
                    if other_v.is_null() {
                        this_v.clone()
                    } else {
                        other_v.clone()
                    }
                })
                .collect::<Vec<_>>();
            let dtype = match (this_s.dtype(), other_s.dtype()) {
                (DataType::Categorical(_, _), _) => this_s.dtype(),
                (_, DataType::Categorical(_, _)) => other_s.dtype(),
                _ => this_s.dtype(),
            };
            let new_column = match dtype {
                DataType::Categorical(_, _) => {
                    let mut builder: CategoricalChunkedBuilder<Categorical32Type> =
                        CategoricalChunkedBuilder::new(name.clone(), dtype.clone());
                    for x in &new_column {
                        if let Some(x) = x.get_str() {
                            builder.append_str(x)?;
                        } else {
                            builder.append_null();
                        }
                    }
                    builder.finish().into_series()
                }
                _ => Series::from_any_values_and_dtype(name.clone(), &new_column, dtype, false)?,
            };
            this.replace_column(i, new_column.into())?;
        } else {
            this.insert_column(this.width(), other_s.clone())?;
        }
    }
    Ok(())
}

/// Reorganize a column to match the new row names, filling in missing values with `None`.
fn align_series(
    series: &Column,
    row_names: &DataFrameIndex,
    new_row_names: &IndexSet<String>,
) -> Result<Column> {
    let name = series.name();
    let dtype = series.dtype();
    let new_series = if let DataType::Categorical(_, _) = dtype {
        let mut builder: CategoricalChunkedBuilder<Categorical32Type> =
            CategoricalChunkedBuilder::new(name.clone(), dtype.clone());
        for key in new_row_names {
            let item = row_names
                .get_index(key)
                .map(|i| series.get(i))
                .transpose()?;
            if let Some(s) = item.as_ref().and_then(|x| x.get_str()) {
                builder.append_str(s)?;
            } else {
                builder.append_null();
            }
        }
        builder.finish().into_series()
    } else {
        let values: Result<Vec<_>> = new_row_names
            .iter()
            .map(|key| {
                if let Some(i) = row_names.get_index(key) {
                    Ok(series.get(i)?)
                } else {
                    Ok(AnyValue::Null)
                }
            })
            .collect();
        Series::from_any_values_and_dtype(name.clone(), &values?, dtype, false)?
    };
    Ok(new_series.into())
}

fn index_array(
    arr: ArrayData,
    row_indices: &[Option<usize>],
    col_indices: &[Option<usize>],
) -> Result<ArrayData> {
    macro_rules! fun_array {
        ($variant:ident, $value:expr) => {
            array_major_minor_index_default(
                row_indices,
                col_indices,
                &$value
                    .into_dimensionality()
                    .context("concatenating X with more than 2 dimensions is not supported")?,
            )
            .into()
        };
    }

    macro_rules! fun_csr {
        ($variant:ident, $value:expr) => {{ DynSparseMatrix::$variant(index_csr(row_indices, col_indices, &$value)?) }};
    }

    macro_rules! fun_ind {
        ($variant:ident, $value:expr) => {
            DynIndSparseMatrix::$variant(crate::macros::dyn_map!($value, DynSparseMatrix, fun_csr))
                .into()
        };
    }

    Ok(match arr {
        ArrayData::Array(x) => crate::macros::dyn_map!(x, DynArray, fun_array),
        ArrayData::CsrMatrix(x) => crate::macros::dyn_index_map!(x, DynIndSparseMatrix, fun_ind),
        x => bail!("concatenating X of type {} is not supported", x.data_type()),
    })
}

fn index_csr<N: Clone, T: SpIndex>(
    row_indices: &[Option<usize>],
    col_indices: &[Option<usize>],
    matrix: &CsMatI<N, T, u64>,
) -> Result<CsMatI<N, T, u64>> {
    debug_assert!(matrix.is_csr());

    // Map each source column to its position(s) in the aligned output. Missing
    // output columns have no source entry and therefore remain all-zero.
    let mut col_mapping = vec![Vec::new(); matrix.cols()];
    for (output_col, source_col) in col_indices.iter().enumerate() {
        if let Some(source_col) = source_col {
            col_mapping[*source_col].push(output_col);
        }
    }

    let matrix_indptr = matrix.indptr();
    let matrix_indptr = matrix_indptr
        .as_slice()
        .context("index_csr can only handle contiguous indptr")?;
    let mut output_indptr = Vec::with_capacity(row_indices.len() + 1);
    let mut output_indices = Vec::new();
    let mut output_data = Vec::new();
    let mut row = Vec::new();
    output_indptr.push(0);

    for source_row in row_indices.iter().copied() {
        if let Some(source_row) = source_row {
            let start = to_usize(matrix_indptr[source_row]);
            let end = to_usize(matrix_indptr[source_row + 1]);
            row.clear();

            for i in start..end {
                let source_col = matrix.indices()[i].index();
                for &output_col in &col_mapping[source_col] {
                    row.push((output_col, matrix.data()[i].clone()));
                }
            }

            // Variable orders may differ between inputs, so restore canonical
            // CSR ordering after remapping the column indices.
            row.sort_by_key(|(col, _)| *col);
            for (col, value) in row.drain(..) {
                output_indices.push(T::from_usize(col));
                output_data.push(value);
            }
        }
        output_indptr.push(output_indices.len() as u64);
    }

    Ok(CsMatI::new(
        (row_indices.len(), col_indices.len()),
        output_indptr,
        output_indices,
        output_data,
    ))
}

/// Reads one array per object with `get` and aligns its columns to `common_vars`.
fn align_vars<'a, A: AnnDataOp>(
    adatas: &'a [A],
    common_vars: &'a IndexSet<String>,
    get: impl Fn(&A) -> Result<Option<ArrayData>> + 'a,
) -> impl Iterator<Item = Result<ArrayData>> + 'a {
    adatas.iter().map(move |adata| {
        let var_names = adata.var_names()?;
        let arr = get(adata)?.context("array disappeared during concatenation")?;
        index_array(
            arr,
            &(0..adata.n_obs()?).map(Some).collect::<Vec<_>>(),
            &common_vars
                .iter()
                .map(|x| var_names.get_index(x))
                .collect::<Vec<_>>(),
        )
    })
}

/// Checks that all arrays under `key` agree on every axis but the first,
/// then returns an iterator reading them one by one.
fn concat_axis_arrays<'a, A: AxisArraysOp>(
    axis_arrays: &'a [A],
    key: &'a str,
) -> Result<impl Iterator<Item = Result<ArrayData>> + 'a> {
    let shapes: Vec<_> = axis_arrays
        .iter()
        .map(|arr| {
            arr.get(key)?
                .and_then(|elem| elem.shape())
                .with_context(|| format!("missing array for key: {key}"))
        })
        .try_collect()?;
    ensure!(
        shapes.iter().map(|s| &s.as_ref()[1..]).all_equal(),
        "dimension mismatch for key {key}: {}",
        shapes.iter().join(", ")
    );
    Ok(axis_arrays.iter().map(move |arr| {
        arr.get_item(key)?
            .with_context(|| format!("missing array for key: {key}"))
    }))
}
