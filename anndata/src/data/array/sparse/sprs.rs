use std::collections::HashMap;
use std::ops::Range;

use anyhow::{Context, bail};
use itertools::Itertools;
use ndarray::Ix1;
use num::ToPrimitive;
use rayon::prelude::*;
use sprs::{CompressedStorage, CsMatI, SpIndex};

use crate::data::utils::to_usize;
use crate::{
    HasShape, Readable, ReadableArray, Selectable, Writable, WritableArray,
    backend::{
        AttributeOp, Backend, BackendData, DataType, DatasetOp, GroupOp, get_default_write_config,
    },
    data::{
        DynArray, Element, MetaData, SelectInfo, SelectInfoBounds, SelectInfoElem,
        SelectInfoElemBounds, Shape, Stackable,
    },
};

pub(super) fn read_indices<
    B: Backend,
    D: DatasetOp<B>,
    T: BackendData + SpIndex + num::FromPrimitive,
>(
    dataset: &D,
) -> anyhow::Result<Vec<T>> {
    read_indices_slice(dataset, SelectInfo::full_slice(1).as_ref())
}

/// Read an integer dataset as `T`, casting if it is stored with another integer type.
pub(super) fn read_indices_slice<
    B: Backend,
    D: DatasetOp<B>,
    T: BackendData + SpIndex + num::FromPrimitive,
    S: AsRef<SelectInfoElem>,
>(
    dataset: &D,
    selection: &[S],
) -> anyhow::Result<Vec<T>> {
    if dataset.dtype()? == T::DTYPE {
        return Ok(dataset
            .read_array_slice::<T, _, Ix1>(selection)?
            .into_raw_vec_and_offset()
            .0);
    }
    macro_rules! fun {
        (F32, $arr:expr) => {
            bail!("Unsupported index type")
        };
        (F64, $arr:expr) => {
            bail!("Unsupported index type")
        };
        (Bool, $arr:expr) => {
            bail!("Unsupported index type")
        };
        (String, $arr:expr) => {
            bail!("Unsupported index type")
        };
        ($variant:ident, $arr:expr) => {
            $arr.into_iter()
                .map(|x| T::from_i128(x.into()).context("index out of range"))
                .collect()
        };
    }
    crate::macros::dyn_map!(dataset.read_dyn_array_slice(selection)?, DynArray, fun)
}

fn try_new_checked_parallel<N, T: SpIndex>(
    storage: CompressedStorage,
    shape: (usize, usize),
    indptr: Vec<u64>,
    indices: Vec<T>,
    data: Vec<N>,
) -> anyhow::Result<CsMatI<N, T, u64>> {
    let (inner, outer) = match storage {
        CompressedStorage::CSR => (shape.1, shape.0),
        CompressedStorage::CSC => (shape.0, shape.1),
    };

    if data.len() != indices.len() {
        bail!("data and indices have different sizes");
    }
    let expected_indptr_len = outer
        .checked_add(1)
        .ok_or_else(|| anyhow::anyhow!("sparse matrix outer dimension is too large"))?;
    if indptr.len() != expected_indptr_len {
        bail!("indptr length does not match sparse matrix shape");
    }
    if T::try_from_usize(inner).is_none() {
        bail!("index type is not large enough for this matrix");
    }

    let max_indptr = u64::try_from(usize::MAX / 2).unwrap_or(u64::MAX);
    if indptr.is_empty() || indptr.iter().any(|&x| x > max_indptr) {
        bail!("indptr contains values out of range for this platform");
    }
    if !indptr.windows(2).all(|x| x[0] <= x[1]) {
        bail!("indptr values are not sorted");
    }

    // Like scipy: `read_select` treats indptr values as absolute positions in data.
    if indptr[0] != 0 {
        bail!("indptr must start at 0");
    }
    let nnz = indptr[indptr.len() - 1];
    if to_usize(nnz) != indices.len() {
        bail!("indices length and indptr nnz do not match");
    }

    indptr.par_windows(2).try_for_each(|range| {
        let (start, end) = (to_usize(range[0]), to_usize(range[1]));
        let mut prev = None;
        for &idx in &indices[start..end] {
            let idx_usize = idx
                .try_index()
                .ok_or_else(|| anyhow::anyhow!("index value out of range"))?;
            if idx_usize >= inner {
                bail!("index value is larger than sparse matrix inner dimension");
            }
            if let Some(prev) = prev
                && idx <= prev
            {
                bail!("sparse matrix indices are not sorted");
            }
            prev = Some(idx);
        }
        Ok(())
    })?;

    // SAFETY: all invariants checked above mirror sprs' compressed structure
    // validation: matching data/index lengths, valid indptr length and monotonicity,
    // representable indices, in-bounds strictly sorted inner indices per outer slice.
    Ok(unsafe { CsMatI::new_unchecked(storage, shape, indptr, indices, data) })
}

impl<N, T: SpIndex> HasShape for CsMatI<N, T, u64> {
    fn shape(&self) -> Shape {
        let rows = self.rows();
        let cols = self.cols();
        vec![rows, cols].into()
    }
}

impl<N: BackendData, T: BackendData + SpIndex> Element for CsMatI<N, T, u64> {
    fn data_type(&self) -> crate::backend::DataType {
        let (dtype, index_dtype) = (N::DTYPE, T::DTYPE);
        if self.is_csr() {
            DataType::CsrMatrix { dtype, index_dtype }
        } else {
            DataType::CscMatrix { dtype, index_dtype }
        }
    }

    fn metadata(&self) -> crate::data::MetaData {
        let mut metadata = HashMap::new();

        metadata.insert("shape".to_string(), HasShape::shape(self).into());
        let mtx_type = if self.is_csc() {
            "csc_matrix"
        } else {
            "csr_matrix"
        };
        MetaData::new(mtx_type, "0.1.0", Some(metadata))
    }
}

/// Upper bound on the dense minor-axis lookup table, in entries. Caps the
/// transient allocation at 16 MiB; wider minor axes fall back to hashing.
const MAX_DENSE_MINOR_LOOKUP: usize = 1 << 22;

/// Sentinel marking a minor index that is not part of the selection.
const NOT_SELECTED: u32 = u32::MAX;

/// Maps an original minor-axis index onto its position(s) in the selection.
enum MinorLookup {
    /// Dense table indexed directly by the original minor index. Only built for
    /// duplicate-free selections, so each source index yields at most one
    /// output position and no inner container is needed.
    Dense(Vec<u32>),
    /// Fallback for selections that repeat an index, and for minor axes too
    /// wide to justify a dense table.
    Sparse(HashMap<usize, smallvec::SmallVec<[usize; 1]>>),
}

impl MinorLookup {
    /// Builds the lookup, preferring the dense table when it is both bounded in
    /// size and small enough to be amortised over the nonzeros being scanned.
    fn build(bounds: &SelectInfoElemBounds, minor_dim: usize, nnz_scanned: usize) -> Self {
        let sel_len = bounds.len();
        let dense_is_worthwhile = minor_dim <= MAX_DENSE_MINOR_LOOKUP
            && sel_len < NOT_SELECTED as usize
            && minor_dim <= 4 * nnz_scanned.max(sel_len).max(1024);

        if dense_is_worthwhile {
            let mut table = vec![NOT_SELECTED; minor_dim];
            let mut duplicated = false;
            for (pos, idx) in bounds.iter().enumerate() {
                if table[idx] != NOT_SELECTED {
                    duplicated = true;
                    break;
                }
                #[allow(clippy::cast_possible_truncation, reason = "sel_len < NOT_SELECTED")]
                {
                    table[idx] = pos as u32;
                }
            }
            if !duplicated {
                return Self::Dense(table);
            }
        }

        let mut map: HashMap<usize, smallvec::SmallVec<[usize; 1]>> = HashMap::new();
        for (pos, idx) in bounds.iter().enumerate() {
            map.entry(idx).or_default().push(pos);
        }
        Self::Sparse(map)
    }
}

/// Estimates how many nonzeros a minor-axis selection will keep, assuming they
/// are spread evenly across the axis.
///
/// Used only to size the output buffers: without it they grow from empty and
/// pay a reallocation and copy at every doubling. The estimate is deliberately
/// capped at `nnz_scanned` — the true upper bound for a duplicate-free
/// selection — so a skewed matrix cannot inflate the allocation.
fn estimate_output_nnz(nnz_scanned: usize, sel_len: usize, minor_dim: usize) -> usize {
    if minor_dim == 0 || sel_len == 0 {
        return 0;
    }
    let expected = (nnz_scanned as u128 * sel_len as u128 / minor_dim as u128) as usize;
    // An eighth of headroom absorbs mild non-uniformity without a second grow.
    expected
        .saturating_add(expected / 8)
        .saturating_add(64)
        .min(nnz_scanned)
}

/// Releases estimate-driven over-allocation once the true size is known.
///
/// [`estimate_output_nnz`] assumes an even spread; a skewed matrix can leave a
/// selection result holding materially more memory than it uses, and these
/// buffers are handed straight to the caller. Only shrinks when the slack is
/// both proportionally and absolutely large, so the common well-estimated case
/// does not pay for a reallocation.
fn shrink_if_slack<T>(vec: &mut Vec<T>) {
    const MIN_SLACK_BYTES: usize = 1 << 20;
    let slack = vec.capacity() - vec.len();
    if slack > vec.len() / 4 && slack * size_of::<T>() > MIN_SLACK_BYTES {
        vec.shrink_to_fit();
    }
}

/// Debug-only structural check on the arrays produced by [`select_compressed`].
///
/// The release path constructs the matrix without validation because selection
/// preserves the invariants of a well-formed input; this keeps the test suite
/// honest about that claim without paying for it in release builds.
#[cfg(debug_assertions)]
fn assert_valid_compressed<T: SpIndex + ToPrimitive>(
    indptr: &[u64],
    indices: &[T],
    n_major: usize,
    minor_dim: usize,
) {
    assert_eq!(
        indptr.len(),
        n_major + 1,
        "indptr length must be n_major + 1"
    );
    assert_eq!(indptr[0], 0, "indptr must start at 0");
    assert_eq!(
        to_usize(*indptr.last().expect("indptr length was checked")),
        indices.len(),
        "indptr must end at nnz"
    );
    for slot in 0..n_major {
        let (start, end) = (to_usize(indptr[slot]), to_usize(indptr[slot + 1]));
        assert!(start <= end, "indptr must be non-decreasing");
        let mut prev: Option<usize> = None;
        for idx in &indices[start..end] {
            let idx = idx.to_usize().expect("validated indices fit into usize");
            assert!(idx < minor_dim, "minor index out of bounds");
            if let Some(p) = prev {
                assert!(p < idx, "minor indices must be strictly increasing");
            }
            prev = Some(idx);
        }
    }
}

/// Source nonzero ranges of the selected major slots, in output order.
fn slot_ranges<'a>(
    indptr: &'a [u64],
    major_bounds: &'a SelectInfoElemBounds,
) -> impl Iterator<Item = Range<usize>> + 'a {
    (0..major_bounds.len()).map(move |i| {
        let slot = major_bounds.index(i);
        to_usize(indptr[slot])..to_usize(indptr[slot + 1])
    })
}

/// Builds the output arrays, calling `emit` once per selected slot to append
/// that slot's entries; `capacity` sizes the index and data buffers.
fn build_compressed<T, N>(
    indptr: &[u64],
    major_bounds: &SelectInfoElemBounds,
    capacity: usize,
    mut emit: impl FnMut(Range<usize>, &mut Vec<T>, &mut Vec<N>),
) -> (Vec<u64>, Vec<T>, Vec<N>) {
    let mut new_indptr = Vec::with_capacity(major_bounds.len() + 1);
    new_indptr.push(0u64);
    let mut new_indices = Vec::with_capacity(capacity);
    let mut new_data = Vec::with_capacity(capacity);
    for range in slot_ranges(indptr, major_bounds) {
        emit(range, &mut new_indices, &mut new_data);
        new_indptr.push(new_indices.len() as u64);
    }
    shrink_if_slack(&mut new_indices);
    shrink_if_slack(&mut new_data);
    (new_indptr, new_indices, new_data)
}

/// Selects along the minor axis through a lookup from an original minor
/// index to its output position(s).
///
/// Generic over `positions` so each [`MinorLookup`] variant gets its own
/// monomorphised loop. A monotonic selection (`sorted`) emits already-sorted
/// runs; otherwise each slot is gathered into a workspace and sorted.
fn select_by_lookup<N, T, I>(
    indptr: &[u64],
    indices: &[T],
    data: &[N],
    major_bounds: &SelectInfoElemBounds,
    capacity: usize,
    sorted: bool,
    positions: impl Fn(usize) -> I,
) -> (Vec<u64>, Vec<T>, Vec<N>)
where
    N: Clone,
    T: SpIndex,
    I: IntoIterator<Item = usize>,
{
    let mut workspace: Vec<(usize, N)> = Vec::new();
    build_compressed(
        indptr,
        major_bounds,
        capacity,
        |range, new_indices, new_data| {
            if sorted {
                for j in range {
                    for pos in positions(indices[j].index()) {
                        new_indices.push(SpIndex::from_usize(pos));
                        new_data.push(data[j].clone());
                    }
                }
            } else {
                workspace.clear();
                for j in range {
                    workspace.extend(
                        positions(indices[j].index())
                            .into_iter()
                            .map(|pos| (pos, data[j].clone())),
                    );
                }
                workspace.sort_unstable_by_key(|x| x.0);
                for (pos, val) in workspace.drain(..) {
                    new_indices.push(SpIndex::from_usize(pos));
                    new_data.push(val);
                }
            }
        },
    )
}

/// Selects along the major (outer) and minor (inner) axes of a compressed
/// matrix, returning the raw arrays for the result.
///
/// Shared by the CSR and CSC branches of [`Selectable`]: the two differ only in
/// which of rows/columns plays the major role. Output slots keep their source
/// ordering, so a structurally valid input yields a structurally valid result.
///
/// `minor_sorted` says whether minor indices are sorted within each slot.
/// Non-canonical matrices pass `false`, which skips the binary-search path.
pub(super) fn select_compressed<N, T>(
    indptr: &[u64],
    indices: &[T],
    data: &[N],
    minor_dim: usize,
    major_bounds: &SelectInfoElemBounds,
    minor_bounds: &SelectInfoElemBounds,
    minor_sorted: bool,
) -> (Vec<u64>, Vec<T>, Vec<N>)
where
    N: Clone,
    T: SpIndex,
{
    // Exact nonzero count across the selected slots. Doubles as the allocation
    // size for whole-slot selections and as the amortisation budget for the
    // dense lookup table.
    let nnz_scanned: usize = slot_ranges(indptr, major_bounds).map(|r| r.len()).sum();

    // Whole slots: copy each selected run verbatim.
    if minor_bounds.is_full(minor_dim) {
        return build_compressed(
            indptr,
            major_bounds,
            nnz_scanned,
            |range, new_indices, new_data| {
                new_indices.extend_from_slice(&indices[range.clone()]);
                new_data.extend_from_slice(&data[range]);
            },
        );
    }

    // Contiguous ascending range: the minor indices within a slot are sorted, so
    // binary search bounds the run instead of testing every nonzero.
    if let SelectInfoElemBounds::Slice(range) = minor_bounds
        && range.step == 1
        && minor_sorted
    {
        let (lo, hi) = (range.start, range.end);
        let estimate = estimate_output_nnz(nnz_scanned, hi.saturating_sub(lo), minor_dim);
        return build_compressed(
            indptr,
            major_bounds,
            estimate,
            |slot, new_indices, new_data| {
                let run = &indices[slot.clone()];
                let from = slot.start + run.partition_point(|x| x.index() < lo);
                let to = slot.start + run.partition_point(|x| x.index() < hi);
                new_indices.extend(
                    indices[from..to]
                        .iter()
                        .map(|x| -> T { SpIndex::from_usize(x.index() - lo) }),
                );
                new_data.extend_from_slice(&data[from..to]);
            },
        );
    }

    let estimate = estimate_output_nnz(nnz_scanned, minor_bounds.len(), minor_dim);
    let sorted = minor_bounds.is_monotonic();
    match MinorLookup::build(minor_bounds, minor_dim, nnz_scanned) {
        // Duplicate-free, so at most one output per source nonzero.
        MinorLookup::Dense(table) => select_by_lookup(
            indptr,
            indices,
            data,
            major_bounds,
            estimate,
            sorted,
            |idx| {
                let pos = table[idx];
                (pos != NOT_SELECTED).then_some(pos as usize)
            },
        ),
        MinorLookup::Sparse(map) => select_by_lookup(
            indptr,
            indices,
            data,
            major_bounds,
            estimate,
            sorted,
            |idx| map.get(&idx).into_iter().flatten().copied(),
        ),
    }
}

impl<N: BackendData, T: BackendData + SpIndex + ToPrimitive + num::Integer + num::FromPrimitive>
    Selectable for CsMatI<N, T, u64>
{
    fn select(&self, info: &SelectInfoBounds) -> Self {
        let rows = self.rows();
        let cols = self.cols();
        let (row_bounds, col_bounds) = (&info.as_ref()[0], &info.as_ref()[1]);
        let indptr = self.indptr();
        let indptr = indptr.to_proper();
        let shape = (row_bounds.len(), col_bounds.len());

        // The major axis is rows for CSR and columns for CSC; the selection
        // logic is otherwise identical.
        let (storage, minor_dim, major_bounds, minor_bounds) = if self.is_csr() {
            (CompressedStorage::CSR, cols, row_bounds, col_bounds)
        } else {
            (CompressedStorage::CSC, rows, col_bounds, row_bounds)
        };

        let (new_indptr, new_indices, new_data) = select_compressed(
            &indptr,
            self.indices(),
            self.data(),
            minor_dim,
            major_bounds,
            minor_bounds,
            true,
        );

        #[cfg(debug_assertions)]
        assert_valid_compressed(
            &new_indptr,
            &new_indices,
            major_bounds.len(),
            minor_bounds.len(),
        );

        // SAFETY: `self` is a well-formed compressed matrix, and selection
        // preserves that: slots keep their ascending minor order (restored by
        // sorting when the selection is not monotonic), distinct selection
        // positions map to distinct output indices, and every emitted index is
        // a selection position and so below `minor_bounds.len()`. Checked in
        // debug builds by `assert_valid_compressed` above.
        unsafe { CsMatI::new_unchecked(storage, shape, new_indptr, new_indices, new_data) }
    }
}

impl<N: BackendData + std::fmt::Debug, T: BackendData + SpIndex + num::Integer + num::FromPrimitive>
    Stackable for CsMatI<N, T, u64>
{
    fn vstack<I: Iterator<Item = Self>>(iter: I) -> anyhow::Result<Self> {
        let mut iter = iter.peekable();
        let first = iter.peek().ok_or(anyhow::anyhow!("Empty iterator"))?;
        let is_csr = first.is_csr();
        let cols = first.cols();

        if !is_csr {
            bail!("vstack is only implemented for CSR matrices");
        }

        let mut new_rows = 0;
        let mut new_indptr = Vec::new();
        let mut new_indices = Vec::new();
        let mut new_data = Vec::new();
        let mut current_nnz: u64 = 0;
        new_indptr.push(0);

        for m in iter {
            if !m.is_csr() {
                bail!("Cannot vstack matrices with different layouts (CSR vs CSC)");
            }
            if m.cols() != cols {
                bail!("Cannot vstack matrices with different number of columns");
            }
            new_rows += m.rows();

            let indptr = m.indptr();
            let indptr_slice = indptr
                .as_slice()
                .context("vstack can only handle contiguous indptr")?;
            new_indptr.reserve(indptr_slice.len().saturating_sub(1));
            new_indices.reserve(m.nnz());
            new_data.reserve(m.nnz());
            for &p in &indptr_slice[1..] {
                new_indptr.push(current_nnz + p);
            }
            current_nnz += m.nnz() as u64;
            new_indices.extend_from_slice(m.indices());
            new_data.extend_from_slice(m.data());
        }

        Ok(CsMatI::new(
            (new_rows, cols),
            new_indptr,
            new_indices,
            new_data,
        ))
    }
}

impl<N: BackendData, T: BackendData + SpIndex> Writable for CsMatI<N, T, u64> {
    fn write<B: crate::Backend, G: crate::backend::GroupOp<B>>(
        &self,
        location: &G,
        name: &str,
    ) -> anyhow::Result<crate::backend::DataContainer<B>> {
        let mut group = location.new_group(name)?;

        self.metadata().save(&mut group)?;
        group.new_array_dataset("data", self.data().into(), get_default_write_config())?;

        write_indptr_indices::<B, _>(
            &group,
            self.indptr()
                .as_slice()
                .context("can only write contiguous indptr")?,
            self.indices(),
            self.rows().max(self.cols()),
        )?;
        Ok(crate::backend::DataContainer::Group(group))
    }
}

/// Write `indptr` and `indices` with one dtype, narrowed like scipy's `get_index_dtype`:
/// `i32` if the largest dimension and `nnz` fit in it, `i64` otherwise.
pub(super) fn write_indptr_indices<B: Backend, I: BackendData + SpIndex>(
    group: &B::Group,
    indptr: &[u64],
    indices: &[I],
    max_dim: usize,
) -> anyhow::Result<()> {
    let fits = |n: usize| i32::try_from(n).is_ok();
    let nnz = indptr.last().map_or(0, |&n| n.index());
    if fits(max_dim) && fits(nnz) {
        write_as::<B, _, i32>(group, "indptr", indptr)?;
        write_as::<B, _, i32>(group, "indices", indices)
    } else {
        write_as::<B, _, i64>(group, "indptr", indptr)?;
        write_as::<B, _, i64>(group, "indices", indices)
    }
}

/// Write `data` as `J`, without a copy if it already is. The caller checks that it fits.
fn write_as<B: Backend, I: BackendData + SpIndex, J: BackendData + num::FromPrimitive>(
    group: &B::Group,
    name: &str,
    data: &[I],
) -> anyhow::Result<()> {
    let config = get_default_write_config();
    if I::DTYPE == J::DTYPE {
        group.new_array_dataset(name, data.into(), config)?;
        return Ok(());
    }
    // Convert one storage block (a Zarr shard) at a time, so only a block is ever copied.
    let config = config.for_shape(&[data.len()]);
    let dataset = group.new_empty_dataset::<J>(name, &data.len().into(), config)?;
    let block = dataset
        .write_block_shape()
        .map_or(data.len(), |b| b[0])
        .max(1);
    for (i, chunk) in data.chunks(block).enumerate() {
        let start = i * block;
        let chunk: Vec<J> = chunk
            .iter()
            .map(|x| J::from_usize(x.index()).context("index does not fit into the narrowed dtype"))
            .try_collect()?;
        let selection = [SelectInfoElem::from(start..start + chunk.len())];
        dataset.write_array_slice(ndarray::Array1::from(chunk).into(), &selection)?;
    }
    Ok(())
}

impl<N: BackendData, T: BackendData + SpIndex + num::FromPrimitive> Readable for CsMatI<N, T, u64> {
    fn read<B: crate::Backend>(container: &crate::backend::DataContainer<B>) -> anyhow::Result<Self>
    where
        Self: Sized,
    {
        let group = container.as_group()?;
        let encoding: String = group.get_attr("encoding-type")?;
        let is_csr = match encoding.as_str() {
            "csr_matrix" => true,
            "csc_matrix" => false,
            _ => bail!("Cannot read CSMatI from container of type {encoding}"),
        };

        let shape: Vec<u64> = group.get_attr("shape")?;
        if shape.len() != 2 {
            bail!("sparse matrix shape must have length 2");
        }
        let data_ds = group.open_dataset("data")?;
        let indptr_ds = group.open_dataset("indptr")?;
        let indices_ds = group.open_dataset("indices")?;

        let (data, (indptr, indices)) = rayon::join(
            || {
                data_ds
                    .read_array::<N, Ix1>()
                    .map(|x| x.into_raw_vec_and_offset().0)
            },
            || {
                rayon::join(
                    || read_indices::<B, _, u64>(&indptr_ds),
                    || read_indices::<B, _, T>(&indices_ds),
                )
            },
        );

        let storage = if is_csr {
            CompressedStorage::CSR
        } else {
            CompressedStorage::CSC
        };
        try_new_checked_parallel(
            storage,
            (to_usize(shape[0]), to_usize(shape[1])),
            indptr?,
            indices?,
            data?,
        )
    }
}

impl<N: BackendData, T: BackendData + SpIndex + ToPrimitive + num::Integer + num::FromPrimitive>
    ReadableArray for CsMatI<N, T, u64>
{
    fn get_shape<B: crate::Backend>(
        container: &crate::backend::DataContainer<B>,
    ) -> anyhow::Result<Shape> {
        Ok(container
            .as_group()?
            .get_attr::<Vec<usize>>("shape")?
            .into_iter()
            .collect())
    }

    fn read_select<B, S>(
        container: &crate::backend::DataContainer<B>,
        info: &[S],
    ) -> anyhow::Result<Self>
    where
        B: crate::Backend,
        S: AsRef<crate::data::SelectInfoElem>,
        Self: Sized,
    {
        let data_type = container.encoding_type()?;
        let (DataType::CsrMatrix { .. } | DataType::CscMatrix { .. }) = data_type else {
            bail!("Cannot read sparse matrix from group.")
        };

        let selection = [
            info.first()
                .map_or_else(SelectInfoElem::full, |x| x.as_ref().clone()),
            info.get(1)
                .map_or_else(SelectInfoElem::full, |x| x.as_ref().clone()),
        ];

        if selection.iter().all(SelectInfoElem::is_full) {
            return Self::read(container);
        }

        let shape = Self::get_shape(container)?;
        let major_axis = if let DataType::CsrMatrix { .. } = data_type {
            0
        } else {
            1
        };
        let minor_axis = 1 - major_axis;
        let major_bounds = SelectInfoElemBounds::new(&selection[major_axis], shape[major_axis])?;
        let (major_len, runs) = contiguous_runs(&major_bounds);
        let minor_len = shape[minor_axis];

        let res = if runs.is_empty() {
            if major_axis == 0 {
                CsMatI::try_new((0, minor_len), vec![0], Vec::new(), Vec::new())
                    .map_err(|(_, _, _, e)| anyhow::anyhow!("Cannot read csr matrix {e}"))?
            } else {
                CsMatI::try_new_csc((minor_len, 0), vec![0], Vec::new(), Vec::new())
                    .map_err(|(_, _, _, e)| anyhow::anyhow!("Cannot read csc matrix {e}"))?
            }
        } else {
            type SparseRun<N, T> = (Vec<u64>, Vec<T>, Vec<N>);

            let group = container.as_group()?;
            let indptr_ds = group.open_dataset("indptr")?;
            let data_ds = group.open_dataset("data")?;
            let indices_ds = group.open_dataset("indices")?;

            let run_results: Vec<anyhow::Result<SparseRun<N, T>>> = runs
                .par_iter()
                .map(|&(start, end)| {
                    let indptr = read_indices_slice::<B, _, u64, _>(
                        &indptr_ds,
                        &[SelectInfoElem::from(start..end + 1)],
                    )?;
                    let nnz_start = to_usize(indptr[0]);
                    let nnz_end = to_usize(*indptr.last().context("empty indptr")?);
                    let nnz_slice = [SelectInfoElem::from(nnz_start..nnz_end)];
                    let (data, indices) = rayon::join(
                        || {
                            data_ds
                                .read_array_slice::<N, _, Ix1>(&nnz_slice)
                                .map(|x| x.into_raw_vec_and_offset().0)
                        },
                        || read_indices_slice::<B, _, T, _>(&indices_ds, &nnz_slice),
                    );
                    Ok((indptr, indices?, data?))
                })
                .collect();
            let run_parts: Vec<(Vec<u64>, Vec<T>, Vec<N>)> =
                run_results.into_iter().collect::<anyhow::Result<_>>()?;

            let total_nnz: usize = run_parts.iter().map(|(_, indices, _)| indices.len()).sum();
            let mut new_indptr = Vec::with_capacity(major_len + 1);
            let mut new_indices = Vec::with_capacity(total_nnz);
            let mut new_data = Vec::with_capacity(total_nnz);
            let mut current_nnz = 0_u64;
            new_indptr.push(0);

            for (indptr, indices, data) in run_parts {
                let base = indptr[0];
                for offset in &indptr[1..] {
                    new_indptr.push(current_nnz + offset - base);
                }
                current_nnz += indptr.last().copied().unwrap_or(base) - base;
                new_indices.extend(indices);
                new_data.extend(data);
            }

            if major_axis == 0 {
                CsMatI::try_new((major_len, minor_len), new_indptr, new_indices, new_data)
                    .map_err(|(_, _, _, e)| anyhow::anyhow!("Cannot read csr matrix {e}"))?
            } else {
                CsMatI::try_new_csc((minor_len, major_len), new_indptr, new_indices, new_data)
                    .map_err(|(_, _, _, e)| anyhow::anyhow!("Cannot read csc matrix {e}"))?
            }
        };

        if selection[minor_axis].is_full() {
            Ok(res)
        } else {
            let mut minor_only = [SelectInfoElem::full(), SelectInfoElem::full()];
            minor_only[minor_axis] = selection[minor_axis].clone();
            res.try_select(&minor_only)
        }
    }
}

fn contiguous_runs(bounds: &SelectInfoElemBounds<'_>) -> (usize, Vec<(usize, usize)>) {
    if let SelectInfoElemBounds::Slice(slice) = bounds
        && slice.step == 1
    {
        let len = slice.end - slice.start;
        let runs = if len == 0 {
            Vec::new()
        } else {
            vec![(slice.start, slice.end)]
        };
        return (len, runs);
    }

    let mut indices = bounds.iter();
    let len = indices.len();
    let Some(mut start) = indices.next() else {
        return (0, Vec::new());
    };
    let mut prev = start;
    let mut runs = Vec::new();
    for idx in indices {
        if idx == prev + 1 {
            prev = idx;
        } else {
            runs.push((start, prev + 1));
            start = idx;
            prev = idx;
        }
    }
    runs.push((start, prev + 1));
    (len, runs)
}

impl<N: BackendData, T: BackendData + SpIndex> WritableArray for &CsMatI<N, T, u64> {}
impl<N: BackendData, T: BackendData + SpIndex> WritableArray for CsMatI<N, T, u64> {}

impl<N: BackendData, T: BackendData + SpIndex> crate::data::data_traits::Indexable
    for CsMatI<N, T, u64>
{
    fn get(&self, index: &[usize]) -> Option<crate::data::DynScalar> {
        self.get(index[0], index[1]).map(BackendData::as_dyn)
    }
}

impl<N: BackendData + ToPrimitive, T: BackendData + SpIndex>
    crate::data::data_traits::ArrayArithmetic for CsMatI<N, T, u64>
{
    fn sum(&self) -> f64 {
        self.data()
            .iter()
            .map(|x| x.to_f64().expect("primitive numbers always convert to f64"))
            .sum()
    }

    fn sum_axis(&self, axis: usize) -> anyhow::Result<ndarray::ArrayD<f64>> {
        if axis > 1 {
            bail!("Axis {axis} out of bounds for 2D matrix");
        }
        // summing over the inner axis gives one value per outer lane, and vice versa
        let by_outer = (axis == 1) == self.is_csr();
        let mut sums = vec![0.0; if axis == 0 { self.cols() } else { self.rows() }];
        for (i, lane) in self.outer_iterator().enumerate() {
            for (j, val) in lane.iter() {
                sums[if by_outer { i } else { j }] += val
                    .to_f64()
                    .expect("primitive numbers always convert to f64");
            }
        }
        Ok(ndarray::Array1::from_vec(sums).into_dyn())
    }

    fn min(&self) -> f64 {
        self.data()
            .iter()
            .map(|x| x.to_f64().expect("primitive numbers always convert to f64"))
            .fold(f64::INFINITY, f64::min)
    }

    fn max(&self) -> f64 {
        self.data()
            .iter()
            .map(|x| x.to_f64().expect("primitive numbers always convert to f64"))
            .fold(f64::NEG_INFINITY, f64::max)
    }
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss, reason = "arbitrary test data")]
mod sparse_tests {
    use super::*;
    use crate::data::CsrNonCanonical;
    use sprs::{CsMatI, TriMatI};

    #[test]
    fn test_vstack() {
        let m1: CsMatI<f64, u32, u64> =
            CsMatI::new((2, 3), vec![0, 1, 2], vec![0, 1], vec![1.0, 2.0]);
        let m2: CsMatI<f64, u32, u64> = CsMatI::new((1, 3), vec![0, 1], vec![2], vec![3.0]);

        let stacked = CsMatI::vstack(vec![m1.clone(), m2.clone()].into_iter()).unwrap();
        assert_eq!(stacked.rows(), 3);
        assert_eq!(stacked.cols(), 3);
        assert_eq!(stacked.nnz(), 3);
        assert_eq!(stacked.indptr().as_slice().unwrap(), &[0, 1, 2, 3]);
        assert_eq!(stacked.indices(), &[0, 1, 2]);
        assert_eq!(stacked.data(), &[1.0, 2.0, 3.0]);

        // Verify values
        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(stacked.get(i, j), m1.get(i, j));
            }
        }
        for j in 0..3 {
            assert_eq!(stacked.get(2, j), m2.get(0, j));
        }
    }

    /// Deterministic test matrix with a mix of dense and empty rows.
    fn sample_csr(rows: usize, cols: usize) -> CsMatI<f64, i32, u64> {
        let mut indptr = vec![0u64];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for r in 0..rows {
            // Row 3 is deliberately empty; the rest use a shifting stride.
            if r % 4 != 3 {
                let mut row: Vec<usize> = (0..cols).filter(|c| (c + r) % 3 == 0).collect();
                row.sort_unstable();
                for c in row {
                    indices.push(i32::try_from(c).unwrap());
                    data.push((r * cols + c) as f64 + 0.5);
                }
            }
            indptr.push(indices.len() as u64);
        }
        CsMatI::new((rows, cols), indptr, indices, data)
    }

    /// Reference selection via a dense materialisation of the matrix.
    fn dense_select(m: &CsMatI<f64, i32, u64>, rows: &[usize], cols: &[usize]) -> Vec<Vec<f64>> {
        rows.iter()
            .map(|&r| {
                cols.iter()
                    .map(|&c| m.get(r, c).copied().unwrap_or(0.0))
                    .collect()
            })
            .collect()
    }

    fn assert_matches_dense(
        selected: &CsMatI<f64, i32, u64>,
        expected: &[Vec<f64>],
        n_cols: usize,
    ) {
        assert_eq!(selected.rows(), expected.len());
        assert_eq!(selected.cols(), n_cols);
        for (r, row) in expected.iter().enumerate() {
            for (c, &want) in row.iter().enumerate() {
                let got = selected.get(r, c).copied().unwrap_or(0.0);
                assert_eq!(got, want, "mismatch at ({r}, {c})");
            }
        }
    }

    /// Exercises every branch of `select_compressed` against a dense reference:
    /// full minor axis, contiguous range, monotonic gather, reversed
    /// (non-monotonic) gather, and a selection repeating an index.
    /// Also runs each case on a non-canonical copy whose rows are unsorted.
    #[test]
    fn test_select_matches_dense_reference() {
        let m = sample_csr(12, 9);
        let rows: Vec<usize> = vec![0, 1, 3, 5, 8, 11];

        let idx = |cols: Vec<usize>| (SelectInfoElem::Index(cols.clone()), cols);
        let cases: Vec<(&str, (SelectInfoElem, Vec<usize>))> = vec![
            ("full minor axis", idx((0..9).collect())),
            ("full slice", (SelectInfoElem::full(), (0..9).collect())),
            ("contiguous range", idx((2..7).collect())),
            (
                "contiguous slice",
                (SelectInfoElem::from(2..7), (2..7).collect()),
            ),
            ("monotonic gather", idx(vec![0, 2, 5, 8])),
            ("reversed", idx(vec![8, 5, 2, 0])),
            ("duplicated", idx(vec![1, 1, 4, 4, 4])),
            ("single column", idx(vec![6])),
            ("empty", idx(vec![])),
        ];

        // Reverse each row so minor indices are unsorted within their slot.
        let (indptr, mut indices, mut data) = m.clone().into_raw_storage();
        for w in indptr.windows(2) {
            let slot = to_usize(w[0])..to_usize(w[1]);
            indices[slot.clone()].reverse();
            data[slot].reverse();
        }
        let nc = CsrNonCanonical::from_csr_data(12, 9, indptr, indices, data).unwrap();

        for (label, (sel, cols)) in cases {
            let info = [SelectInfoElem::Index(rows.clone()), sel];
            let expected = dense_select(&m, &rows, &cols);

            let selected = m.try_select(&info).unwrap();
            assert_eq!(selected.cols(), cols.len(), "{label}: column count");
            assert_matches_dense(&selected, &expected, cols.len());

            let selected = TriMatI::from(&nc.try_select(&info).unwrap()).to_csr::<u64>();
            assert_matches_dense(&selected, &expected, cols.len());
        }
    }

    /// A contiguous minor-axis slice takes the binary-search path; confirm it
    /// agrees with the equivalent explicit index list.
    #[test]
    fn test_select_contiguous_slice_matches_index_list() {
        let m = sample_csr(10, 12);
        let rows: Vec<usize> = vec![0, 2, 4, 6];
        let by_slice = m
            .try_select(&[
                SelectInfoElem::Index(rows.clone()),
                SelectInfoElem::from(3..9),
            ])
            .unwrap();
        let by_index = m
            .try_select(&[
                SelectInfoElem::Index(rows),
                SelectInfoElem::Index((3..9).collect()),
            ])
            .unwrap();
        assert_eq!(by_slice.indptr().as_slice(), by_index.indptr().as_slice());
        assert_eq!(by_slice.indices(), by_index.indices());
        assert_eq!(by_slice.data(), by_index.data());
    }

    /// CSC selection goes through the same routine with the axes swapped.
    #[test]
    fn test_select_csc_matches_csr() {
        let csr = sample_csr(10, 8);
        let csc = csr.to_other_storage();
        assert!(csc.is_csc());

        let rows: Vec<usize> = vec![1, 2, 6, 9];
        let cols: Vec<usize> = vec![5, 1, 7];
        let info = [
            SelectInfoElem::Index(rows.clone()),
            SelectInfoElem::Index(cols.clone()),
        ];

        let from_csr = csr.try_select(&info).unwrap();
        let from_csc = csc.try_select(&info).unwrap();
        assert!(from_csc.is_csc());
        assert_eq!(from_csc.shape(), from_csr.shape());

        let expected = dense_select(&csr, &rows, &cols);
        assert_matches_dense(&from_csr, &expected, cols.len());
        for (r, row) in expected.iter().enumerate() {
            for (c, &want) in row.iter().enumerate() {
                assert_eq!(from_csc.get(r, c).copied().unwrap_or(0.0), want);
            }
        }
    }

    /// The dense lookup is skipped when the minor axis dwarfs the work; the
    /// hashing fallback must produce identical output.
    #[test]
    fn test_select_wide_minor_axis_uses_fallback() {
        // 2 rows, a very wide minor axis, and only a handful of nonzeros, so
        // `MinorLookup::build` rejects the dense table.
        let cols = 50_000_000usize;
        let indptr = vec![0u64, 2, 3];
        let indices: Vec<i64> = vec![10, 40_000_000, 25_000_000];
        let data = vec![1.0f64, 2.0, 3.0];
        let m: CsMatI<f64, i64, u64> = CsMatI::new((2, cols), indptr, indices, data);

        let selected = m
            .try_select(&[
                SelectInfoElem::full(),
                SelectInfoElem::Index(vec![25_000_000, 10, 40_000_000]),
            ])
            .unwrap();
        assert_eq!(selected.shape(), (2, 3));
        assert_eq!(selected.get(0, 1).copied().unwrap_or(0.0), 1.0);
        assert_eq!(selected.get(0, 2).copied().unwrap_or(0.0), 2.0);
        assert_eq!(selected.get(1, 0).copied().unwrap_or(0.0), 3.0);

        // Non-canonical selection must not allocate per minor index either
        // (e.g. a genome-wide base matrix with ~3e9 columns).
        let cols = 1usize << 40;
        let nc = CsrNonCanonical::from_csr_data(
            2,
            cols,
            vec![0, 3, 4],
            vec![1i64 << 39, 10, 10, 25_000_000],
            vec![1.0f64, 2.0, 3.0, 4.0],
        )
        .unwrap();
        let full = nc.try_select(&[SelectInfoElem::Index(vec![1, 0]), SelectInfoElem::full()]);
        let (indptr, indices, data) = full.unwrap().disassemble();
        assert_eq!(indptr, [0, 1, 4]);
        assert_eq!(indices, [25_000_000, 1 << 39, 10, 10]);
        assert_eq!(data, [4.0, 1.0, 2.0, 3.0]);

        let gathered = nc
            .try_select(&[
                SelectInfoElem::full(),
                SelectInfoElem::Index(vec![10, 1 << 39]),
            ])
            .unwrap();
        let gathered = TriMatI::from(&gathered).to_csr::<u64>();
        assert_eq!(gathered.shape(), (2, 2));
        assert_eq!(gathered.nnz(), 2);
        assert_eq!(gathered.get(0, 0).copied(), Some(5.0)); // duplicates summed
        assert_eq!(gathered.get(0, 1).copied(), Some(1.0));
    }
}
