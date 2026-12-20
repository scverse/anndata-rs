use crate::data::utils::to_csr_data;
use crate::data::utils::to_usize;
use crate::data::{DynIndSparseMatrix, DynSparseMatrix};
use crate::{AnnDataOp, ArrayData, data::array::DataFrameIndex};

use anyhow::{Result, ensure};
use flate2::read::MultiGzDecoder;
use itertools::Itertools;
use sprs::{CsMatI, TriMatI};
use std::path::Path;
use std::{error::Error, fmt, io};
use std::{
    fs::File,
    io::{BufRead, BufReader},
};

pub struct MMReader {
    reader: Box<dyn BufRead>,
    obs_names: Option<DataFrameIndex>,
    var_names: Option<DataFrameIndex>,
    sorted: bool,
}

impl MMReader {
    /// Open a Matrix Market file for reading (gzip is detected automatically).
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be opened.
    pub fn from_path<P: AsRef<Path>>(path: P) -> Result<Self> {
        Ok(Self {
            reader: open_file(path)?,
            obs_names: None,
            var_names: None,
            sorted: false,
        })
    }

    /// Read observation names from the first tab-separated column of the file at `path`.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read.
    pub fn obs_names<P: AsRef<Path>>(mut self, path: P) -> Result<Self> {
        self.obs_names = Some(read_names(path)?);
        Ok(self)
    }

    /// Read variable names from the first tab-separated column of the file at `path`.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read.
    pub fn var_names<P: AsRef<Path>>(mut self, path: P) -> Result<Self> {
        self.var_names = Some(read_names(path)?);
        Ok(self)
    }

    #[must_use]
    pub fn is_sorted(mut self) -> Self {
        self.sorted = true;
        self
    }

    /// Read the matrix and write it to `output`.
    ///
    /// # Errors
    ///
    /// Returns an error if the Matrix Market data is malformed or unsupported, or writing to `output` fails.
    pub fn finish<O: AnnDataOp>(mut self, output: &O) -> Result<()> {
        if self.sorted {
            let (sym_mode, data_type) = read_header(&mut self.reader)?;
            // Streaming can't add mirrored entries to rows that were already written.
            ensure!(
                sym_mode == SymmetryMode::General && data_type != DataType::Complex,
                "sorted MatrixMarket reading only supports general real, integer or pattern matrices"
            );
            let pattern = data_type == DataType::Pattern;
            let (rows, cols, n_entries) = read_mm_size(&mut self.reader)?;
            let mut entries =
                read_mm_entries::<_, f64>(&mut self.reader, n_entries, pattern).peekable();
            // One (possibly empty) row per row index, so that empty rows are kept.
            let row_iter = (0..rows).map(move |r| {
                // errors are taken too, so `try_collect` returns them
                let row = entries
                    .peeking_take_while(|e| e.as_ref().map_or(true, |&(i, ..)| i == r))
                    .map(|e| e.and_then(|(_, j, v)| Ok((i64::try_from(j)?, v))))
                    .try_collect()?;
                if let Some(Ok((i, ..))) = entries.peek() {
                    ensure!(
                        (r + 1..rows).contains(i),
                        "MatrixMarket row {} is out of order or out of range",
                        i + 1
                    );
                }
                Ok(row)
            });
            let chunks = row_iter.chunks(2000);
            let mats = chunks.into_iter().map(|rows| {
                let rows: Vec<_> = rows.try_collect()?;
                let (r, c, indptr, indices, data) = to_csr_data(rows, cols);
                let cs = CsMatI::try_new((r, c), indptr, indices, data).map_err(|(.., e)| e)?;
                anyhow::Ok(DynIndSparseMatrix::from(DynSparseMatrix::from(cs)))
            });
            // the writer gets an iterator that stops at the first error, which is then returned
            itertools::process_results(mats, |mats| output.set_x_from_iter(mats))??;
        } else {
            output.set_x(read_matrix_market_from_bufread(&mut self.reader)?)?;
        }
        if let Some(obs_names) = self.obs_names {
            output.set_obs_names(obs_names)?;
        }
        if let Some(var_names) = self.var_names {
            output.set_var_names(var_names)?;
        }
        Ok(())
    }
}

/// Reads the first tab-separated column of each line.
fn read_names<P: AsRef<Path>>(path: P) -> Result<DataFrameIndex> {
    Ok(open_file(path)?
        .lines()
        .map_ok(|mut line| {
            line.truncate(line.find('\t').unwrap_or(line.len()));
            line
        })
        .try_collect()?)
}

fn open_file<P: AsRef<Path>>(file: P) -> Result<Box<dyn BufRead>> {
    fn is_gzipped<P: AsRef<Path>>(file: P) -> Result<bool> {
        Ok(MultiGzDecoder::new(File::open(file)?).header().is_some())
    }

    let reader: Box<dyn BufRead> = if is_gzipped(&file)? {
        Box::new(BufReader::new(MultiGzDecoder::new(File::open(file)?)))
    } else {
        Box::new(BufReader::new(File::open(file)?))
    };
    Ok(reader)
}

/*
// TODO: fix dataframe index
pub fn import_csv<P>(
    &self,
    path: P,
    has_header: bool,
    index_column: Option<usize>,
    delimiter: u8,
) -> Result<()>
where
    P: Into<PathBuf>,
{
    let mut df = polars::prelude::CsvReader::from_path(path)?
        .has_header(has_header)
        .with_delimiter(delimiter)
        .finish()?;
    let mut colnames = df.get_column_names_owned();
    if let Some(idx_col) = index_column {
        let series = df.drop_in_place(&colnames.remove(idx_col))?;
        self.set_obs(Some(DataFrame::new(vec![series])?))?;
    }
    if has_header {
        self.set_var(Some(DataFrame::new(vec![Series::new("Index", colnames)])?))?;
    }
    let data: Box<dyn MatrixData> = Box::new(
        df.to_ndarray::<polars::datatypes::Float64Type>()?
            .into_dyn(),
    );
    self.set_x(Some(data))?;
    Ok(())
}
*/

#[derive(Debug)]
pub(crate) enum IoError {
    Io(io::Error),
    BadMatrixMarketFile,
    UnsupportedMatrixMarketFormat,
}

use self::IoError::{BadMatrixMarketFile, UnsupportedMatrixMarketFormat};

impl fmt::Display for IoError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match *self {
            Self::Io(ref err) => err.fmt(f),
            Self::BadMatrixMarketFile | Self::UnsupportedMatrixMarketFormat => {
                write!(f, "Bad matrix market file.")
            }
        }
    }
}

impl Error for IoError {}

impl From<io::Error> for IoError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

#[derive(Debug, PartialEq)]
pub(crate) enum DataType {
    Integer,
    Real,
    Complex,
    /// No values stored: every listed entry is 1.
    Pattern,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum SymmetryMode {
    General,
    Hermitian,
    Symmetric,
    SkewSymmetric,
}

/// Reads the size line after the header: `(rows, cols, number of entries)`.
fn read_mm_size<R: io::BufRead>(reader: &mut R) -> Result<(usize, usize, usize)> {
    // MatrixMarket format specifies lines of at most 1024 chars
    let mut line = String::with_capacity(1024);

    // The header is followed by any number of comment or empty lines, skip
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            anyhow::bail!(BadMatrixMarketFile);
        }
        if !line.starts_with('%') && line.split_whitespace().next().is_some() {
            break;
        }
    }
    // read shape and number of entries
    // this is a line like:
    // rows cols entries
    // with arbitrary amounts of whitespace
    let mut infos = line
        .split_whitespace()
        .filter_map(|s| s.parse::<usize>().ok());
    let rows = infos.next().ok_or(BadMatrixMarketFile)?;
    let cols = infos.next().ok_or(BadMatrixMarketFile)?;
    let entries = infos.next().ok_or(BadMatrixMarketFile)?;
    if infos.next().is_some() {
        anyhow::bail!(BadMatrixMarketFile);
    }
    Ok((rows, cols, entries))
}

/// Lazily reads `entries` entries as 0-based `(row, col, value)`.
fn read_mm_entries<R, T>(
    reader: &mut R,
    entries: usize,
    pattern: bool,
) -> impl Iterator<Item = Result<(usize, usize, T)>> + '_
where
    R: io::BufRead,
    T: Copy + std::str::FromStr + num::One,
{
    let mut line = String::with_capacity(1024);
    // one non-zero entry per non-empty line
    std::iter::repeat_with(move || {
        // skip empty lines (no comment line should appear)
        'empty_lines: loop {
            line.clear();
            let len = reader.read_line(&mut line)?;
            // check for an all whitespace line
            if len != 0 && line.split_whitespace().next().is_none() {
                continue 'empty_lines;
            }
            break;
        }
        // Non-zero entries are lines of the form:
        // row col value
        // if the data type is integer of real, and
        // row col real imag
        // if the data type is complex.
        // Again, this is with arbitrary amounts of whitespace
        let mut entry = line.split_whitespace();
        let row = entry
            .next()
            .ok_or(BadMatrixMarketFile)
            .and_then(|s| s.parse::<usize>().or(Err(BadMatrixMarketFile)))?;
        let col = entry
            .next()
            .ok_or(BadMatrixMarketFile)
            .and_then(|s| s.parse::<usize>().or(Err(BadMatrixMarketFile)))?;
        // MatrixMarket indices are 1-based
        let row = row.checked_sub(1).ok_or(BadMatrixMarketFile)?;
        let col = col.checked_sub(1).ok_or(BadMatrixMarketFile)?;
        let val: T = parse_value(&mut entry, pattern)?;

        if entry.next().is_some() {
            anyhow::bail!(BadMatrixMarketFile);
        }
        Ok((row, col, val))
    })
    .take(entries)
}

fn read_matrix_market_from_bufread<R>(reader: &mut R) -> Result<ArrayData, IoError>
where
    R: io::BufRead,
{
    let (sym_mode, data_type) = read_header(reader)?;
    if data_type == DataType::Complex {
        // we currently don't support complex
        return Err(UnsupportedMatrixMarketFormat);
    }
    if sym_mode == SymmetryMode::Hermitian {
        // support for Hermitian requires complex support
        return Err(UnsupportedMatrixMarketFormat);
    }
    match data_type {
        DataType::Integer => Ok(read_mtx_body::<i64, _>(reader, sym_mode, false)?
            .to_csr::<u64>()
            .into()),
        DataType::Real => Ok(read_mtx_body::<f64, _>(reader, sym_mode, false)?
            .to_csr::<u64>()
            .into()),
        DataType::Pattern => Ok(read_mtx_body::<f64, _>(reader, sym_mode, true)?
            .to_csr::<u64>()
            .into()),
        DataType::Complex => unreachable!(),
    }
}

/// Parse an entry's value, or 1 for pattern matrices, which store none.
fn parse_value<'a, T: std::str::FromStr + num::One>(
    entry: &mut impl Iterator<Item = &'a str>,
    pattern: bool,
) -> Result<T, IoError> {
    if pattern {
        return Ok(T::one());
    }
    entry
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or(BadMatrixMarketFile)
}

fn read_mtx_body<T, R>(
    reader: &mut R,
    sym_mode: SymmetryMode,
    pattern: bool,
) -> Result<TriMatI<T, i64>, IoError>
where
    R: io::BufRead,
    T: Copy + std::str::FromStr + num::One + std::ops::Neg<Output = T>,
{
    // MatrixMarket format specifies lines of at most 1024 chars
    let mut line = String::with_capacity(1024);

    // The header is followed by any number of comment or empty lines, skip
    'header: loop {
        line.clear();
        let len = reader.read_line(&mut line)?;
        if len == 0 || line.starts_with('%') {
            continue 'header;
        }
        break;
    }
    // read shape and number of entries
    // this is a line like:
    // rows cols entries
    // with arbitrary amounts of whitespace
    let (rows, cols, entries) = {
        let mut infos = line
            .split_whitespace()
            .filter_map(|s| s.parse::<u64>().ok());
        let rows = infos.next().ok_or(BadMatrixMarketFile)?;
        let cols = infos.next().ok_or(BadMatrixMarketFile)?;
        let entries = infos.next().ok_or(BadMatrixMarketFile)?;
        if infos.next().is_some() {
            return Err(BadMatrixMarketFile);
        }
        (rows, cols, entries)
    };
    let nnz_max = if sym_mode == SymmetryMode::General {
        to_usize(entries)
    } else {
        2 * to_usize(entries)
    };
    let mut row_inds = Vec::with_capacity(nnz_max);
    let mut col_inds = Vec::with_capacity(nnz_max);
    let mut data = Vec::with_capacity(nnz_max);
    // one non-zero entry per non-empty line
    for _ in 0..entries {
        // skip empty lines (no comment line should appear)
        'empty_lines: loop {
            line.clear();
            let len = reader.read_line(&mut line)?;
            // check for an all whitespace line
            if len != 0 && line.split_whitespace().next().is_none() {
                continue 'empty_lines;
            }
            break;
        }
        // Non-zero entries are lines of the form:
        // row col value
        // if the data type is integer of real, and
        // row col real imag
        // if the data type is complex.
        // Again, this is with arbitrary amounts of whitespace
        let mut entry = line.split_whitespace();
        let row = entry
            .next()
            .ok_or(BadMatrixMarketFile)
            .and_then(|s| s.parse::<u64>().or(Err(BadMatrixMarketFile)))?;
        let col = entry
            .next()
            .ok_or(BadMatrixMarketFile)
            .and_then(|s| s.parse::<u64>().or(Err(BadMatrixMarketFile)))?;
        // MatrixMarket indices are 1-based
        let row = row.checked_sub(1).ok_or(BadMatrixMarketFile)?;
        let col = col.checked_sub(1).ok_or(BadMatrixMarketFile)?;
        // `TriMatI::from_triplets` panics on out-of-bounds indices
        if row >= rows || col >= cols {
            return Err(BadMatrixMarketFile);
        }
        let (row, col) = (row.cast_signed(), col.cast_signed());
        let val: T = parse_value(&mut entry, pattern)?;
        row_inds.push(row);
        col_inds.push(col);
        data.push(val);
        if sym_mode != SymmetryMode::General && row != col {
            row_inds.push(col);
            col_inds.push(row);
            data.push(match sym_mode {
                SymmetryMode::Symmetric => val,
                SymmetryMode::SkewSymmetric => -val,
                SymmetryMode::General | SymmetryMode::Hermitian => unreachable!(),
            });
        }
        if sym_mode == SymmetryMode::SkewSymmetric && row == col {
            return Err(BadMatrixMarketFile);
        }
        if entry.next().is_some() {
            return Err(BadMatrixMarketFile);
        }
    }

    Ok(TriMatI::from_triplets(
        (to_usize(rows), to_usize(cols)),
        row_inds,
        col_inds,
        data,
    ))
}

fn read_header<R>(reader: &mut R) -> Result<(SymmetryMode, DataType), IoError>
where
    R: io::BufRead,
{
    // MatrixMarket format specifies lines of at most 1024 chars
    let mut line = String::with_capacity(1024);

    // Parse the header line, all tags are case insensitive.
    reader.read_line(&mut line)?;
    let header = line.to_lowercase();
    parse_header(&header)
}

fn parse_header(header: &str) -> Result<(SymmetryMode, DataType), IoError> {
    let [banner, "matrix", "coordinate", field, symmetry] =
        header.split_whitespace().collect::<Vec<_>>()[..]
    else {
        return Err(BadMatrixMarketFile);
    };
    if banner != "%%matrixmarket" {
        return Err(BadMatrixMarketFile);
    }
    let data_type = match field {
        "real" | "double" => DataType::Real,
        "integer" => DataType::Integer,
        "complex" => DataType::Complex,
        "pattern" => DataType::Pattern,
        _ => return Err(BadMatrixMarketFile),
    };
    let sym_mode = match symmetry {
        "general" => SymmetryMode::General,
        "symmetric" => SymmetryMode::Symmetric,
        "skew-symmetric" => SymmetryMode::SkewSymmetric,
        "hermitian" => SymmetryMode::Hermitian,
        _ => return Err(BadMatrixMarketFile),
    };
    // The spec only allows general or symmetric pattern matrices.
    if data_type == DataType::Pattern
        && !matches!(sym_mode, SymmetryMode::General | SymmetryMode::Symmetric)
    {
        return Err(BadMatrixMarketFile);
    }
    Ok((sym_mode, data_type))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_f64(mtx: &str) -> CsMatI<f64, i64, u64> {
        read_matrix_market_from_bufread(&mut mtx.as_bytes())
            .expect("Could not read file")
            .try_into()
            .expect("Could not convert into f64 CS matrix")
    }

    #[test]
    fn read_unsorted_mtx() {
        // unsorted entries, mirrored for symmetric, all 1 for pattern (which has no value column)
        let body = "3 3 3\n3 1 2\n1 1 1\n2 2 3\n";
        let pattern_body = "3 3 3\n3 1\n1 1\n2 2\n";
        for (header, body, data) in [
            ("real symmetric", body, vec![1.0, 2.0, 3.0, 2.0]),
            ("double symmetric", body, vec![1.0, 2.0, 3.0, 2.0]),
            ("pattern symmetric", pattern_body, vec![1.0; 4]),
        ] {
            let mtx = format!("%%MatrixMarket matrix coordinate {header}\n{body}");
            let expected = TriMatI::from_triplets((3, 3), vec![0, 0, 1, 2], vec![0, 2, 1, 0], data);
            assert_eq!(read_f64(&mtx), expected.to_csr(), "{header}");
        }

        let skew = "%%MatrixMarket matrix coordinate real skew-symmetric\n2 2 1\n2 1 5.0\n";
        let expected = TriMatI::from_triplets((2, 2), vec![1, 0], vec![0, 1], vec![5.0, -5.0]);
        assert_eq!(read_f64(skew), expected.to_csr());

        for bad in [
            // out of bounds
            "%%MatrixMarket matrix coordinate real general\n2 2 1\n3 1 1.0\n",
            // the spec forbids skew-symmetric pattern matrices
            "%%MatrixMarket matrix coordinate pattern skew-symmetric\n2 2 1\n2 1\n",
        ] {
            assert!(matches!(
                read_matrix_market_from_bufread(&mut bad.as_bytes()),
                Err(BadMatrixMarketFile)
            ));
        }
    }
}
