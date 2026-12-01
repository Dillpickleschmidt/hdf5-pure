//! Chunk enumeration for [`Dataset::chunks`](super::Dataset::chunks) and
//! [`Dataset::iter_chunks`](super::Dataset::iter_chunks).

use std::iter::FusedIterator;
use std::sync::Arc;
use std::vec;

use crate::address::AddressContext;
use crate::chunked_read::BTreeV1Chunks;
use crate::chunked_read::ChunkDecoding;
use crate::chunked_read::ChunkInfo;
use crate::data_layout::{ChunkIndexLayout, ChunkedLayoutFlags};
use crate::error::{Error, FormatError};
use crate::layout_info::{Chunk, Filter};
use crate::source::{PhysicalSource, StoredRead};
use crate::width::OffsetWidth;

use super::FileInner;

/// The data that a [`Chunk`] reports besides the record in its chunk index.
pub(super) struct ChunkReport {
    pub(super) filters: Arc<[Filter]>,
    pub(super) flags: ChunkedLayoutFlags,
    /// The chunk dimensions of the layout, the trailing element size included.
    pub(super) chunk_dimensions: Vec<u64>,
    /// The current extent of the dataset.
    pub(super) dimensions: Vec<u64>,
    pub(super) addresses: AddressContext,
}

impl ChunkReport {
    /// Returns the [`Chunk`] that `info` describes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Format`] if the chunk address does not resolve to a physical address, and
    /// the errors of [`Chunk::new`].
    pub(super) fn chunk(&self, info: ChunkInfo) -> Result<Chunk, Error> {
        let bypassed_raw = ChunkDecoding::at_extent(
            self.flags,
            &self.chunk_dimensions,
            &self.dimensions,
            &info.offsets,
        ) == ChunkDecoding::Verbatim;
        Ok(Chunk::new(
            Arc::clone(&self.filters),
            info.offsets
                .into_iter()
                .take(self.dimensions.len())
                .collect(),
            self.addresses.resolve(info.address)?.get(),
            info.chunk_size.get(),
            info.filter_mask,
            bypassed_raw,
        )?)
    }
}

/// A walk over a chunk index that reports one [`ChunkInfo`] at a time, in the order
/// [`Dataset::chunks`](super::Dataset::chunks) reports them.
///
/// Under a version 1 B-tree index, the walk reads one node at a time and holds the chunk
/// records of the last leaf node that it read. Under any other index, [`ChunkWalk::new`] reads
/// the index whole and the walk holds every chunk record.
#[derive(Default)]
pub(super) struct ChunkWalk {
    tree: Option<BTreeV1Chunks>,
    chunks: vec::IntoIter<ChunkInfo>,
}

impl ChunkWalk {
    /// Starts a walk over `index`.
    ///
    /// Reads a version 1 B-tree as the walk advances, and calls `read_whole` for any other index.
    ///
    /// # Errors
    ///
    /// Returns the errors of `read_whole`.
    pub(super) fn new(
        index: ChunkIndexLayout,
        chunk_dimensions: &[u64],
        offsets: OffsetWidth,
        read_whole: impl FnOnce() -> Result<Vec<ChunkInfo>, FormatError>,
    ) -> Result<Self, FormatError> {
        Ok(match index {
            // A layout with no dimensions takes the other arm, where `read_whole` rejects it.
            ChunkIndexLayout::BTreeV1 {
                address: Some(root),
            } if !chunk_dimensions.is_empty() => Self {
                tree: Some(BTreeV1Chunks::new(root, chunk_dimensions.len(), offsets)),
                chunks: vec::IntoIter::default(),
            },
            _ => Self {
                tree: None,
                chunks: read_whole()?.into_iter(),
            },
        })
    }

    /// Returns the next chunk, and reads the next nodes of a version 1 B-tree through `source` only
    /// if no chunk that the walk has read is left.
    ///
    /// Returns `None` once the walk has reported every chunk. A node that fails to read gives an
    /// error and none of its chunks.
    pub(super) fn next(
        &mut self,
        source: &(impl StoredRead + ?Sized),
    ) -> Option<Result<ChunkInfo, FormatError>> {
        loop {
            if let Some(chunk) = self.chunks.next() {
                return Some(Ok(chunk));
            }
            let mut leaf = Vec::new();
            match self.tree.as_mut()?.read_node(source, &mut leaf) {
                Ok(true) => self.chunks = leaf.into_iter(),
                Ok(false) => return None,
                Err(error) => return Some(Err(error)),
            }
        }
    }
}

/// The iterator that [`Dataset::iter_chunks`](super::Dataset::iter_chunks) returns.
///
/// A call to `next` reads a node of a version 1 B-tree only when no chunk from an earlier node
/// is left. An edit can run between two calls. A call after an edit returns
/// [`Error::StaleChunkIterator`], and the iterator then ends.
pub(super) struct ChunkIter {
    pub(super) file: Arc<FileInner>,
    /// The content revision of the file before the call that created this iterator read the
    /// dataset metadata.
    pub(super) content_revision: u64,
    /// The walk over the index, or `None` once it has reported every chunk or an error.
    pub(super) walk: Option<ChunkWalk>,
    pub(super) report: ChunkReport,
}

impl Iterator for ChunkIter {
    type Item = Result<Chunk, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        let walk = self.walk.as_mut()?;
        let item = if self.file.content_revision() == self.content_revision {
            // The chunk index stores base-relative addresses, so the walk reads a view of the file
            // framed at the base.
            self.file
                .with_opened_source(|source| walk.next(&PhysicalSource::new(source).stored()))
                .map(|info| self.report.chunk(info?))
        } else {
            Some(Err(Error::StaleChunkIterator))
        };
        if !matches!(item, Some(Ok(_))) {
            self.walk = None;
        }
        item
    }
}

impl FusedIterator for ChunkIter {}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use test_util::btree::v1 as btree_v1;
    use test_util::image::Image;
    use test_util::widths::Widths;

    use super::*;
    use crate::address::{StoredAddress, StoredAddressExt};
    use crate::chunked_read::StoredChunkSize;
    use crate::placed_source::PlacedSource;

    /// Returns a version 1 B-tree and its chunks in key order.
    ///
    /// The root at 0x100 points at the leaf at 0x200 and at `second`. The image holds a second
    /// leaf at 0x300.
    fn two_leaf_chunk_tree(second: u64) -> (Vec<u8>, Vec<ChunkInfo>) {
        let chunks: Vec<_> = (0..3)
            .map(|index| ChunkInfo {
                chunk_size: StoredChunkSize::btree_v1(4),
                filter_mask: 0,
                offsets: vec![index, 0],
                address: StoredAddress::new(0x1000 + 4 * index),
            })
            .collect();
        let key = |offset: u64| btree_v1::chunk_key(4, 0, &[offset, 0]);
        let node = |level: u8, keys: &[Vec<u8>], children: &[u64]| {
            btree_v1::node(
                btree_v1::NodeType::CHUNK,
                level,
                keys,
                children,
                Widths::EIGHT,
            )
        };
        let mut image = Image::new();
        image.place(0x100, &node(1, &[key(0), key(2), key(3)], &[0x200, second]));
        image.place(
            0x200,
            &node(0, &[key(0), key(1), key(2)], &[0x1000, 0x1004]),
        );
        image.place(0x300, &node(0, &[key(2), key(3)], &[0x1008]));
        (image.build(), chunks)
    }

    /// Starts a walk over the version 1 B-tree at 0x100, whose whole read gives an error.
    fn version_1_b_tree_walk(chunk_dimensions: &[u64]) -> Result<ChunkWalk, FormatError> {
        ChunkWalk::new(
            ChunkIndexLayout::BTreeV1 {
                address: Some(StoredAddress::new(0x100)),
            },
            chunk_dimensions,
            OffsetWidth::Eight,
            || Err(FormatError::ChunkedReadError("read whole".into())),
        )
    }

    #[test]
    fn a_chunk_walk_reads_a_version_1_b_tree_one_node_at_a_time() {
        let (bytes, chunks) = two_leaf_chunk_tree(0x300);
        let source = PlacedSource::new(0, bytes);
        let mut walk = version_1_b_tree_walk(&[1, 4]).unwrap();
        let mut nodes_read = Vec::new();
        for chunk in &chunks {
            assert_eq!(walk.next(&source.framed()).unwrap().unwrap(), *chunk);
            nodes_read.push(
                source
                    .reads
                    .take()
                    .into_iter()
                    .step_by(2)
                    .map(|(address, _)| address)
                    .collect::<Vec<_>>(),
            );
        }
        assert!(walk.next(&source.framed()).is_none());
        assert_eq!(nodes_read, [vec![0x100, 0x200], vec![], vec![0x300]]);
        assert_eq!(source.reads.take(), []);
    }

    #[rstest]
    #[case::wrong_node_type(0x300, FormatError::InvalidBTreeNodeType(0))]
    #[case::repeated_node(0x200, FormatError::InvalidBTreeSignature)]
    fn a_chunk_walk_reports_a_damaged_node_after_the_chunks_before_it(
        #[case] second: u64,
        #[case] expected: FormatError,
    ) {
        let (mut bytes, chunks) = two_leaf_chunk_tree(second);
        // The node type of the leaf at 0x300, which only the walk of the first case reaches.
        bytes[0x304] = 0;
        let source = PlacedSource::new(0, bytes);
        let mut walk = version_1_b_tree_walk(&[1, 4]).unwrap();
        assert_eq!(walk.next(&source.framed()).unwrap().unwrap(), chunks[0]);
        assert_eq!(walk.next(&source.framed()).unwrap().unwrap(), chunks[1]);
        assert_eq!(walk.next(&source.framed()).unwrap().unwrap_err(), expected);
    }

    #[test]
    fn a_chunk_walk_reads_a_version_1_b_tree_layout_with_no_dimensions_whole() {
        assert_eq!(
            version_1_b_tree_walk(&[]).err().unwrap(),
            FormatError::ChunkedReadError("read whole".into())
        );
    }
}
