use std::io::Cursor;

use hdf5_pure::{Error, File, FormatError, ReadSeekSource};
use rstest::rstest;
use test_util::allocation;
use test_util::btree::v1 as btree_v1;
use test_util::data_layout;
use test_util::dataspace;
use test_util::datatype;
use test_util::image::Image;
use test_util::object_header::Message;
use test_util::object_header::MessageType;
use test_util::widths::Widths;

const STORED: [f64; 3] = [0.5, 1.5, 2.5];
const CHUNKS: u64 = STORED.len() as u64 + 1;
const OVERLONG_SIZE: u32 = 64 << 20;

/// Returns a file whose last chunk record states a size past the end of the file, and the end
/// address that the record states.
fn overlong_last_chunk_file() -> (Vec<u8>, u64) {
    let mut image = Image::starting_with(&[0; 64]);
    let data = image.append(&STORED.map(f64::to_le_bytes).concat()) as u64;
    let key = |size: u32, offset: u64| btree_v1::chunk_key(size, 0, &[offset, 0]);
    let mut keys: Vec<_> = (0..CHUNKS - 1).map(|offset| key(8, offset)).collect();
    keys.push(key(OVERLONG_SIZE, CHUNKS - 1));
    keys.push(key(8, CHUNKS));
    let children: Vec<_> = (0..CHUNKS).map(|offset| data + 8 * offset).collect();
    let index = image.append(&btree_v1::node(
        btree_v1::NodeType::CHUNK,
        0,
        &keys,
        &children,
        Widths::EIGHT,
    ));
    let bytes = image.build_with_dataset(
        "data",
        [
            Message::new(
                MessageType::DATASPACE,
                &dataspace::v2(
                    1,
                    dataspace::Flags::NONE,
                    dataspace::Kind::SIMPLE,
                    &[CHUNKS],
                    None,
                ),
            ),
            Message::new(MessageType::DATATYPE, &datatype::f64_le()),
            Message::new(
                MessageType::DATA_LAYOUT,
                &data_layout::chunked(index as u64, &[1], 8),
            ),
        ],
    );
    (bytes, data + 8 * (CHUNKS - 1) + u64::from(OVERLONG_SIZE))
}

#[rstest]
fn a_chunk_read_does_not_allocate_a_stored_size_past_the_end_of_the_file(
    #[values(false, true)] streaming: bool,
    #[values(0, 1)] first_row: u64,
) {
    let (bytes, claimed_end) = overlong_last_chunk_file();
    let available = bytes.len() as u64;
    let file = if streaming {
        File::from_source(ReadSeekSource::new(Cursor::new(bytes)).unwrap()).unwrap()
    } else {
        File::from_bytes(bytes).unwrap()
    };
    let dataset = file.dataset("data").unwrap();
    let region = format!("overlong_chunk_streaming_{streaming}_from_row_{first_row}");

    let (refused, measured) = allocation::measure(&region, || {
        dataset.read_raw_rows(first_row, CHUNKS - first_row)
    });
    let (stored, control) = allocation::measure(&format!("{region}_control"), || {
        dataset
            .read_raw_rows(first_row, CHUNKS - 1 - first_row)
            .unwrap()
    });

    let Err(Error::Format(error)) = refused else {
        panic!("expected a format error, got {refused:?}")
    };
    assert_eq!(
        error,
        FormatError::UnexpectedSourceEof {
            expected: claimed_end,
            available,
        }
    );
    assert_eq!(
        stored,
        STORED[usize::try_from(first_row).unwrap()..]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>()
    );
    assert!(control.live_bytes >= stored.len() as u64, "{control}");
    assert!(
        measured.peak_bytes < u64::from(OVERLONG_SIZE),
        "the read allocated the stored size: {measured}"
    );
}
