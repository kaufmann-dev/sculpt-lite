use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use glam::Vec3;
use thiserror::Error;

use crate::mesh::{CleanupReport, Mesh, MeshError, TriangleSoupBuilder};

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Error)]
pub enum StlError {
    #[error("failed to read STL `{path}`: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("failed to write STL `{path}`: {source}")]
    Write {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("invalid mesh geometry: {0}")]
    InvalidMesh(#[from] MeshError),
    #[error("`{0}` contains no usable triangles")]
    NoTriangles(PathBuf),
    #[error("cannot export more than {} triangles to binary STL", u32::MAX)]
    TooManyTriangles,
    #[error("STL export path must include a file name: `{0}`")]
    MissingFileName(PathBuf),
}

/// The 80-byte header and the triangle count that start a binary STL.
const BINARY_PREFIX_LEN: usize = 84;
const BINARY_TRIANGLE_LEN: usize = 50;

/// Reads either binary or ASCII STL, preserving every finite coordinate exactly as `f32`.
///
/// STL is triangle soup. Equal coordinates are welded, bad faces are discarded, and
/// manifold-connected faces are consistently oriented by [`TriangleSoupBuilder`].
///
/// `preview` gets the positions and triangles as soon as they are read, long before the mesh can be
/// edited.
pub fn load_stl(
    path: &Path,
    preview: impl FnOnce(&[Vec3], &[[u32; 3]]),
) -> Result<(Mesh, CleanupReport), StlError> {
    let read_error = |source| StlError::Read {
        path: path.to_path_buf(),
        source,
    };
    let file = File::open(path).map_err(read_error)?;
    let file_len = file.metadata().map_err(read_error)?.len();
    let mut reader = BufReader::new(file);
    let mut prefix = Vec::with_capacity(BINARY_PREFIX_LEN);
    reader
        .by_ref()
        .take(BINARY_PREFIX_LEN as u64)
        .read_to_end(&mut prefix)
        .map_err(read_error)?;

    let mut mesh_builder = TriangleSoupBuilder::default();
    if is_ascii(&prefix, file_len) {
        read_ascii(prefix.chain(reader), &mut mesh_builder)
    } else {
        read_binary(&prefix, reader, &mut mesh_builder)
    }
    .map_err(read_error)?;
    if !mesh_builder.triangles.is_empty() {
        preview(&mesh_builder.positions, &mesh_builder.triangles);
    }
    let (mesh, cleanup) = mesh_builder.finish()?;
    if mesh.triangles.is_empty() {
        return Err(StlError::NoTriangles(path.to_path_buf()));
    }
    Ok((mesh, cleanup))
}

fn binary_triangle_count(prefix: &[u8]) -> Option<u32> {
    let count = prefix.get(BINARY_PREFIX_LEN - 4..BINARY_PREFIX_LEN)?;
    Some(u32::from_le_bytes(count.try_into().ok()?))
}

/// Many programs also start binary files with `solid`, so the size and the bytes decide.
fn is_ascii(prefix: &[u8], file_len: u64) -> bool {
    let has_binary_size = binary_triangle_count(prefix).is_some_and(|count| {
        file_len == BINARY_PREFIX_LEN as u64 + u64::from(count) * BINARY_TRIANGLE_LEN as u64
    });
    let text = prefix.trim_ascii_start();
    !has_binary_size
        && !prefix.contains(&0)
        && text
            .get(..5)
            .is_some_and(|word| word.eq_ignore_ascii_case(b"solid"))
}

/// Reads the vertices of every solid in the file. Names and normals are not needed.
fn read_ascii(reader: impl BufRead, builder: &mut TriangleSoupBuilder) -> io::Result<()> {
    let invalid = |message: String| io::Error::new(io::ErrorKind::InvalidData, message);
    let mut corners = Vec::with_capacity(3);
    for (index, line) in reader.split(b'\n').enumerate() {
        let line = line?;
        // Names may use any encoding.
        let line = String::from_utf8_lossy(&line);
        let mut words = line.split_ascii_whitespace();
        let Some(keyword) = words.next() else {
            continue;
        };
        if keyword.eq_ignore_ascii_case("vertex") {
            let mut position = Vec3::ZERO;
            for axis in 0..3 {
                position[axis] = words
                    .next()
                    .and_then(|word| word.parse().ok())
                    .ok_or_else(|| invalid(format!("line {} is not a vertex", index + 1)))?;
            }
            corners.push(position);
        } else if keyword.eq_ignore_ascii_case("endfacet") {
            let triangle = corners.as_slice().try_into().map_err(|_| {
                invalid(format!(
                    "the facet that ends in line {} does not have three vertices",
                    index + 1
                ))
            })?;
            builder.push_triangle(triangle);
            corners.clear();
        }
    }
    if corners.is_empty() {
        Ok(())
    } else {
        Err(invalid("the file ends within a facet".to_owned()))
    }
}

fn read_binary(
    prefix: &[u8],
    mut reader: impl Read,
    builder: &mut TriangleSoupBuilder,
) -> io::Result<()> {
    let count = binary_triangle_count(prefix)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "this is not an STL file"))?;
    let mut record = [0_u8; BINARY_TRIANGLE_LEN];
    for index in 0..count {
        reader.read_exact(&mut record).map_err(|error| {
            if error.kind() == io::ErrorKind::UnexpectedEof {
                io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("the file ends after {index} of {count} triangles"),
                )
            } else {
                error
            }
        })?;
        // The normal comes before the corners and the attribute bytes after them.
        builder.push_triangle([12, 24, 36].map(|corner| {
            Vec3::from_array([0, 4, 8].map(|axis| {
                let start = corner + axis;
                f32::from_le_bytes([
                    record[start],
                    record[start + 1],
                    record[start + 2],
                    record[start + 3],
                ])
            }))
        }));
    }
    Ok(())
}

fn write_binary(writer: &mut impl Write, mesh: &Mesh) -> io::Result<()> {
    writer.write_all(&[0; BINARY_PREFIX_LEN - 4])?;
    writer.write_all(&(mesh.triangles.len() as u32).to_le_bytes())?;
    for triangle in &mesh.triangles {
        let [a, b, c] = triangle.map(|index| mesh.positions[index as usize]);
        let normal = (b - a).cross(c - a).normalize_or_zero();
        // The two attribute bytes at the end stay zero.
        let mut record = [0; BINARY_TRIANGLE_LEN];
        let values = [normal, a, b, c]
            .into_iter()
            .flat_map(|vector| vector.to_array());
        for (bytes, value) in record.chunks_exact_mut(4).zip(values) {
            bytes.copy_from_slice(&value.to_le_bytes());
        }
        writer.write_all(&record)?;
    }
    Ok(())
}

/// Atomically writes a binary STL with normals recomputed from the current face winding.
///
/// The complete file is flushed and synced to a temporary file in the destination directory,
/// then renamed over the destination. A failed export leaves an existing destination untouched.
pub fn save_stl_atomic(path: &Path, mesh: &Mesh) -> Result<(), StlError> {
    mesh.validate()?;
    if mesh.triangles.len() > u32::MAX as usize {
        return Err(StlError::TooManyTriangles);
    }
    let file_name = path
        .file_name()
        .ok_or_else(|| StlError::MissingFileName(path.to_path_buf()))?;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let (temporary_path, temporary_file) = create_temporary_file(parent, file_name, path)?;

    let result = (|| -> Result<(), io::Error> {
        let mut writer = BufWriter::new(temporary_file);
        write_binary(&mut writer, mesh)?;
        let file = writer.into_inner().map_err(|error| error.into_error())?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temporary_path, path)?;
        // The export is complete here. Some network file systems cannot sync a folder.
        #[cfg(unix)]
        if let Ok(directory) = File::open(parent) {
            let _ = directory.sync_all();
        }
        Ok(())
    })();

    if let Err(source) = result {
        let _ = fs::remove_file(&temporary_path);
        return Err(StlError::Write {
            path: path.to_path_buf(),
            source,
        });
    }
    Ok(())
}

fn create_temporary_file(
    parent: &Path,
    file_name: &std::ffi::OsStr,
    destination: &Path,
) -> Result<(PathBuf, File), StlError> {
    for _ in 0..128 {
        let sequence = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut temporary_name = OsString::from(".");
        temporary_name.push(file_name);
        temporary_name.push(format!(".{}.{}.tmp", std::process::id(), sequence));
        let temporary_path = parent.join(temporary_name);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary_path)
        {
            Ok(file) => return Ok((temporary_path, file)),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(source) => {
                return Err(StlError::Write {
                    path: destination.to_path_buf(),
                    source,
                });
            }
        }
    }
    Err(StlError::Write {
        path: destination.to_path_buf(),
        source: io::Error::new(
            io::ErrorKind::AlreadyExists,
            "could not allocate a unique temporary export file",
        ),
    })
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn imports_ascii_stl_and_preserves_coordinates_and_scale() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("skull-part.stl");
        fs::write(
            &path,
            b"solid test\n\
              facet normal 0 0 1\n\
                outer loop\n\
                  vertex -12.5 3.25 100\n\
                  vertex 7.75 3.25 100\n\
                  vertex -12.5 9.5 100\n\
                endloop\n\
              endfacet\n\
            endsolid test\n",
        )
        .unwrap();

        let (mesh, report) = load_stl(&path, |_, _| {}).unwrap();
        assert_eq!(mesh.positions.len(), 3);
        assert_eq!(mesh.triangles.len(), 1);
        assert_eq!(
            mesh.bounds(),
            Some((Vec3::new(-12.5, 3.25, 100.0), Vec3::new(7.75, 9.5, 100.0)))
        );
        assert_eq!(report.output_vertices, 3);
        assert_eq!(report.boundary_edges, 3);
        assert!(report.has_topology_warnings());
    }

    #[test]
    fn binary_round_trip_preserves_edited_vertex_coordinates() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("edited.stl");
        let mesh = Mesh::new(
            vec![
                Vec3::new(-1.25, 2.5, 3.75),
                Vec3::new(4.0, 2.5, 3.75),
                Vec3::new(-1.25, 8.0, 3.75),
            ],
            vec![[0, 1, 2]],
        )
        .unwrap();

        save_stl_atomic(&path, &mesh).unwrap();
        let bytes = fs::read(&path).unwrap();
        assert_eq!(bytes.len(), 84 + 50);
        let (loaded, report) = load_stl(&path, |_, _| {}).unwrap();
        assert_eq!(loaded.positions, mesh.positions);
        assert_eq!(loaded.triangles.len(), 1);
        assert_eq!(report.output_triangles, 1);
    }

    #[test]
    fn export_atomically_replaces_an_existing_file() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("existing.stl");
        fs::write(&path, b"old contents").unwrap();
        let mesh = Mesh::new(vec![Vec3::ZERO, Vec3::X, Vec3::Y], vec![[0, 1, 2]]).unwrap();
        save_stl_atomic(&path, &mesh).unwrap();
        assert_ne!(fs::read(&path).unwrap(), b"old contents");
        assert!(load_stl(&path, |_, _| {}).is_ok());
        assert!(fs::read_dir(directory.path()).unwrap().all(|entry| {
            !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .ends_with(".tmp")
        }));
    }

    #[test]
    fn malformed_stl_is_a_read_error() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("bad.stl");
        let mut file = File::create(&path).unwrap();
        file.write_all(b"not an stl").unwrap();
        drop(file);
        assert!(matches!(
            load_stl(&path, |_, _| {}),
            Err(StlError::Read { .. })
        ));
    }

    #[test]
    fn invalid_mesh_does_not_replace_destination() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("safe.stl");
        fs::write(&path, b"keep me").unwrap();
        let invalid = Mesh {
            positions: vec![Vec3::new(f32::NAN, 0.0, 0.0), Vec3::X, Vec3::Y],
            triangles: vec![[0, 1, 2]],
            normals: vec![Vec3::ZERO; 3],
            mask: vec![0.0; 3],
            topology: Default::default(),
        };
        assert!(matches!(
            save_stl_atomic(&path, &invalid),
            Err(StlError::InvalidMesh(MeshError::NonFiniteVertex { .. }))
        ));
        assert_eq!(fs::read(&path).unwrap(), b"keep me");
    }

    #[test]
    fn cleanup_report_display_surfaces_topology_and_cleanup() {
        let report = CleanupReport {
            output_triangles: 12,
            output_vertices: 8,
            boundary_edges: 3,
            non_manifold_edges: 1,
            removed_degenerate_faces: 2,
            ..CleanupReport::default()
        };
        let display = report.to_string();
        assert!(display.contains("12 triangles"));
        assert!(display.contains("3 boundary edges"));
        assert!(display.contains("1 non-manifold edges"));
        assert!(display.contains("2 unusable faces removed"));
    }

    const FACET: &str = "facet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\n\
                         vertex 0 1 0\nendloop\nendfacet\n";

    fn load_bytes(bytes: &[u8]) -> Result<(Mesh, CleanupReport), StlError> {
        let directory = tempdir().unwrap();
        let path = directory.path().join("input.stl");
        fs::write(&path, bytes).unwrap();
        load_stl(&path, |_, _| {})
    }

    fn binary(header: &[u8], triangles: &[[[f32; 3]; 3]]) -> Vec<u8> {
        let mut bytes = vec![b' '; 80];
        bytes[..header.len()].copy_from_slice(header);
        bytes.extend((triangles.len() as u32).to_le_bytes());
        for triangle in triangles {
            bytes.extend([0; 12]);
            bytes.extend(triangle.as_flattened().iter().flat_map(|c| c.to_le_bytes()));
            bytes.extend([0; 2]);
        }
        bytes
    }

    #[test]
    fn binary_files_whose_header_starts_with_solid_are_not_read_as_text() {
        let triangle = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let mut bytes = binary(b"solid part", &[triangle]);
        assert_eq!(load_bytes(&bytes).unwrap().0.triangles.len(), 1);
        bytes.extend(b"trailing data");
        assert_eq!(load_bytes(&bytes).unwrap().0.triangles.len(), 1);
    }

    #[test]
    fn ascii_variants_are_read_completely() {
        let second = FACET
            .replace("vertex 0", "vertex 5")
            .replace("vertex 1", "vertex 6");
        let named = format!("solid a\n{FACET}endsolid a\n");
        for (bytes, triangles) in [
            (format!("solid\n{FACET}endsolid\n").into_bytes(), 1),
            (
                format!("{named}solid b\n{second}endsolid b\n").into_bytes(),
                2,
            ),
            (named.to_uppercase().into_bytes(), 1),
            (named.replace("0 0 1", "nan nan nan").into_bytes(), 1),
            ([b"solid M\xfcller\n", FACET.as_bytes()].concat(), 1),
        ] {
            let (mesh, _) = load_bytes(&bytes).unwrap();
            assert_eq!(
                mesh.triangles.len(),
                triangles,
                "{}",
                String::from_utf8_lossy(&bytes)
            );
        }
    }

    #[test]
    fn files_without_usable_triangles_or_with_missing_data_are_rejected() {
        for bytes in [
            binary(b"", &[]),
            binary(b"", &[[[1.0; 3]; 3]]),
            b"solid empty\nendsolid empty\n".to_vec(),
        ] {
            assert!(matches!(load_bytes(&bytes), Err(StlError::NoTriangles(_))));
        }
        let complete = binary(b"", &[[[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]);
        let text = format!("solid a\n{FACET}");
        for bytes in [
            &complete[..complete.len() - 3],
            &text.as_bytes()[..text.len() - 20],
        ] {
            assert!(matches!(load_bytes(bytes), Err(StlError::Read { .. })));
        }
    }

    #[test]
    fn unusable_faces_leave_no_stray_vertices_and_signed_zeros_weld() {
        let (mesh, report) = load_bytes(&binary(
            b"",
            &[
                [[8.0, 8.0, 0.0], [9.0, 8.0, 0.0], [8.0, 9.0, 0.0]],
                [[9.0, 8.0, -0.0], [9.0, 9.0, -0.0], [8.0, 9.0, -0.0]],
                [[0.0; 3]; 3],
                [[f32::NAN; 3]; 3],
            ],
        ))
        .unwrap();
        assert_eq!(mesh.positions.len(), 4);
        assert_eq!(mesh.bounds().unwrap().0, Vec3::new(8.0, 8.0, 0.0));
        assert_eq!(report.boundary_edges, 4);
        assert_eq!(report.removed_degenerate_faces, 1);
        assert_eq!(report.removed_invalid_faces, 1);
    }
}
