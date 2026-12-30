//! The frame of [`MeshMode::Steiner`](super::MeshMode::Steiner): a plane where
//! each cell of a grid is a unit square.

/// Where `x` falls among `lines`, counted in cells: `k` on the k-th line,
/// in proportion between two, and beyond the first or the last line in
/// units of the cell next to it.
fn to_cell(lines: &[f64], x: f64) -> f64 {
    let i = lines.partition_point(|&l| l <= x).clamp(1, lines.len() - 1) - 1;
    i as f64 + (x - lines[i]) / (lines[i + 1] - lines[i])
}

/// The parameter `c` cells along `lines`: the inverse of [`to_cell`].
fn from_cell(lines: &[f64], c: f64) -> f64 {
    let i = (c.floor().max(0.0) as usize).min(lines.len() - 2);
    lines[i] + (c - i as f64) * (lines[i + 1] - lines[i])
}

/// `p`, a point in the face's parameters, in cells of the grid at `lines`.
pub(crate) fn to_cells(lines: &[Vec<f64>; 2], p: [f64; 2]) -> [f64; 2] {
    [to_cell(&lines[0], p[0]), to_cell(&lines[1], p[1])]
}

/// `p`, a point in cells of the grid at `lines`, in the face's parameters.
pub(crate) fn from_cells(lines: &[Vec<f64>; 2], p: [f64; 2]) -> [f64; 2] {
    [from_cell(&lines[0], p[0]), from_cell(&lines[1], p[1])]
}
