use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};

use transport_mesher::volume::{VolumeInput, mesh_volume};

/// Unit cube: 8 vertices, 12 triangles.
fn unit_cube() -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
    let verts = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let tris = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    (verts, tris)
}

/// Icosphere-like triangulated sphere with controllable resolution.
fn uv_sphere(n_lat: usize, n_lon: usize) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
    let mut verts = Vec::new();
    let mut tris = Vec::new();

    // Top pole
    verts.push([0.0, 0.0, 1.0]);

    for i in 1..n_lat {
        let phi = std::f64::consts::PI * i as f64 / n_lat as f64;
        for j in 0..n_lon {
            let theta = 2.0 * std::f64::consts::PI * j as f64 / n_lon as f64;
            verts.push([phi.sin() * theta.cos(), phi.sin() * theta.sin(), phi.cos()]);
        }
    }

    // Bottom pole
    let bottom = verts.len();
    verts.push([0.0, 0.0, -1.0]);

    // Top cap
    for j in 0..n_lon {
        let j_next = (j + 1) % n_lon;
        tris.push([0, 1 + j, 1 + j_next]);
    }

    // Middle bands
    for i in 0..(n_lat - 2) {
        for j in 0..n_lon {
            let j_next = (j + 1) % n_lon;
            let curr = 1 + i * n_lon + j;
            let next = 1 + i * n_lon + j_next;
            let below = 1 + (i + 1) * n_lon + j;
            let below_next = 1 + (i + 1) * n_lon + j_next;
            tris.push([curr, below, next]);
            tris.push([next, below, below_next]);
        }
    }

    // Bottom cap
    let last_ring_start = 1 + (n_lat - 2) * n_lon;
    for j in 0..n_lon {
        let j_next = (j + 1) % n_lon;
        tris.push([last_ring_start + j, bottom, last_ring_start + j_next]);
    }

    (verts, tris)
}

fn bench_volume_mesh(c: &mut Criterion) {
    let mut group = c.benchmark_group("volume_mesh");
    group.sample_size(10);

    // Small cube: edge_length=0.5 -> ~few hundred tets
    {
        let (verts, tris) = unit_cube();
        let scale = 5.0;
        let verts: Vec<[f64; 3]> = verts
            .iter()
            .map(|v| [v[0] * scale, v[1] * scale, v[2] * scale])
            .collect();
        let input = VolumeInput {
            boundary_vertices: verts,
            boundary_triangles: tris,
            target_edge_length: 1.5,
        };
        group.bench_with_input(BenchmarkId::new("cube_5x5x5_h1.5", ""), &input, |b, inp| {
            b.iter(|| mesh_volume(inp).unwrap());
        });
    }

    // Medium cube: edge_length=1.0 on 10x10x10 -> ~thousands of tets
    {
        let (verts, tris) = unit_cube();
        let scale = 10.0;
        let verts: Vec<[f64; 3]> = verts
            .iter()
            .map(|v| [v[0] * scale, v[1] * scale, v[2] * scale])
            .collect();
        let input = VolumeInput {
            boundary_vertices: verts,
            boundary_triangles: tris,
            target_edge_length: 1.0,
        };
        group.bench_with_input(
            BenchmarkId::new("cube_10x10x10_h1.0", ""),
            &input,
            |b, inp| {
                b.iter(|| mesh_volume(inp).unwrap());
            },
        );
    }

    // Sphere: curved boundary, more boundary tris
    {
        let (verts, tris) = uv_sphere(16, 32);
        let scale = 5.0;
        let verts: Vec<[f64; 3]> = verts
            .iter()
            .map(|v| [v[0] * scale, v[1] * scale, v[2] * scale])
            .collect();
        let input = VolumeInput {
            boundary_vertices: verts,
            boundary_triangles: tris,
            target_edge_length: 1.0,
        };
        group.bench_with_input(BenchmarkId::new("sphere_r5_h1.0", ""), &input, |b, inp| {
            b.iter(|| mesh_volume(inp).unwrap());
        });
    }

    // Large cube: stress test
    {
        let (verts, tris) = unit_cube();
        let scale = 10.0;
        let verts: Vec<[f64; 3]> = verts
            .iter()
            .map(|v| [v[0] * scale, v[1] * scale, v[2] * scale])
            .collect();
        let input = VolumeInput {
            boundary_vertices: verts,
            boundary_triangles: tris,
            target_edge_length: 0.5,
        };
        group.bench_with_input(
            BenchmarkId::new("cube_10x10x10_h0.5", ""),
            &input,
            |b, inp| {
                b.iter(|| mesh_volume(inp).unwrap());
            },
        );
    }

    group.finish();
}

criterion_group!(benches, bench_volume_mesh);
criterion_main!(benches);
