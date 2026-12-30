"""Tets in solids with freeform faces.

The two faces on an edge have to be given the same points on it. A spline's
rim used to be split on its own chords, face by face, so the points of a cap
and of the side it closes differed: the surface had a slit all round and the
tets could not fill it.
"""

import cadquery as cq
import numpy as np
import pytest

from transport_mesher.cad import SolidConfig, mesh_assembly


def _loft():
    return cq.Workplane().circle(5).workplane(offset=10).ellipse(8, 4).loft()


def _spline_revolved():
    return (cq.Workplane().moveTo(4, 0)
            .spline([(8, 5), (5, 10), (7, 15)], includeCurrent=True)
            .lineTo(0, 15).lineTo(0, 0).close().revolve(300, (0, 0, 0), (0, 1, 0)))


def _splined_prism_with_hole():
    return (cq.Workplane().spline([(6, 0), (0, 4), (-6, 0), (0, -4)], periodic=True)
            .close().extrude(5).faces(">Z").workplane().hole(3))


@pytest.mark.parametrize("target", [0.8, 1.5])
@pytest.mark.parametrize("shape", [_loft, _spline_revolved, _splined_prism_with_hole])
def test_freeform_solid_fills(shape, target):
    solid = shape()
    result = mesh_assembly(
        cq.Assembly().add(solid, name="solid"),
        solid_config=[SolidConfig("solid", target_edge_length=target)],
        check=False)

    corners = np.array(result["vertices"])[
        np.concatenate(list(result["triangles_by_solid_by_face"][1].values()))]
    enclosed = np.linalg.det(corners).sum() / 6
    assert enclosed == pytest.approx(solid.val().Volume(), rel=1e-3)

    tets = result["tet_data"][1]
    p = np.array(tets["vertices"])[np.array(tets["tetrahedra"])]
    volumes = np.linalg.det(p[:, 1:] - p[:, :1]) / 6
    assert volumes.min() > 0
    assert volumes.sum() == pytest.approx(enclosed, rel=1e-9)
