"""Write the STEP file that the WebAssembly tests mesh, to the path given.

A rod in a tube, both under a lid: curved and flat contacts between solids.
"""
import sys

import cadquery as cq

assembly = cq.Assembly()
rod = cq.Workplane().circle(30).extrude(100)
assembly.add(rod, name="rod")
assembly.add(cq.Workplane().circle(50).circle(30).extrude(100), name="tube")
assembly.add(cq.Workplane().box(120, 120, 20).translate((0, 0, 110)), name="lid")
assembly.export(sys.argv[1])
