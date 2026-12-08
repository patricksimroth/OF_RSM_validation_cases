from .base import Approach, ApproachError
from .blockMesh import BlockMeshApproach
from .gmshHex import GmshHexApproach
from .gmshHexHN import GmshHexHNApproach
from .gmshTri import GmshTriApproach
from .gmshTriHN import GmshTriHNApproach
from .snappy import SnappyApproach
from .snappy45 import Snappy45Approach
from .snappyHN import Snappy45HNApproach, SnappyHNApproach

REGISTRY = {
    approach.name: approach
    for approach in (
        BlockMeshApproach(),
        SnappyApproach(),
        Snappy45Approach(),
        GmshTriApproach(),
        GmshHexApproach(),
        SnappyHNApproach(),
        Snappy45HNApproach(),
        GmshTriHNApproach(),
        GmshHexHNApproach(),
    )
}


def get_approach(name):
    if name not in REGISTRY:
        raise ApproachError(f"unknown approach '{name}', available: {sorted(REGISTRY)}")
    return REGISTRY[name]
