from pymatgen.core import Structure 
from pymatgen.analysis.structure_matcher import StructureMatcher
from src.utils import load_json, save_json, load_cif
from tqdm.auto import tqdm
import argparse

class matcherQuery():
    def __init__(self, GENERATED_QUERY, ORIGINAL_QUERY,
                ltol=0.25, stol=0.4, angle_tol=10, prim_cell=True, scale=True):
        self.ltol = ltol
        self.stol = stol 
        self.angle_tol = angle_tol 
        self.prim_cell = prim_cell 
        self.scale = scale 

        self.STAGE_FILES = {
        "docs": "QUERY.json",
        "oxi": "OXIDATION_QUERY.json",
        "neigh": "NEIGHBOR_QUERY.json",
        "tol": "TOLERANCE_QUERY.json",
        }

        query_dir = Path(QUERY_DIRS)
        log_dir = query_dir / "LOG_QUERY"
        dump_dir = query_dir / "DUMP"
        cache_path = query_dir / "MPCACHE.json"

        cif_dirs = str(query_dir / "CIF")
        relaxed_cif_dir = query_dir / "RELAXED_CIF"

        if relaxed_cif_dir.is_dir() and any(relaxed_cif_dir.glob("*.cif")):
            self.cif_dirs = str(relaxed_cif_dir)
        else:
            self.cif_dirs = str(raw_cif_dir)
            
        self.oxi_cif_dirs = str(query_dir / "OXI_CIF")
        self.cif_dump_dirs = str(dump_dir / "CIF")

        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(self.cif_dump_dirs, exist_ok=True)
        self.log_path = str(log_dir / "queryFilter.log")


        self.paths = {stage: str(query_dir / fname) for stage, fname in self.STAGE_FILES.items()}
        self.dump_paths = {stage: str(dump_dir / fname) for stage, fname in self.STAGE_FILES.items()}
        self.kept = {stage: {} for stage in self.STAGE_FILES}
        self.removed = {stage: {} for stage in self.STAGE_FILES}

        if not os.path.isfile(self.paths["docs"]):
            docs = self.build_dummy_query()
        else:
            docs = self.load_json(self.paths["docs"])

        docs = self.load_json(self.paths["docs"])
        self.kept["docs"] = {doc["material_id"]: doc for doc in docs}