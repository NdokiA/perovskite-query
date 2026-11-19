"""Shared Materials Project structure-query implementation."""

import logging
import os
import time
from pathlib import Path

from tqdm import tqdm
from pymatgen.core import Structure
from mp_api.client import MPRester
from src.utils import save_json as write_json
mpAPI = os.environ["MP_API_KEY"]

FIELDS  = [
    # Identifiers
    "material_id", "formula_pretty", "formula_anonymous",
    "chemsys", "nelements", "elements",
    "deprecated", "theoretical",
    # Structural
    "symmetry",
    "composition",
    "nsites",
    "structure",
    # Stability
    "formation_energy_per_atom",
    "energy_above_hull",
    "is_stable",
    # Electronic
    "band_gap", "is_gap_direct", "is_metal",
    "cbm", "vbm", "efermi",
    # Oxidation states
    "possible_species",
    "composition_reduced"
]

class queryStructure():
    def __init__(self, QUERY_DIRS="QUERY", fields=FIELDS, BATCH_QUERY=9999,
                 logger=None, log_name="query.log"):
        """
        Set output locations beneath a single query directory.
        """

        if BATCH_QUERY < 1:
            raise ValueError("BATCH_QUERY must be greater than zero")

        self.query_dir = Path(QUERY_DIRS)
        self.fields = fields
        self.cif_dirs = self.query_dir / "CIF"
        self.json_path = self.query_dir / "QUERY.json"
        self.BATCH_QUERY = BATCH_QUERY
        self.batch_query = BATCH_QUERY
        self.log_path = self.query_dir / "LOG_QUERY" / log_name
        self.cif_dirs.mkdir(parents=True, exist_ok=True)
        self.logger = logger or self._setup_logger()

    def _setup_logger(self):
        """
        Configure a logger that writes timestamped action logs to `self.log_path` and
        echoes them to console.

        Uses a unique logger name per instance so that multiple `queryPerovskite`
        instances pointed at different `LOG_PATH`s don't accumulate each other's
        file handlers.
        """
        logger = logging.getLogger(f"{__name__}.queryStructure.{id(self)}")
        logger.setLevel(logging.INFO)
        logger.propagate = False

        if self.log_path:
            log_dir = os.path.dirname(os.fspath(self.log_path))
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)
            formatter = logging.Formatter(
                "%(asctime)s\t\t%(message)s", datefmt="%Y-%m-%d %H:%M:%S"
            )
            file_handler = logging.FileHandler(self.log_path)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
            stream_handler = logging.StreamHandler()
            stream_handler.setFormatter(formatter)
            logger.addHandler(stream_handler)
        return logger

    def _log(self, action):
        """
        Log a single action with a timestamp, formatted as `time<TAB><TAB>action`.

        Parameters
        ----------
        action : str
            Description of the action being logged.
        """
        self.logger.info(action)

    def _timed(self, name, func, *args, **kwargs):
        """
        Execute a function, log its execution time, and return the result.
        """
        start = time.perf_counter()
        try:
            result = func(*args, **kwargs)
            elapsed = time.perf_counter() - start
            self._log(f"{name} completed in {elapsed:.3f} s")
            return result
        
        except Exception as e:
            elapsed = time.perf_counter() - start
            self._log(f"ERROR in {name} after {elapsed:.3f} s: {e}")
            return None

    def save_cif(self, data):
        """
        Save structure to CIF files
        """
        os.makedirs(self.cif_dirs, exist_ok=True)
        structure = data.get("structure")
        if structure is None:
            raise ValueError("No structure available")
        if isinstance(structure, dict):
            structure = Structure.from_dict(structure)
        
        cif_path = os.path.join(self.cif_dirs,f"{data['material_id']}.cif")
        with open(cif_path, "w") as f:
            f.write(structure.to(fmt="cif"))
    
    def save_json(self, data, path = None):
        """
        Save metadata to JSON
        """
        if path is None:
            path = self.json_path
        metadata = data.copy()
        metadata.pop("structure", None)

        write_json(metadata, path)
            
    def query(self, ID):
        """
        Main function for querying MPIDs
        """
        IDs = ID if isinstance(ID, list) else [ID]
        with MPRester(mpAPI) as mpr:
            docs = mpr.materials.summary.search(
                material_ids=IDs,
                fields = self.fields,
            )
        if len(docs) == 0:
            self.logger.error(f"No material found for {IDs}")

        return docs

    def batch_ID(self, mpids):
        batches = [mpids[i:i+self.batch_query]
                   for i in range(0, len(mpids), self.batch_query)
                    ]
        return batches
    
    def query_ID(self, mpids):
        """
        Run the full verification pipeline (oxidation-state check, CrystalNN BX6
        connectivity check, tolerance-factor calculation) on each candidate MPID and
        save each result to its respective JSON output.
        """
        total_start = time.perf_counter()
        if not mpids:
            self._log("No candidate MPIDs provided. Aborting pipeline")
            return
        
        batches = self._timed(f"Batching queried structures", self.batch_ID, mpids)
        self._log(f"Querying in {len(batches)} batch(es) of up to {self.batch_query} MPIDs")

        docs = []
        self._log(f"Starting verification pipeline for {len(mpids)} MPIDs")
        for batch_num, batch in enumerate(batches, start = 1):
            batch_docs = self._timed(
                f"Querying MPIDs (batch {batch_num}/{len(batches)})",
                self.query,
                batch
            )

            if batch_docs is None:
                self._log(
                    f"Batch {batch_num}/{len(batches)} failed -- "
                    f"skipping its {len(batch)} MPIDs"
                )
                continue
            docs.extend(batch_docs)


        self._timed("Processing queried structures", self.processing_query, docs)
        self._log(f"Finished Querying. Total downloaded files: {len(docs)} of requested {len(mpids)}")

        total_elapsed = time.perf_counter() - total_start
        self._log(f"Total execution time: {total_elapsed:.3f} s")
        
    def processing_query(self, docs):
        for doc in tqdm(
            docs,
            desc="Processing query results",
            unit="material"
        ):
            data = doc.model_dump(exclude={"fields_not_requested"})
    
            # Convert MPID object to string
            data["material_id"] = doc.material_id.string
    
            self.save_cif(data)
            self.save_json(data)
