import os
import sys
import logging
import time
import warnings
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tqdm.auto import tqdm
from src.filter.checkTolerance import checkTolerance
from src.filter.checkNeighbor import checkNeighbor
from src.filter.checkOxidation import checkOxidation
from src.filter.chgnetRelax import chgNetRelax
from pymatgen.core import Element, Structure
import argparse
from src.utils import load_json as read_json
from src.utils import save_json as write_json

for name in ("mp_api", "urllib3", "CHGNetHullScreener"):
    logging.getLogger(name).setLevel(logging.ERROR)

class filterQuery():

    def __init__(self, QUERY_DIRS="QUERY", ehull_lim=0.15, atom_lim=20, 
                 limited_x = True, from_total = False, from_formation = False,
                 relax_only = False, *args, **kwargs):
        self.from_total = from_total
        self.from_formation = from_formation
        self.needRelax = relax_only
        self.needEhull = from_total or from_formation
        
        self.ehull_lim = ehull_lim
        self.atom_lim = atom_lim
        self.allowed_x = None
        if limited_x:
            self.allowed_x = {"S", "N", "O", "F", "Cl", "Br", "I"}

        self.STAGE_FILES = {
        "docs": "QUERY.json",
        "oxi": "OXIDATION_QUERY.json",
        "neigh": "NEIGHBOR_QUERY.json",
        "tol": "TOLERANCE_QUERY.json",
        }

        # Maps a failing stage to (result_bucket, prior_stages_to_cascade_remove)
        self.STAGE_CASCADE = {
        "ehull": (None, ()),
        "oxidation": ("oxi", ()),
        "neighbor": ("neigh", ("oxi",)),
        "tolerance": ("tol", ("oxi", "neigh")),
        "atom": (None, ("oxi", "neigh", "tol")),
        }


        self.EXCLUSION_REASONS = {
        "ehull": f"Energy Above Hull Above {self.ehull_lim} eV/atom",
        "oxidation": "Oxidation state is not neutral",
        "neighbor": "Neighboring CN state indicates no perovskite structure",
        "tolerance": "Tolerance Factor Calculation Error!",
        "atom": "Failing to meet atom criteria",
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

        self.relaxCalculator = chgNetRelax(cache_path=cache_path, *args, **kwargs) if (self.needRelax or self.needEhull) else None
        self._setup_logger()

    def build_dummy_query(self):
        """Build and save a minimal QUERY.json from CIF filenames."""
        cif_dir = Path(self.cif_dirs)
        docs = [
            {"material_id": p.stem}
            for p in sorted(cif_dir.glob("*.cif"))
        ]
        self.save_json(docs, self.paths["docs"], update=False)
        return docs
        

    def load_json(self, path):
        return read_json(path)

    def save_json(self, metadata, path, update=True):
        write_json(metadata, path, update=update)

    def _setup_logger(self):
        log_dir = os.path.dirname(self.log_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

        self.logger = logging.getLogger(f"{__name__}.queryPerovskite.{id(self)}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False

        if not self.logger.handlers:
            formatter = logging.Formatter(
                "%(asctime)s\t\t%(message)s",
                datefmt="%Y-%m-%d %H:%M:%S"
            )

            # Your normal log file
            file_handler = logging.FileHandler(self.log_path)
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)

            # Capture Python warnings
            logging.captureWarnings(True)
            warnings_logger = logging.getLogger("py.warnings")
            warnings_logger.setLevel(logging.WARNING)
            if not any(isinstance(h, logging.FileHandler) and h.baseFilename == file_handler.baseFilename for h in warnings_logger.handlers):
                warnings_logger.addHandler(file_handler)
            warnings_logger.propagate = False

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

    def _separate_doc(self, mpid, state, result=None):
        """Move a failed material and its prior stage results into removed buckets."""
        removed_doc = self.kept["docs"].pop(mpid, None)
        if removed_doc is not None:
            removed_doc["excluded_reason"] = {
                "stage": state,
                "reason": self.EXCLUSION_REASONS[state],
            }
            self.removed["docs"][mpid] = removed_doc

        result_stage, prior_stages = self.STAGE_CASCADE[state]
        if result_stage is not None:
            self.removed[result_stage][mpid] = result

        for stage in prior_stages:
            self.removed[stage][mpid] = self.kept[stage].pop(mpid, None)

    def _log_filter_summary(self, label, done_msg, remaining, removed, elapsed):
        """Log and print summary statistics for a completed filter stage."""
        total = remaining + removed
        ratio = (remaining / total) if total else 0.0
        messages = (
            f"Finished {done_msg} for all {total} MPIDs",
            f"{label}: kept {remaining}/{total} ({ratio:.1%}), removed {removed}",
            f"Total execution time: {elapsed:.3f} s",
        )
        for msg in messages:
            self._log(msg)
            print(msg)

    def _run_stage_filter(
        self,
        *,
        start_msg,
        desc,
        timed_prefix,
        check_fn,
        pass_key,
        stage,
        fail_state,
        fail_label,
        summary_label,
        summary_done_msg,
    ):
        """Run a per-MPID filter stage, storing passing results or separating failures."""
        removed = 0
        self._log(start_msg)
        print(start_msg)
        struct_start = time.perf_counter()

        for mpid, doc in tqdm(list(self.kept["docs"].items()), desc=desc, unit="mpids"):
            result = self._timed(f"{timed_prefix} ({mpid})", check_fn, doc)
            if result is not None and result.get(pass_key):
                self.kept[stage][mpid] = result
            else:
                self._log(f"{mpid} is NOT {fail_label}!. Dumping data...")
                self._separate_doc(mpid, state=fail_state, result=result)
                removed += 1

        elapsed = time.perf_counter() - struct_start
        self._log_filter_summary(
            summary_label, summary_done_msg, len(self.kept["docs"]), removed, elapsed
        )

    def relax_cif(self):
        """
        Perform cif relaxation if self.needRelax=True. Routine for filtering perov5 dataset.
        """
        if self.relaxCalculator is None:
            raise RuntimeError("relaxCalculator is not initialized; pass relax_only=True.")

        cif_dir = Path(self.cif_dirs)
        out_dirs = cif_dir.parent / "RELAXED_CIF"
        out_dirs.mkdir(parents=True, exist_ok=True)

        print(f"Performing Relaxation in {self.cif_dirs} directory")
        self._log(f"Performing Relaxation in {self.cif_dirs} directory")
        for mpid in tqdm(list(self.kept["docs"]), desc="Number of files", unit="mpids"):
            cif_path = cif_dir / f"{mpid}.cif"
            if not cif_path.is_file():
                continue
            self._log(f"Performing relaxation for {cif_path.name}")
            out_path = out_dirs / cif_path.name

            try:
                relaxed_record = self.relaxCalculator.relax_one(cif_path, out_path)
                relaxed_record.pop("formula", None)

                target_information = ["total_energy", "rmsd_sitewise_A", "rms_matcher_normalized", "volume_change_pct"]
                for param in target_information:
                    self.kept["docs"][mpid][param] = relaxed_record[param]
            except Exception as exc:
                self._log(f"ERROR relaxing {cif_path.name}: {exc}")

        self.cif_dirs = str(out_dirs)

    def hull_cif_total(self):
        """
        Calculate energy above hull from total energy if self.needEhull=True.
        Routine for filtering MatContribs dataset
        """
        if self.relaxCalculator is None:
            raise RuntimeError("relaxCalculator is not initialized; pass from_total=True.")

        cif_dir = Path(self.cif_dirs)

        print(f"Performing Hull Energy calculation in {self.cif_dirs} directory")
        self._log(f"Performing Hull Energy calculation in {self.cif_dirs} directory")
        for mpid, doc in tqdm(list(self.kept["docs"].items()), desc="Number of files", unit="mpids"):
            cif_path = cif_dir / f"{mpid}.cif"
            if not cif_path.is_file():
                continue
            self._log(f"Performing Hull Energy calculation for {cif_path.name}")
            try:
                e_total = doc["total_energy"]
                hull_record = self.relaxCalculator.hull_total(cif_path, e_total)
                hull_record.pop("formula", None)

                self.kept["docs"][mpid]["energy_above_hull"] = hull_record["energy_above_hull"]
            except Exception as exc:
                self._log(f"ERROR calculating Ehull for {cif_path.name}: {exc}")
                
    def hull_cif_form(self):
        """
        Calculate energy above hull from formation energy if self.needEhull=True.
        Routine for filtering MatContribs dataset
        """
        if self.relaxCalculator is None:
            raise RuntimeError("relaxCalculator is not initialized; pass from_formation=True.")

        cif_dir = Path(self.cif_dirs)

        print(f"Performing Hull Energy calculation in {self.cif_dirs} directory")
        self._log(f"Performing Hull Energy calculation in {self.cif_dirs} directory")
        for mpid, doc in tqdm(list(self.kept["docs"].items()), desc="Number of files", unit="mpids"):
            cif_path = cif_dir / f"{mpid}.cif"
            if not cif_path.is_file():
                continue
            self._log(f"Performing Hull Energy calculation for {cif_path.name}")
            try:
                e_form = doc["formation_energy"]
                hull_record = self.relaxCalculator.hull_formation(cif_path, e_form)
                hull_record.pop("formula", None)

                self.kept["docs"][mpid]["energy_above_hull"] = hull_record["energy_above_hull"]
            except Exception as exc:
                self._log(f"ERROR calculating Ehull for {cif_path.name}: {exc}")

    def filter_atom(self):
        removed = 0
        self._log("Starting Atom check")
        print("Starting atom check")

        struct_start = time.perf_counter()
        cif_dir = Path(self.cif_dirs)
        for mpid, doc in tqdm(list(self.kept["docs"].items()), desc="Atomic check", unit="mpids"):
            cif_path = cif_dir / f"{mpid}.cif"

            # Check atomic count
            try:
                count_atom = len(Structure.from_file(cif_path))
            except Exception as exc:
                self._log(f"{mpid}: Failed to read CIF {cif_path} ({exc})! Dumping data...")
                self._separate_doc(mpid, state="atom")
                removed += 1
                continue
            self.kept["docs"][mpid]["count_atom"] = count_atom

            if count_atom > self.atom_lim:
                self._log(f"{mpid} atomic numbers exceed the MatterGen's limit(Num = {count_atom})! Dumping data...")
                self._separate_doc(mpid, state="atom")
                removed += 1
                continue

            # Check heavy elements
            neigh_entry = self.kept["neigh"].get(mpid, {})
            unique_element = {
                element
                for site in ("a_true", "b_true", "x_elements")
                for element in neigh_entry.get(site, [])
            }

            if any(Element(e).Z > 84 for e in unique_element):
                self._log(f"{mpid}: Heavy elements detected! Dumping data...")
                self._separate_doc(mpid, state="atom")
                removed += 1
                continue

            # Check X elements
            if self.allowed_x:
                x_elements = neigh_entry.get("x_elements", [])
                if not set(x_elements).issubset(self.allowed_x):
                    self._log(f"{mpid}: X elements don't follow the allowed elements! Dumping data...")
                    self._separate_doc(mpid, state="atom")
                    removed += 1
                    continue

        elapsed = time.perf_counter() - struct_start
        self._log_filter_summary(
            "Atom filter", "atomic check", len(self.kept["docs"]), removed, elapsed
        )

    def filter_Ehull(self):
        if self.from_total:
            self.hull_cif_total()
        elif self.from_formation:
            self.hull_cif_form()

        removed = 0
        self._log("Starting E_hull check")
        print("Starting E_hull check")
        struct_start = time.perf_counter()

        for mpid, doc in tqdm(list(self.kept["docs"].items()), desc="Energy above hull", unit="mpids"):
            eHull = doc.get("energy_above_hull")
            if eHull is None or eHull > self.ehull_lim:
                self._log(f"{mpid} is NOT thermodynamicaly stable (Ehull = {eHull} eV/Atom)! Dumping data...")
                self._separate_doc(mpid, state="ehull")
                removed += 1

        elapsed = time.perf_counter() - struct_start
        self._log_filter_summary(
            "Ehull filter", "Energy Above Hull check", len(self.kept["docs"]), removed, elapsed
        )

    def filter_oxidation(self):
        self.cO = checkOxidation(
            TEST_JSON_PATH=self.paths["docs"],
            OUTPUT_JSON_PATH=self.paths["oxi"],
            CIF_DIR=self.cif_dirs,
            OXI_CIF_DIR=self.oxi_cif_dirs,
            logger=self.logger,
        )
        self._run_stage_filter(
            start_msg="Starting oxidation-state",
            desc="Oxidation",
            timed_prefix="Oxidation-state check",
            check_fn=self.cO.check_charge,
            pass_key="is_neutral",
            stage="oxi",
            fail_state="oxidation",
            fail_label="neutral",
            summary_label="Oxidation filter",
            summary_done_msg="oxidation-state calculation",
        )

    def filter_neighbor(self):
        self.cN = checkNeighbor(
            JSON_PATH=self.paths["docs"],
            OXI_CIF_DIR=self.oxi_cif_dirs,
            OUTPUT_JSON=self.paths["neigh"],
            logger=self.logger,
        )
        self._run_stage_filter(
            start_msg="Starting neighbor-state",
            desc="Neighbor",
            timed_prefix="Neighbor (BX6) check",
            check_fn=self.cN.verify_bx6,
            pass_key="is_perovskite",
            stage="neigh",
            fail_state="neighbor",
            fail_label="perovskite",
            summary_label="Neighbor filter",
            summary_done_msg="neighbor (BX6) check calculation",
        )

    def filter_tolerance(self):
        removed = 0
        self._log("Starting Tolerance Check")
        print("Starting Tolerance Check")

        self.cT = checkTolerance(
            NEIGH_PATH=self.paths["neigh"],
            OUTPUT_JSON=self.paths["tol"],
            logger=self.logger,
        )

        struct_start = time.perf_counter()
        for mpid, doc in tqdm(list(self.kept["neigh"].items()), desc="Tolerance", unit="mpids"):
            results_CT = self._timed(
                f"Tolerance Check for ({mpid})",
                self.cT.get_tolerance_factor,
                doc,
            )
            if results_CT is not None and results_CT.get("radius_quality") != "failed":
                self.kept["tol"][mpid] = results_CT
            else:
                self._log(f"{mpid} failed tolerance factor calculation! Dumping data...")
                self._separate_doc(mpid, state="tolerance", result=results_CT)
                removed += 1

        elapsed = time.perf_counter() - struct_start
        self._log_filter_summary(
            "Tolerance filter", "tolerance check calculation", len(self.kept["docs"]), removed, elapsed
        )

    def save_all(self, stages=None):
        """Persist kept and removed stage records to their JSON targets."""
        self._log("Saving All Results...")
        print("Saving All Results")

        target_stages = self.STAGE_FILES if stages is None else stages
        for stage in target_stages:
            for store, path_map in ((self.kept, self.paths), (self.removed, self.dump_paths)):
                data = store[stage]
                self.save_json(list(data.values()), path_map[stage], update=False)

        self._log("Results Saved")
                

# How to run (from the repository root, using -m because of relative imports):
#   python -m src.filter.filterQuery QUERY
#   python -m src.filter.filterQuery QUERY --from-total --ehull-lim 0.15 --atom-lim 20
#   python -m src.filter.filterQuery QUERY --from-formation --no-limited-x
#   python -m src.filter.filterQuery QUERY --relax-only --device cuda --steps 500 --fmax 0.05
def main(argv=None):
    """Run the filtering pipeline using the selected query directory."""
    parser = argparse.ArgumentParser(
        description="Filter and process queried structure data."
    )
    parser.add_argument(
        "query_dirs",
        nargs="?",
        default="QUERY",
        help="Path to the query directory (default: QUERY)",
    )
    energy_group = parser.add_mutually_exclusive_group()
    energy_group.add_argument(
        "--from-total",
        action="store_true",
        help="Calculate Ehull from total_energy before filtering without relaxing the materials",
    )
    energy_group.add_argument(
        "--from-formation",
        action="store_true",
        help="Calculate Ehull from formation_energy before filtering without relaxing the materials",
    )
    parser.add_argument(
        "--relax-only",
        action="store_true",
        help="Relax a structure from its directory without performing any filtering process",
    )
    parser.add_argument(
        "--ehull-lim",
        type=float,
        default=0.15,
        help="Maximum allowed energy above hull in eV/atom (default: 0.15)",
    )
    parser.add_argument(
        "--atom-lim",
        type=int,
        default=20,
        help="Maximum allowed number of atoms per unit cell (default: 20)",
    )
    parser.add_argument(
        "--no-limited-x",
        dest="limited_x",
        action="store_false",
        default=True,
        help="Allow any X-site anion instead of restricting to {S, N, O, F, Cl, Br, I}",
    )
    parser.add_argument(
        "--fmax",
        type=float,
        default=0.05,
        help="Force convergence threshold for CHGNet relaxation in eV/A (default: 0.05)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=1000,
        help="Maximum relaxation steps for CHGNet (default: 1000)",
    )
    parser.add_argument(
        "--no-relax-cell",
        dest="relax_cell",
        action="store_false",
        default=True,
        help="Fix unit cell parameters during CHGNet relaxation",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device for CHGNet (e.g. 'cpu' or 'cuda')",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip relaxation if relaxed CIF already exists",
    )

    args = parser.parse_args(argv)

    query_dirs = Path(args.query_dirs)

    fQ = filterQuery(
        QUERY_DIRS=str(query_dirs),
        from_total=args.from_total,
        from_formation=args.from_formation,
        relax_only=args.relax_only,
        ehull_lim=args.ehull_lim,
        atom_lim=args.atom_lim,
        limited_x=args.limited_x,
        fmax=args.fmax,
        steps=args.steps,
        relax_cell=args.relax_cell,
        device=args.device,
        skip_existing=args.skip_existing,
    )

    if not args.relax_only:
        fQ.filter_Ehull()
        fQ.filter_oxidation()
        fQ.filter_neighbor()
        fQ.filter_tolerance()
        fQ.filter_atom()
        fQ.save_all()
    else:
        fQ.relax_cif()
        fQ.save_all(stages=("docs",))
    
if __name__ == "__main__":
    main()
