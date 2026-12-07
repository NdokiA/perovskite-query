import os
import time
import argparse
import logging, traceback 
from pathlib import Path
import math

import numpy as np 
import pandas as pd 
import json
from monty.json import MontyEncoder, MontyDecoder
from pymatgen.core import Structure, Element
from pymatgen.analysis.phase_diagram import PhaseDiagram
from pymatgen.analysis.structure_matcher import StructureMatcher 
from pymatgen.entries.computed_entries import ComputedStructureEntry
from pymatgen.core import Composition
from mp_api.client import MPRester
from chgnet.model import StructOptimizer
mpAPI = os.environ.get("MP_API_KEY")

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("CHGNetHullScreener")

class chgNetRelax:
    def __init__(self, cache_path=None, fmax=0.05, steps=1000, relax_cell=True, device=None, skip_existing=False, retry_wait=240, max_retries=5):
        self.fmax=fmax
        self.steps=steps
        self.relax_cell=relax_cell
        self.device=device
        self.skip_existing=skip_existing
        self.retry_wait=retry_wait
        self.max_retries=max_retries
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.api_key=mpAPI or os.environ.get("MP_API_KEY")

        self.relaxer=StructOptimizer(use_device=device)
        self.matcher=StructureMatcher(primitive_cell=False, scale=True, attempt_supercell=False)
        self._mp_cache=self.load_cache()

    def load_cache(self):
        cache = {}
        if self.cache_path is not None and self.cache_path.is_file():
            with open(self.cache_path, "r", encoding="utf-8") as file:
                for line in file:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        cache.update(json.loads(line, cls=MontyDecoder))
                    except json.JSONDecodeError as exc:
                        log.warning(f"Skipping corrupted cache line in {self.cache_path}: {exc}")
        return cache

    def save_cache(self, new_entry):
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "a", encoding="utf-8") as file:
            file.write(json.dumps(new_entry, cls=MontyEncoder) + "\n")

    @staticmethod
    def load_structure(file_path):
        """
        Load structure from a given file path, remove its oxidation states
        """
        s = Structure.from_file(file_path)
        s.remove_oxidation_states()
        return s

    def calculate_relax_energy(self, structure):
        """
        Relax the given structure using CHGNet and return the relaxed structure, total energy, and number of steps taken.
        """
        results=self.relaxer.relax(structure, 
                                     fmax=self.fmax,
                                     steps=self.steps,
                                     relax_cell=self.relax_cell,
                                     verbose=False)
        relaxed=results["final_structure"]
        relaxed.remove_oxidation_states()
        e_total=float(results["trajectory"].energies[-1]) #total energy in eV
        n_steps=len(results["trajectory"].energies)
        return relaxed, e_total, n_steps 

    def get_mp_entries(self, elements):
        key = "-".join(sorted(elements))
        if key not in self._mp_cache:
            if not self.api_key:
                raise RuntimeError("MP_API_KEY environment variable is required to query Materials Project.")
            for attempt in range(1, self.max_retries + 1):
                try:
                    log.info(f"Querying Materials Project for chemsys {key} (attempt {attempt}/{self.max_retries})")
                    with MPRester(self.api_key, mute_progress_bars=True) as mpr:
                        self._mp_cache[key] = mpr.get_entries_in_chemsys(
                            sorted(elements),
                            additional_criteria={"thermo_types": ["GGA_GGA+U"]}
                        )
                    self.save_cache({key: self._mp_cache[key]})
                    break
                except Exception as exc:
                    if attempt == self.max_retries:
                        log.error(f"Failed querying Materials Project for chemsys {key} after {self.max_retries} attempts: {exc}")
                        raise
                    log.warning(
                        f"Network/API error for chemsys {key} (attempt {attempt}/{self.max_retries}): {exc}. "
                        f"Sleeping {self.retry_wait}s before retrying..."
                    )
                    time.sleep(self.retry_wait)
        return self._mp_cache[key]

    def calculate_energy(self, structure):
        """
        Predict total energy (eV) of a structure without doing relaxation
        """
        pred=self.relaxer.calculator.model.predict_structure(structure)
        return float(pred["e"]*len(structure))

    def calculate_energy_from_eform(self, relaxed, e_form):
        """
        Routine specific for MPContribs data to calculate the e_total from e_form
        """
        elements = {el.symbol for el in relaxed.composition.elements}

        pd_ = PhaseDiagram(self.get_mp_entries(elements))
        element_ref = [
            amount * pd_.get_reference_energy(Composition(el_symbol))
            for el_symbol, amount in relaxed.composition.as_dict().items()
        ]

        total_atoms = relaxed.composition.num_atoms 
        e_total = total_atoms*e_form+sum(element_ref)
        return e_total
        
        
    def calculate_stability(self, relaxed, e_total, label):
        """
        Obtain energy above hull from a given relaxed structure and its energy
        """
        entry = ComputedStructureEntry(relaxed, e_total, entry_id=f"chgnet_{label}")
        elements = {el.symbol for el in relaxed.composition.elements}
        pd_ = PhaseDiagram(self.get_mp_entries(elements)+[entry])
        e_form = pd_.get_form_energy_per_atom(entry)
        e_hull = pd_.get_e_above_hull(entry)

        return e_form, e_hull
        
    def calculate_rmsd(self, initial, relaxed):
        """
        Calculate rms displacement between the initial and relaxed structure
        """
        #StructureMatcher RMS normalized by (V/n)^(1/3) (Global displacement)
        rms = self.matcher.get_rms_dist(initial, relaxed)
        rms_norm = float(rms[0]) if rms is not None else None

        #Sitewise RMSD in Angstrom, with CHGNet preserves site ordering
        #index-by-index geometric displacement
        if len(initial) == len(relaxed):
            dfrac = relaxed.frac_coords - initial.frac_coords
            dfrac -= np.round(dfrac)
            dcart = relaxed.lattice.get_cartesian_coords(dfrac)
            rmsd_a = float(np.sqrt(np.mean(np.sum(dcart**2, axis=1))))
        else:
            rmsd_a = None
        
        dvol = 100*(relaxed.volume-initial.volume)/initial.volume
        return rms_norm, rmsd_a, dvol

    #Calculation pipeline
    def relax_one(self, cif_path, out_path):
        """
        Relaxation pipeline followed by energy above hull calculation
        """
        cif_path = Path(cif_path); out_path = Path(out_path)
        label = cif_path.stem

        initial = self.load_structure(cif_path)
        if self.skip_existing and out_path.exists():
            relaxed = self.load_structure(out_path)
            e_total, n_steps = self.calculate_energy(relaxed), 0
        else:
            relaxed,e_total,n_steps = self.calculate_relax_energy(initial.copy())
            relaxed.to(filename=str(out_path))

        rms_norm, rmsd_a, dvol = self.calculate_rmsd(initial, relaxed)

        return {
            "label": label,
            "formula": relaxed.composition.reduced_formula,
            "n_sites": len(relaxed),
            "total_energy": e_total,
            "rmsd_sitewise_A": rmsd_a,
            "rms_matcher_normalized": rms_norm,
            "volume_change_pct": dvol,
            "status": "ok"
        }

    def hull_total(self, cif_path, e_total):
        """
        Pipeline for calculating eHull out of Total Energy, specific for Perov5's perovskite
        """
        cif_path = Path(cif_path)
        label = cif_path.stem
        
        relaxed = self.load_structure(cif_path)
        e_form_calc, e_hull = self.calculate_stability(relaxed, e_total, label)

        return {
            "label": label,
            "formula": relaxed.composition.reduced_formula,
            "n_sites": len(relaxed),
            "total_energy": e_total,
            "formation_energy": e_form_calc,
            "energy_above_hull": e_hull,
        }
    
    def hull_formation(self, cif_path, e_form):
        """
        Pipeline for calculating eHull out of Formation Energy, specific for MPContribs' perovskite
        """
        cif_path = Path(cif_path)
        label = cif_path.stem
        
        relaxed = self.load_structure(cif_path)
        e_total = self.calculate_energy_from_eform(relaxed, e_form)
        e_form_calc, e_hull = self.calculate_stability(relaxed, e_total, label)

        return {
            "label": label,
            "formula": relaxed.composition.reduced_formula,
            "n_sites": len(relaxed),
            "total_energy": e_total,
            "formation_energy": e_form_calc,
            "energy_above_hull": e_hull,
        }