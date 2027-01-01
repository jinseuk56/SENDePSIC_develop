import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from collections import defaultdict, Counter
from scipy.spatial.distance import pdist, squareform
import py4DSTEM

# Import shared helpers
from .utils import (
    profile_peak, simul_xrd_peak, cif_rings, mmad_score
)
from .runrecord import new_run_dir, RunRecord, recorded
from .labels import (fit_peaks, first_place, own_reflections, is_lookalike, seen, label_text, cif_library_id,
                     significant_peaks, measured_broadening, fit_q_factor, family_text, scaled_pair, scale_to_peaks,
                     component_peaks, read_together, on_rings, leading_phase, lead_text, no_structure_text, LEAD_GUIDE,
                     beyond_limit, limit_text, borderline_text, holds_peaks, FACTOR_STEP,
                     NO_PHASE, NO_PEAK, NOT_EXPLAINED, SIGNIFICANT, RANDOM_DRAWS)
from .reference import read_au_references, match_reference, au_ring_width


def read_profile_counts(signal):
    """(number of samples, number of components) of a saved profile file: from the metadata fields
    Signal.num_sub and Signal.num_comp, or, for older files, from the first axis's name and units."""
    md = signal.metadata
    if md.has_item("Signal.num_sub") and md.has_item("Signal.num_comp"):
        return int(md.Signal.num_sub), int(md.Signal.num_comp)
    return int(signal.axes_manager[0].name), int(signal.axes_manager[0].units)

def read_profile_info(signal):
    """What a saved profile file says about itself: num_sub, num_comp, sample_names (the radial run's
    subfolders, or None), fit_id (the NMF fit that made the profiles, or None for older files) and averaged_over
    (the pixels averaged: "mask" or "areas", see single_phase_investigation; None for older files, which used areas)."""
    num_sub, num_comp = read_profile_counts(signal)
    md = signal.metadata
    names = str(md.Signal.subfolders).split(",") if md.has_item("Signal.subfolders") else None
    fit_id = str(md.Signal.fit_id) if md.has_item("Signal.fit_id") else None
    over = str(md.Signal.averaged_over) if md.has_item("Signal.averaged_over") else None
    return {"num_sub": num_sub, "num_comp": num_comp, "sample_names": names, "fit_id": fit_id, "averaged_over": over}


def _best_param_index(diffs_sub):
    """Index of the parameter set with the largest mean score gap.
    Sets with no finite gap (NaN) rank below every other set."""
    mean_gaps = np.asarray(diffs_sub, dtype=float)[:, 0]
    return np.argsort(np.where(np.isnan(mean_gaps), -np.inf, mean_gaps))[-1]


def steps_by_significant_figures(step, sig_figs):
    """The file's step rounded to each number of significant figures in sig_figs, in the
    order given and without repeats: 0.009526 with [2, 3] gives [0.0095, 0.00953]."""
    steps = []
    for n in sig_figs:
        n = int(n)
        if n < 1:
            raise ValueError("a number of significant figures must be 1 or more, not %d" % n)
        value = float(f"{step:.{n}g}")
        if value not in steps:
            steps.append(value)
    return steps


class phase_analysis:

    def __init__(self, output_dir=None):
        """output_dir: this run's outputs and run record go into <output_dir>/<timestamp>/; None uses
        the working folder."""
        import time
        self._default_figure_save_path = None
        self.global_save = False
        self.formatted = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        self.run_dir = new_run_dir(output_dir, self.formatted)
        self.run_record = RunRecord(self.run_dir, "phase_analysis", self.formatted)
        print("run folder (outputs and run_record.json):", self.run_dir)

    def run_path(self, name):
        """Path of an output file in this run's folder."""
        return os.path.join(self.run_dir, name)

    def set_figure_save_path(self, path=None, global_save=False):
        """Set a default base path for saving all figures.
        
        When set, all visualization methods will automatically save figures
        to disk using this as the base path prefix, without needing to
        specify save_path on each call. Individual method calls can still
        override this with their own save_path argument.
        
        Parameters
        ----------
        path : str or None
            Base file path prefix (e.g. '/results/sample_A'). Extension is
            optional; .png is used by default. Pass None to revert to
            notebook display mode.
        """
        self.global_save = global_save
        self._default_figure_save_path = path
        if path is not None:
            print(f"Default figure save path set to: {path}")
        else:
            print("Default figure save path cleared. Figures will display in notebook.")
    def phase_matching_initialization(self, str_path, target_structures, profile, num_comp, num_sub=1, crop=None, color_rep=None,
                                      crop_q=None, profile_step=None, sample_names=None, fit_id=None, absent=None,
                                      averaged_over=None):
        """crop: [start, end] in profile indices. crop_q: [start, end] in 1/Å instead, turned into
        indices with profile_step, the step stored in the profile file (1/Å per index).
        The candidate CIFs (those of target_structures) are one library: its ID, from the files' names and
        contents, goes in the run record and in every label table. sample_names (one per sample, e.g. the
        radial run's subfolders) and fit_id (the NMF fit that made the profiles) are carried into the label
        tables; read_profile_info(signal) gives both from a profile file that recorded them, and averaged_over (the
        pixels the profiles are averaged over, "mask" or "areas"), which goes into the run record and the report.
        absent: what a sample cannot hold, from how it was made: {sample name or "SI#": structure or list of them}, e.g.
        {"ctrl-20": "BA_n=2"}. The structure stays in the library and is scored like the others, but it cannot be that
        sample's label in any rule. Every label table says what the label would be without the declaration
        (label_if_allowed), and control_report() counts those. Other samples' labels do not change."""
        self.profile_step = profile_step
        self.crop_q = crop_q
        if crop_q is not None:
            if crop is not None:
                raise ValueError("Give the crop either in indices (crop) or in 1/Å (crop_q), not both.")
            if profile_step is None:
                raise ValueError("crop_q needs profile_step, the step stored in the profile file (1/Å).")
            crop = [int(round(crop_q[0] / profile_step)), int(round(crop_q[1] / profile_step))]
            print("crop %s 1/Å -> indices %s at the file's step %.7g 1/Å" % (list(crop_q), crop, profile_step))
        
        self.str_path = str_path
        self.target_structures = target_structures
        self.profile = profile
        self.num_comp = num_comp
        self.num_sub = num_sub
        
        if self.target_structures is None or len(self.target_structures) == 0:
            # no target list given: every CIF in str_path is a candidate
            self.target_structures = []
            for adr in self.str_path:
                self.target_structures.append(os.path.basename(adr).split('.')[0])

        if crop != None:
            self.crop = crop
        else:
            self.crop = [0, len(profile[0])]

        # the candidate CIFs as one library, named by their contents
        self.cif_files = [adr for adr in self.str_path if os.path.basename(adr).split('.')[0] in self.target_structures]
        self.cif_library_id = cif_library_id(self.cif_files) if self.cif_files else None
        if sample_names is not None and len(sample_names) != num_sub:
            raise ValueError("sample_names has %d names for %d samples" % (len(sample_names), num_sub))
        self.sample_names = list(sample_names) if sample_names is not None else ["SI%d" % (i + 1) for i in range(num_sub)]
        self.fit_id = fit_id
        self.averaged_over = averaged_over
        self.absent = self._read_absent(absent)
        self.match_results_if_allowed = {}
        self._simulated = {}
        if getattr(self, "run_record", None) is not None and getattr(self, "_record_depth", 1) <= 1:
            self.run_record.resolve(cif_library=self.cif_library_id, cif_files=[os.path.basename(a) for a in self.cif_files],
                                    sample_names=self.sample_names, fit_id=fit_id, declared_absent=self.absent, averaged_over=averaged_over)

        if color_rep != None:
            self.color_rep = color_rep
        else:
            self.color_rep = ["black", "red", "green", "blue", "orange", "purple", "yellow", "lime", 
                    "cyan", "magenta", "lightgray", "peru", "springgreen", "deepskyblue", 
                    "hotpink", "darkgray"]

        if len(self.color_rep) < self.num_comp:
            print("The number of colors for plotting is less than that of profiles.")
            print("Plotting may not work.")

        self.experimental_cols = [f'LV{i}' for i in range(1, self.num_comp+1)]

    def _read_absent(self, absent):
        """The declaration as {"SI#": [structures]}, its samples and structures checked."""
        out = {}
        for sample, names in (absent or {}).items():
            names = [names] if isinstance(names, str) else list(names)
            unknown = [n for n in names if n not in self.target_structures]
            if unknown:
                raise ValueError("absent: %s not among the candidate structures %s" % (unknown, self.target_structures))
            places = [i for i, n in enumerate(self.sample_names) if sample in (n, "SI%d" % (i + 1))]
            if not places:
                raise ValueError("absent: unknown sample %r; the samples are %s" % (sample, self.sample_names))
            for i in places:
                mine = out.setdefault("SI%d" % (i + 1), [])
                mine += [n for n in names if n not in mine]
        for sample, names in out.items():
            if set(names) >= set(self.target_structures):
                raise ValueError("absent: every candidate structure is declared absent in %s" % sample)
        return out

    def _allowed(self, i):
        """The structures that can be a label in sample i (from 0): the candidates not declared absent there."""
        gone = getattr(self, "absent", {}).get("SI%d" % (i + 1), ())
        return [n for n in self.target_structures if n not in gone]

    def _labels_if_allowed(self, method, call):
        """The labels the same rule gives with nothing declared absent, for the samples with a declaration:
        {(sample, component): (label, status, candidates)}. method: the label method; call: its arguments."""
        if not getattr(self, "absent", None):
            return {}
        declared, self.absent = self.absent, {}
        try:
            t = getattr(self, method)(**dict(call, save=False))
        finally:
            self.absent = declared
        return {(r["sample"], r["component"]): (r["label"], r["status"], r["candidates"])
                for _, r in t.iterrows() if r["sample"] in declared}

    def _add_if_allowed(self, table, without):
        """The label table with declared_absent, label_if_allowed, status_if_allowed and candidates_if_allowed (only
        when something is declared absent, so that a table without a declaration is what it was)."""
        if not getattr(self, "absent", None):
            return table
        keys = list(zip(table["sample"], table["component"]))
        table["declared_absent"] = [", ".join(self.absent.get(s, [])) for s, _ in keys]
        for n, column in enumerate(("label_if_allowed", "status_if_allowed", "candidates_if_allowed")):
            table[column] = [without[k][n] if k in without else "" for k in keys]
        return table

    def winners_if_allowed(self):
        """What the Diff, Frequency and Median rules would label in the samples with a declared-absent structure, had
        nothing been declared: {"SI#": {"LV#": {"diff", "frequency", "median"}}}."""
        out = {}
        for sample, runs in getattr(self, "match_results_if_allowed", {}).items():
            out[sample] = {}
            for lv in self.experimental_cols:
                tables = [run[2][run[2]["LV"] == lv] for run in runs]
                first = [str(v) for t in tables for v in t.loc[t["Rank (reciprocal distance)"] == 1, "Structure"]]
                every = pd.concat(tables, ignore_index=True)
                every["SAD Score"] = pd.to_numeric(every["SAD Score"].replace("inf", np.inf))
                medians = every.groupby("Structure")["SAD Score"].median().sort_values(ascending=True)
                best = tables[self.diff_best_index] if getattr(self, "diff_best_index", None) is not None else None
                out[sample][lv] = {
                    "diff": None if best is None else str(best.loc[best["Rank (reciprocal distance)"] == 1, "Structure"].iloc[0]),
                    "frequency": Counter(first).most_common(1)[0][0] if first else None,
                    "median": medians.index[0] if len(medians) else None}
        return out

    def profile_comparison(self, profile_k_step, max_num_peaks=3, ylim=None, line_color=None, show_legend=True, save_path=None):
        base_dir = self._default_figure_save_path if self._default_figure_save_path is not None else (getattr(self, 'run_dir', None) or os.getcwd() if self.global_save else None)
        _eff_save = save_path if save_path is not None else (os.path.join(base_dir, 'profile_comparison') if base_dir is not None else None)
        k_range = []
        for i in range(self.crop[0], self.crop[1], 1):
            k_range.append(profile_k_step*i)

        for lv in range(self.num_comp):
            fig, ax = plt.subplots(1, 1, figsize=(8, 4), dpi=100)
            for i in range(self.num_sub):
                line = self.profile[lv+i*self.num_comp]
                profile_peaks = profile_peak(line=line, 
                                        k_step=profile_k_step, 
                                        crop=self.crop, 
                                        peak_prominence=1E-9, 
                                        max_num_peaks=max_num_peaks)
                if line_color != None:
                    l_color = line_color
                else:
                    l_color = self.color_rep[i+1]
                tmp_ax, = ax.plot(k_range, line[self.crop[0]:self.crop[1]], c=l_color, label="Sub Index %d"%(i+1), linewidth=2)
                shadow_effect = path_effects.withStroke(linewidth=3, foreground='gray')
                tmp_ax.set_path_effects([shadow_effect])
                
                if max_num_peaks != 0:
                    for peak in profile_peaks:
                        ax.axvline(peak, ls=':', lw=1.5, c=l_color, alpha=0.5)
                        if ylim != None: 
                            ax_txt = ax.text(peak, ylim[1]*0.7, "%.3f"%(peak), c=l_color, fontsize=7)
                        else:
                            ax_txt = ax.text(peak, np.max(line[self.crop[0]:self.crop[1]])*0.7, "%.3f"%(peak), c=l_color, fontsize=7)
                        shadow_effect_txt = path_effects.withStroke(linewidth=1, foreground='gray')
                        ax_txt.set_path_effects([shadow_effect_txt])

                if ylim != None:
                    ax.set_ylim(ylim[0], ylim[1])
            
            if show_legend:
                ax.legend()
            fig.suptitle("LV%d"%(lv+1))
            fig.tight_layout()
            if _eff_save is not None:
                os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                base, ext = os.path.splitext(_eff_save)
                if not ext:
                    ext = '.png'
                fig.savefig(f"{base}_profile_comparison_lv_{lv+1}{ext}", bbox_inches='tight')
                plt.close(fig)
            else:
                plt.show()


    def simple_comparsion(self, cif_adr, profile_k_step, max_num_peaks, xrd_k_step, broadening, xrd_peak_prominence, ylim=None, save_path=None):
        base_dir = self._default_figure_save_path if self._default_figure_save_path is not None else (getattr(self, 'run_dir', None) or os.getcwd() if self.global_save else None)
        _eff_save = save_path if save_path is not None else (os.path.join(base_dir, 'simple_comparsion') if base_dir is not None else None)
        k_range = []
        for i in range(self.crop[0], self.crop[1], 1):
            k_range.append(profile_k_step*i)

        k_xrd = np.arange(k_range[0], k_range[-1]+xrd_k_step, xrd_k_step) 

        basename, simul_xrd, xrd_peaks = simul_xrd_peak(cif_adr, k_xrd, broadening, xrd_peak_prominence)

        k = 0
        for i in range(self.num_sub):
            for lv in range(self.num_comp):
                line = self.profile[lv+k]       
                profile_peaks = profile_peak(line=line, 
                                        k_step=profile_k_step, 
                                        crop=self.crop, 
                                        peak_prominence=1E-9, 
                                        max_num_peaks=max_num_peaks)
        
                line = line[self.crop[0]:self.crop[1]].copy()
                line = line / np.max(line)
                fig, ax = plt.subplots(1, 1, figsize=(8, 4), dpi=100)
                ax.plot(k_xrd, simul_xrd, 'k:', label=basename, linewidth=2)
                tmp_ax, = ax.plot(k_range, line, c=self.color_rep[lv+1], label="sub index %d LV%d"%(i+1, lv+1), linewidth=2)
                shadow_effect = path_effects.withStroke(linewidth=3, foreground='gray')
                tmp_ax.set_path_effects([shadow_effect])

                for peak in profile_peaks:
                    ax.axvline(peak, ls=':', lw=1.5, c=self.color_rep[lv+1], alpha=0.5)
                    if ylim != None: 
                        ax_txt = ax.text(peak, ylim[1]*0.7, "%.3f"%(peak), c=self.color_rep[lv+1], fontsize=7)
                    else:
                        ax_txt = ax.text(peak, np.max(line[self.crop[0]:self.crop[1]])*0.7, "%.3f"%(peak), c=self.color_rep[lv+1], fontsize=7)
                    shadow_effect_txt = path_effects.withStroke(linewidth=1, foreground='gray')
                    ax_txt.set_path_effects([shadow_effect_txt])

                for peak in xrd_peaks:
                    ax.axvline(peak, ls=':', lw=1.5, c='black', alpha=0.5)
                    if ylim != None: 
                        ax_txt = ax.text(peak, ylim[1]*0.9, "%.3f"%(peak), c="black", fontsize=7)
                    else:
                        ax_txt = ax.text(peak, 0.9, "%.3f"%(peak), c="black", fontsize=7)
                    shadow_effect_txt = path_effects.withStroke(linewidth=1, foreground='gray')
                    ax_txt.set_path_effects([shadow_effect_txt])                   

                if ylim != None:
                    ax.set_ylim(ylim[0], ylim[1])
                
                ax.legend()
                fig.tight_layout()
                if _eff_save is not None:
                    os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                    base, ext = os.path.splitext(_eff_save)
                    if not ext:
                        ext = '.png'
                    fig.savefig(f"{base}_simple_comparison_sub_{i}_lv_{lv}{ext}", bbox_inches='tight')
                    plt.close(fig)
                else:
                    plt.show()

            k+=self.num_comp        

    @staticmethod
    def _ranked(i, results_mmad_subset, num_good_match):
        """One parameter set's scores of sample i as (the num_good_match best structures of every component, the full
        ranking table); equal scores share a rank."""
        table_data = []
        good_match = []
        for lv_name, ranked_matches in results_mmad_subset.items():
            prev_mmad_score = 0
            prev_rank = 0
            three_kind = 1
            for rm, match in enumerate(ranked_matches):
                same_rank_flag = False
                mmad_score_str = f"{match['mmad_score']:.6f}" if match['mmad_score'] != float('inf') else "inf"

                if rm != 0:
                    if mmad_score_str != "inf" and prev_mmad_score != "inf" and float(mmad_score_str) == float(prev_mmad_score):
                        same_rank_flag = True

                table_data.append({
                    "Sub Index": "SI%d"%(i+1),
                    "LV": lv_name,
                    "Rank (reciprocal distance)": prev_rank if same_rank_flag else rm+1,
                    "Structure": match['simulation'],
                    "SAD Score": mmad_score_str,
                })

                prev_mmad_score = mmad_score_str

                if same_rank_flag:
                    prev_rank = prev_rank
                else:
                    prev_rank = rm+1

                if rm < num_good_match:
                    good_match.append(["SI%d"%(i+1), lv_name, match['simulation'], mmad_score_str])

        df_summary = pd.DataFrame(table_data)
        return good_match, df_summary

    def MMAD_matching(self, profile_step_list, 
                      profile_prominence,
                      max_num_peaks, 
                      xrd_step_list, 
                      xrd_broadening_list, 
                      xrd_prominence_list,
                      num_good_match=1,
                      profile_step_sig_figs=None):
        """profile_step_list: the profile steps (1/Å per index) to screen. Or pass
        profile_step_list=None and profile_step_sig_figs, e.g. [2, 3]: the steps are then the
        file's step (profile_step) rounded to those numbers of significant figures, the same
        rule for every sample."""

        if profile_step_sig_figs is not None:
            if profile_step_list is not None:
                raise ValueError("Give the profile steps either as profile_step_list or as profile_step_sig_figs, not both.")
            if getattr(self, 'profile_step', None) is None:
                raise ValueError("profile_step_sig_figs needs the file's step: pass profile_step to phase_matching_initialization.")
            profile_step_list = steps_by_significant_figures(self.profile_step, profile_step_sig_figs)
            print("profile steps from the file's step %.7g 1/Å at %s significant figures: %s"
                  % (self.profile_step, list(profile_step_sig_figs), profile_step_list))
        elif profile_step_list is None:
            raise ValueError("Give profile_step_list or profile_step_sig_figs.")

        if len(profile_step_list) != len(xrd_step_list):
            raise ValueError("profile_step_list and xrd_step_list must have the same length (one XRD step per profile step)")

        self.matching_settings = {
            "profile_step_list": list(profile_step_list),
            "profile_prominence": profile_prominence,
            "max_num_peaks": max_num_peaks,
            "xrd_step_list": list(xrd_step_list),
            "xrd_broadening_list": list(xrd_broadening_list),
            "xrd_prominence_list": list(xrd_prominence_list),
            "num_good_match": num_good_match,
            "profile_step_sig_figs": None if profile_step_sig_figs is None else list(profile_step_sig_figs),
            "file_profile_step": getattr(self, 'profile_step', None),
        }

        
        results = []
        self.match_results_if_allowed = {}
        k = 0
        for i in range(self.num_sub):
            result_sub = []
            for scale, scale_xrd in zip(profile_step_list, xrd_step_list):
                k_range = []
                for ci in range(self.crop[0], self.crop[1], 1):
                    k_range.append(scale*ci)

                k_xrd = np.arange(k_range[0], k_range[-1]+scale_xrd, scale_xrd)
                for broadening in xrd_broadening_list:
                    for prominence_xrd in xrd_prominence_list:
                        # Find peak positions in the profile data
                        peak_positions = []
                        for lv in range(self.num_comp):
                            line = self.profile[lv+k]
                            peak_positions.append(profile_peak(line=line, 
                                                                k_step=scale, 
                                                                crop=self.crop, 
                                                                peak_prominence=profile_prominence, 
                                                                max_num_peaks=max_num_peaks))

                        # Simulate XRD data and find peak positions (once per setting: every sample shares them)
                        key = (scale, scale_xrd, broadening, prominence_xrd)
                        if not hasattr(self, "_simulated"):
                            self._simulated = {}
                        if key not in self._simulated:
                            basenames = []
                            xrd_peak_list = []
                            simul_xrds = []
                            for adr in self.str_path:
                                basename, simul_xrd, xrd_peaks = simul_xrd_peak(adr=adr, 
                                                                                k_range=k_xrd, 
                                                                                broadening=broadening, 
                                                                                peak_prominence=prominence_xrd)
                                simul_xrds.append(simul_xrd)
                                basenames.append(basename)
                                xrd_peak_list.append(xrd_peaks)
                            self._simulated[key] = (basenames, simul_xrds, xrd_peak_list)
                        basenames, simul_xrds, xrd_peak_list = self._simulated[key]

                        # Sort out the peak position data
                        table_data = {}
                        for lv in range(self.num_comp):
                            table_data["LV%d"%(lv+1)] = pd.Series(peak_positions[lv])
                        for bi, name in enumerate(basenames):
                            table_data[name] = pd.Series(xrd_peak_list[bi])
                        df_data = pd.DataFrame(table_data)

                        # Calculate the mean of minimum absolute differences (MMAD)
                        results_mmad_subset = mmad_score(df_data=df_data, 
                                                        experimental_cols=self.experimental_cols, 
                                                        target_structures=self.target_structures)

                        # Leave only good match results
                        allowed = self._allowed(i)
                        good_match, df_summary = self._ranked(i, {lv: [m for m in ms if m['simulation'] in allowed]
                                                                  for lv, ms in results_mmad_subset.items()}, num_good_match)
                        parameters = [scale, scale_xrd, broadening, prominence_xrd]
                        result_sub.append([parameters, good_match, df_summary])
                        if len(allowed) < len(self.target_structures):   # the ranking had nothing been declared absent
                            self.match_results_if_allowed.setdefault("SI%d" % (i+1), []).append(
                                [parameters, *self._ranked(i, results_mmad_subset, num_good_match)])
            
            results.append(result_sub)
            k += self.num_comp
        
        self.match_results = results

        # the full score table of every parameter set, not only the winners
        def score_table(runs_per_sample):
            tables = []
            for result_sub in runs_per_sample:
                for r_idx, (params, good, df) in enumerate(result_sub):
                    d = df.copy()
                    d.insert(0, "Parameter Set", r_idx + 1)
                    d["Profile Step"], d["XRD Step"], d["Broadening"], d["XRD Prominence"] = params
                    tables.append(d)
            return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
        self.score_table = score_table(results)
        if getattr(self, "run_dir", None):
            self.score_table.to_csv(self.run_path("mmad_scores.csv"), index=False)
            if getattr(self, "_record_depth", 1) <= 1:
                self.run_record.resolve(score_table="mmad_scores.csv", score_rows=len(self.score_table))
            if self.match_results_if_allowed:      # the same scores with the declared-absent structures ranked too
                score_table(self.match_results_if_allowed.values()).to_csv(self.run_path("mmad_scores_if_allowed.csv"), index=False)

    def lookalike_report(self, pairs=None, tolerance=None, broadening=None, xrd_step=None, xrd_prominence=None,
                         profile_prominence=0.01, max_profile_peaks=12, min_intensity=0.05):
        """For each pair of candidate structures, the simulated reflections inside the crop that have no
        partner in the other structure within `tolerance` (default one profile bin), and for each
        component whether its profile has a peak there. Labels are not changed: this shows on which
        reflections a choice between look-alike structures can rest.

        broadening, xrd_step, xrd_prominence: default to the sharpest broadening and finest step used
        in MMAD_matching. min_intensity: reflections weaker than this fraction of the strongest in the
        crop are left out. Saved as lookalike_reflections.csv in the run folder."""
        import io, contextlib
        ms = getattr(self, "matching_settings", {})
        step = getattr(self, "profile_step", None) or (ms.get("profile_step_list") or [None])[0]
        if step is None:
            raise ValueError("No profile step: pass profile_step to phase_matching_initialization or run MMAD_matching first.")
        tolerance = tolerance if tolerance is not None else step
        broadening = broadening if broadening is not None else min(ms.get("xrd_broadening_list", [0.01]))
        xrd_step = xrd_step if xrd_step is not None else min(ms.get("xrd_step_list", [0.0001]))
        xrd_prominence = xrd_prominence if xrd_prominence is not None else (ms.get("xrd_prominence_list") or [0.005])[0]
        q_lo, q_hi = self.crop[0] * step, (self.crop[1] - 1) * step
        k_xrd = np.arange(q_lo, q_hi + xrd_step, xrd_step)
        structures = {}
        with contextlib.redirect_stdout(io.StringIO()):
            for adr in self.str_path:
                name, curve, peaks = simul_xrd_peak(adr, k_xrd, broadening, xrd_prominence)
                if self.target_structures and name not in self.target_structures:
                    continue
                peaks = np.asarray(peaks, dtype=float)
                intensity = np.interp(peaks, k_xrd, curve) if len(peaks) else np.array([])
                if len(peaks):
                    keep = intensity >= min_intensity * intensity.max()
                    structures[name] = (peaks[keep], intensity[keep] / intensity.max())
                else:
                    structures[name] = (peaks, intensity)
            comp_peaks = {}
            k = 0
            for i in range(self.num_sub):
                for lv in range(self.num_comp):
                    comp_peaks["SI%d LV%d" % (i + 1, lv + 1)] = np.asarray(
                        profile_peak(self.profile[k + lv], step, self.crop, profile_prominence, max_profile_peaks))
                k += self.num_comp
        names = list(structures)
        if pairs is None:
            pairs = [(a, b) for n, a in enumerate(names) for b in names[n + 1:]]
        rows = []
        for a, b in pairs:
            for only, other in ((a, b), (b, a)):
                p1, i1 = structures[only]
                p2, _ = structures[other]
                for q, inten in zip(p1, i1):
                    if len(p2) and np.min(np.abs(p2 - q)) <= tolerance:
                        continue
                    row = {"pair": "%s / %s" % (a, b), "only_in": only, "reflection_q": round(float(q), 4),
                           "relative_intensity": round(float(inten), 3)}
                    for comp, peaks in comp_peaks.items():
                        row[comp] = bool(len(peaks) and np.min(np.abs(peaks - q)) <= tolerance)
                    rows.append(row)
        table = pd.DataFrame(rows)
        self.lookalike = table
        self.lookalike_settings = {"tolerance": tolerance, "broadening": broadening, "xrd_step": xrd_step,
                                   "xrd_prominence": xrd_prominence, "profile_prominence": profile_prominence,
                                   "max_profile_peaks": max_profile_peaks, "min_intensity": min_intensity,
                                   "q_range": [q_lo, q_hi], "pairs": [list(p) for p in pairs]}
        if getattr(self, "run_dir", None):
            table.to_csv(self.run_path("lookalike_reflections.csv"), index=False)
            self.run_record.resolve(lookalike_table="lookalike_reflections.csv", **self.lookalike_settings)
        return table

    def lookalike_summary(self, labels=None):
        """Per component and its label: for each other candidate, how many reflections found only in the
        label's structure (against that candidate) the component shows. labels: {"SI1 LV1": structure};
        default: the Frequency winners."""
        if not hasattr(self, "lookalike"):
            raise ValueError("Run lookalike_report first.")
        if labels is None:
            labels = {"%s %s" % (si, lv): w for si, lvs in getattr(self, "frequency_winners", {}).items() for lv, w in lvs.items()}
        rows = []
        for comp, label in labels.items():
            if comp not in self.lookalike.columns:
                continue
            mine = self.lookalike[self.lookalike["only_in"] == label]
            for pair, g in mine.groupby("pair"):
                other = [x for x in pair.split(" / ") if x != label]
                if other and other[0] in getattr(self, "absent", {}).get(comp.split()[0], ()):
                    continue                       # declared absent in this sample: not a structure to tell apart
                seen = g[g[comp]]
                rows.append({"component": comp, "label": label, "against": other[0] if other else "",
                             "reflections_only_in_label": len(g), "seen": len(seen),
                             "seen_q": ", ".join("%.3f" % q for q in seen["reflection_q"])})
        return pd.DataFrame(rows)

    def label_with_margins(self, ring_width=None, au_reference=None, calibration_uncertainty=0.005,
                           position_error="fitted", width_factor=2.0, lookalike_tolerance=None, min_intensity=0.05,
                           seen_prominence=0.01, max_seen_peaks=12, peaks="significant", broadening="measured",
                           significance=SIGNIFICANT, max_peaks=12, scale_bound=0.05, family_tolerance=None,
                           scaled_first_place=None, save=True):
        """Labels that survive the measurement's own uncertainty (see sendepsic.labels for the rule). Today's
        Diff, Frequency and Median rules are not changed.

        peaks: "significant" (default): every peak standing `significance` (5) times the profile's noise above
          its surroundings, up to max_peaks (12); a component with none is "no peak above the noise".
          "matching": the peaks MMAD_matching used (its max_num_peaks most prominent, any height).
        broadening: "measured" (default): each candidate is simulated once per profile step, broadened to the
          component's own peak width (the median full width at half height of its significant peaks, as a
          Gaussian sigma). "screened": under each broadening MMAD_matching screened, as its settings.
          The screen stays for today's rules either way.
        ring_width: the instrument's ring width (1/Å, full width at half height). Or au_reference: the
          session's Au cross-grating folder or CL json(s); the Au scan whose step is closest to the profile
          step is measured (sendepsic.reference.au_ring_width). Neither: the "no crystalline phase" test
          is not applied, and the table says so.
        width_factor: a component with no significant peak narrower than this many ring widths gets
          "no crystalline phase".
        calibration_uncertainty: how far (a fraction) the q-axis may be stretched; default 0.005, the Au
          tolerance; set it to the session's Au spread where known (the radial run's report gives it).
        position_error: "fitted" (each peak's error from the profile's noise), "half_bin", or a number (1/Å).
        lookalike_tolerance: how close two reflections must be to count as one (default one profile bin).
        min_intensity, seen_prominence, max_seen_peaks: the reflections the look-alike check uses (at least
          this fraction of a structure's strongest in the crop; with broadening="measured" the CIF's rings
          themselves, unbroadened, otherwise the peaks simulated at the sharpest screened broadening) and, with
          broadening="screened", the profile peaks that count as seen.
        scale_bound: the q factor of each structure that can come first (data q = factor x CIF q) is fitted
          to the significant peaks within 1 +- scale_bound and reported. Real crystals need not match an ideal
          CIF, so a few percent is expected; so with broadening="measured" the look-alike check lets each
          structure take its own factor within this bound, and a candidate that then explains every significant
          peak about as well as the winner leaves the label undecided. The measured-width simulation covers
          the crop widened by this bound, so reflections just outside the crop are seen.
        scaled_first_place: the first-place test (rule b) also lets each structure take its own q factor within
          the scale bound (labels.scale_to_peaks) before the peak and calibration uncertainty is applied, so a
          CIF a few percent off the data does not lose to an unrelated structure. Default (None): on with
          broadening="measured" (since the fourteenth batch), off with "screened"; False gives the thirteenth
          batch's test.
        family_tolerance: a component whose significant peaks are orders of one reflection, within each
          peak's error plus this (default half a profile bin), is flagged in reflection_family.
        A structure declared absent in a sample (phase_matching_initialization) cannot be its label or a candidate
        there; label_if_allowed says what the label would be without the declaration.
        Saved as labels_with_margins.csv; returns the table."""
        call = {k: v for k, v in locals().items() if k != "self"}
        import io, contextlib
        if not hasattr(self, "match_results"):
            raise ValueError("Run MMAD_matching first: the rule uses the settings it screened.")
        if peaks not in ("significant", "matching"):
            raise ValueError("peaks: 'significant' or 'matching'")
        if broadening not in ("measured", "screened"):
            raise ValueError("broadening: 'measured' or 'screened'")
        if position_error not in ("fitted", "half_bin") and not isinstance(position_error, (int, float)):
            raise ValueError("position_error: 'fitted', 'half_bin' or a number (1/Å)")
        scaled_first = (broadening == "measured") if scaled_first_place is None else bool(scaled_first_place)
        ms = self.matching_settings
        step = getattr(self, "profile_step", None) or ms["profile_step_list"][0]
        tolerance = lookalike_tolerance if lookalike_tolerance is not None else step
        fam_tol = family_tolerance if family_tolerance is not None else 0.5 * step
        au = None
        if ring_width is not None:
            width_source = "declared"
        elif au_reference is not None:
            ref, _ = match_reference(step, read_au_references(au_reference))
            au = au_ring_width(ref["file"])
            ring_width = au["width"]
            width_source = "Au scan %s" % os.path.basename(ref["file"])
        else:
            width_source = "not given: the no-crystalline-phase test is not applied"
        without = self._labels_if_allowed("label_with_margins", call)
        targets = list(self.target_structures)
        screened = [tuple(r[0]) for r in self.match_results[0]]
        if broadening == "screened":
            settings = screened
            if not getattr(self, "_simulated", None):
                raise ValueError("No simulated reflections kept: run MMAD_matching again with this version.")
        else:
            # one setting per profile step (with its XRD step) and XRD prominence; the broadening is measured
            settings = list(dict.fromkeys((p, x, xp) for p, x, _, xp in screened))
        cifs = {os.path.basename(adr).split('.')[0]: adr for adr in self.cif_files}

        # the look-alike check's reflections, at least min_intensity of the structure's strongest in the crop.
        # "measured": the CIF's rings themselves, unbroadened: whether Y has a ring at every peak must not rest on
        # how Y's rings would merge, since that needs Y's other reflections present, and a component's missing
        # reflections are expected (each holds a few reflection families). "screened": the peaks simulated at the
        # sharpest broadening screened (the twelfth batch's check).
        q_lo, q_hi = self.crop[0] * step, (self.crop[1] - 1) * step
        sharp_br, fine_step = min(ms["xrd_broadening_list"]), min(ms["xrd_step_list"])
        k_xrd = np.arange(q_lo, q_hi + fine_step, fine_step)
        strong = {}
        with contextlib.redirect_stdout(io.StringIO()):
            for name, adr in cifs.items():
                if broadening == "measured":
                    pk, inten = cif_rings(adr, q_lo, q_hi)
                else:
                    _, curve, pk = simul_xrd_peak(adr, k_xrd, sharp_br, ms["xrd_prominence_list"][0])
                    pk = np.asarray(pk, dtype=float)
                    inten = np.interp(pk, k_xrd, curve) if len(pk) else np.array([])
                if len(pk):
                    pk = pk[inten >= min_intensity * inten.max()]
                strong[name] = pk

        def at_width(p_step, xrd_step, sigma, xp):
            """Each candidate's simulated peaks at the measured broadening, over the crop widened by scale_bound."""
            lo = self.crop[0] * p_step / (1 + scale_bound)
            hi = (self.crop[1] - 1) * p_step / (1 - scale_bound)
            k = np.arange(lo, hi + xrd_step, xrd_step)
            out = {}
            with contextlib.redirect_stdout(io.StringIO()):
                for name in targets:
                    if name in cifs:
                        out[name] = np.asarray(simul_xrd_peak(cifs[name], k, sigma, xp)[2], dtype=float)
            return out

        def chosen_peaks(line, p_step):
            if peaks == "significant":
                return significant_peaks(line, p_step, self.crop, ms["profile_prominence"], max_peaks, significance)
            return fit_peaks(line, p_step, self.crop, ms["profile_prominence"], ms["max_num_peaks"])

        def errors_of(fp, p_step):
            if position_error == "fitted":
                return fp["q_error"]
            if position_error == "half_bin":
                return np.full(len(fp["q"]), 0.5 * p_step)
            return np.full(len(fp["q"]), float(position_error))

        rows = []
        for i in range(self.num_sub):
            targets = self._allowed(i)            # what this sample can hold
            for lv in range(self.num_comp):
                line = np.asarray(self.profile[i * self.num_comp + lv], dtype=float)
                comp = "LV%d" % (lv + 1)
                row = {"sample": "SI%d" % (i + 1), "sample_name": self.sample_names[i], "component": comp,
                       "fit_id": self.fit_id, "cif_library": self.cif_library_id,
                       "frequency_label": getattr(self, "frequency_winners", {}).get("SI%d" % (i + 1), {}).get(comp)}
                nominal = chosen_peaks(line, step)
                sig_nominal = significant_peaks(line, step, self.crop, ms["profile_prominence"], max_peaks, significance)
                if not len(fit_peaks(line, step, self.crop, ms["profile_prominence"], 1)["q"]):
                    row.update(status="no profile", label="-", candidates="", reason="no peak in the crop (empty profile)")
                    rows.append(row)
                    continue
                family = family_text(sig_nominal["q"], sig_nominal["q_error"], fam_tol)
                row.update(significant_peaks=len(sig_nominal["q"]), reflection_family=family)
                if not len(nominal["q"]) or (broadening == "measured" and not len(sig_nominal["q"])):
                    row.update(status=NO_PEAK, label=NO_PEAK, candidates="",
                               reason="no peak stands %g times the profile's noise above its surroundings" % significance)
                    rows.append(row)
                    continue
                possible, won, margins, nominal_sets, widened, sigmas = set(), {}, [], [], False, []
                for setting in settings:
                    if broadening == "screened":
                        p_step = setting[0]
                        fp = chosen_peaks(line, p_step)
                        names, _, peak_lists = self._simulated[setting]
                        sims = {n: np.asarray(pk, dtype=float) for n, pk in zip(names, peak_lists) if n in targets}
                    else:
                        p_step, xrd_step, xp = setting
                        fp = chosen_peaks(line, p_step)
                        sig = significant_peaks(line, p_step, self.crop, ms["profile_prominence"], max_peaks, significance)
                        sigma = measured_broadening(sig["width"])
                        sigmas.append(sigma)
                        sims = at_width(p_step, xrd_step, sigma, xp)
                    if scaled_first and scale_bound > 0:
                        # each structure at its own best q factor within the scale bound, then the uncertainty test
                        sims, _ = scale_to_peaks(fp["q"], sims, scale_bound)
                    poss, winners, margin = first_place(fp["q"], errors_of(fp, p_step), sims, calibration_uncertainty)
                    possible |= poss
                    nominal_sets.append(frozenset(winners))
                    widened = widened or poss != winners
                    for w in winners:
                        won[w] = won.get(w, 0) + (1 if len(winners) == 1 else 0)
                    margins.append(margin)
                basis = sig_nominal if peaks == "significant" else nominal
                real = basis["significance"] >= significance
                sharpest = float(np.min(basis["width"][real])) if real.any() else np.nan
                crystalline = None if ring_width is None else bool(real.any() and sharpest < width_factor * ring_width)
                lookalikes, own_seen, reason = [], {}, ""
                # which part of the rule fails: (c) the winner is not the same single structure under every setting;
                # (b) within a setting, another structure can come first within the uncertainty
                fails_settings = len(set(nominal_sets)) > 1 or any(len(w) != 1 for w in nominal_sets)
                fails_uncertainty = widened
                fails_lookalike = False
                if crystalline is False:
                    status, candidates = NO_PHASE, set()
                    row["reflection_family"] = ""
                    reason = ("no peak above the noise is narrower than %g ring widths" % width_factor if real.any()
                              else "no peak stands above the profile's noise")
                elif len(possible) == 1:
                    x = next(iter(possible))
                    seen_peaks = fit_peaks(line, step, self.crop, seen_prominence, max_seen_peaks)["q"]
                    blockers = []
                    for y in targets:
                        if y == x:
                            continue
                        if broadening == "measured":
                            # the new rule: X and Y each at their own best q factor within the scale bound. A look-alike
                            # explains every significant peak about as well as X, so no significant peak tells them
                            # apart, and a noise-level bump near one of X's own reflections is no evidence (a large
                            # cell has rings nearly everywhere): every look-alike leaves the label undecided.
                            xs, ys, fx, fy = scaled_pair(nominal["q"], strong.get(x, []), strong.get(y, []), scale_bound)
                            if is_lookalike(nominal["q"], xs, ys, tolerance):
                                lookalikes.append("%s (q factor %.3f; %s %.3f)" % (y, fy, x, fx))
                                blockers.append(y)
                            continue
                        if not is_lookalike(nominal["q"], strong.get(x, []), strong.get(y, []), tolerance):
                            continue
                        lookalikes.append(y)
                        own = own_reflections(strong.get(x, []), strong.get(y, []), tolerance)
                        own_seen[y] = seen(own, seen_peaks, tolerance)
                        if not own_seen[y]:
                            blockers.append(y)
                    if blockers:
                        fails_lookalike = True
                        status, candidates = "undecided", {x} | set(blockers)
                        if broadening == "measured":
                            reason = ("look-alike: %s explain%s every significant peak about as well as %s, each at its own "
                                      "q factor within %g%%" % (", ".join(blockers), "s" if len(blockers) == 1 else "",
                                                                 x, 100 * scale_bound))
                        else:
                            reason = "look-alike: none of %s's own reflections against %s is seen" % (x, ", ".join(blockers))
                    else:
                        status, candidates = "labeled", {x}
                        reason = "first under every setting and within the uncertainty"
                else:
                    status, candidates = "undecided", possible
                    parts = []
                    if fails_settings:
                        parts.append("the winner changes between the %d settings (%s)" % (
                            len(settings), ", ".join("%s %d" % (n, c) for n, c in sorted(won.items(), key=lambda t: (-t[1], t[0])))))
                    if fails_uncertainty:
                        parts.append("another structure can come first within the peak and calibration uncertainty"
                                     + (", each at its own q factor within %g%%" % (100 * scale_bound)
                                        if scaled_first and scale_bound > 0 else ""))
                    reason = "; ".join(parts)
                # the q factor of each structure that can come first, from the significant peaks at the file step
                factors = []
                if status != NO_PHASE and len(sig_nominal["q"]) >= 2:
                    if broadening == "measured":
                        ref_sims = at_width(step, fine_step, measured_broadening(sig_nominal["width"]),
                                            ms["xrd_prominence_list"][0])
                    else:
                        ref_sims = at_width(step, fine_step, sharp_br, ms["xrd_prominence_list"][0])
                    for name in sorted(possible):
                        f, _, at_bound = fit_q_factor(sig_nominal["q"], ref_sims.get(name, []), scale_bound)
                        if np.isfinite(f):
                            factors.append("%s %.3f%s" % (name, f, " (at the bound)" if at_bound else ""))
                finite = [m for m in margins if np.isfinite(m)]
                row.update(status=status, label=label_text(status, candidates, next(iter(candidates)) if candidates else ""),
                           candidates=", ".join(sorted(candidates)), reason=reason, fails_settings=fails_settings,
                           fails_uncertainty=fails_uncertainty, fails_lookalike=fails_lookalike,
                           settings_won="; ".join("%s %d" % (n, c) for n, c in sorted(won.items(), key=lambda t: (-t[1], t[0]))),
                           settings=len(settings),
                           margin=float(min(finite)) if len(finite) == len(margins) and finite else np.nan,
                           broadening=", ".join("%.4f" % s for s in sigmas) if sigmas else "screened",
                           q_factor="; ".join(factors),
                           peaks_q=", ".join("%.4f" % q for q in nominal["q"]),
                           peaks_error=", ".join("%.4f" % e for e in nominal["q_error"]),
                           peaks_width=", ".join("%.4f" % w for w in nominal["width"]),
                           peaks_significance=", ".join("%.0f" % v for v in nominal["significance"]),
                           sharpest_width=sharpest, ring_width=ring_width, lookalikes=", ".join(lookalikes),
                           own_reflections_seen="; ".join("against %s: %s" % (y, ", ".join("%.3f" % q for q in v) or "none")
                                                          for y, v in own_seen.items()))
                rows.append(row)
        table = self._add_if_allowed(pd.DataFrame(rows), without)
        self.margin_labels = table
        self.margin_settings = {"peaks": peaks, "broadening": broadening, "significance": significance,
                                "max_peaks": max_peaks, "settings": len(settings),
                                "ring_width": ring_width, "ring_width_source": width_source, "width_factor": width_factor,
                                "calibration_uncertainty": calibration_uncertainty, "position_error": position_error,
                                "lookalike_tolerance": tolerance, "min_intensity": min_intensity,
                                "seen_prominence": seen_prominence, "max_seen_peaks": max_seen_peaks,
                                "scale_bound": scale_bound, "family_tolerance": fam_tol,
                                "scaled_first_place": scaled_first,
                                "au_rings": None if au is None else au["rings"], "cif_library": self.cif_library_id}
        if save and getattr(self, "run_dir", None):
            table.to_csv(self.run_path("labels_with_margins.csv"), index=False)
            if getattr(self, "_record_depth", 1) <= 1:
                counts = table["status"].value_counts().to_dict()
                self.run_record.resolve(labels_table="labels_with_margins.csv", status_counts=counts, **self.margin_settings)
        return table

    def label_together(self, num_peaks=3, prominence=None, significance=SIGNIFICANT, max_peaks=12, scale_bound=0.05,
                       calibration_uncertainty=0.005, chance_limit=0.05, min_rings=3, min_intensity=0.02,
                       ring_width=None, au_reference=None, width_factor=2.0, draws=RANDOM_DRAWS, seed=0, save=True,
                       borderline_factor=2.0):
        """Labels that read all components of a sample together (see sendepsic.labels.read_together for the rule).
        The Diff, Frequency and Median rules and label_with_margins are not changed.

        num_peaks, prominence: the peaks of each component: its num_peaks (3) most prominent ones, and every
          further clear peak up to max_peaks. prominence is find_peaks' threshold on the profile divided by its
          maximum; None takes the one MMAD_matching used, or 1e-8. A clear peak stands `significance` (5) noise
          levels above its surroundings. Weak peaks count as evidence for a structure. The clear ones among the
          num_peaks most prominent decide the component's label; any other peak off the rings is only reported.
        scale_bound: one q factor per structure (data q = factor x CIF q), shared by all components of the sample,
          within 1 +- scale_bound.
        calibration_uncertainty: a peak lies on a ring within its own position error and this fraction of q.
        chance_limit: a structure is accepted when random rings would be explained as well in at most this share
          of the draws, counting every structure tried. Each structure is tested on all rings and on the clear ones
          alone, and both tries count.
        min_rings: the fewest distinct rings of the sample an accepted structure must explain. Two rings do not
          identify a structure.
        min_intensity: the CIF's rings used: at least this fraction of its strongest in the crop. A component holds one or
          a few reflection families, so a weak ring can be its main one (alpha-FAPbI3's {211} is 4% of the strongest).
        ring_width, au_reference, width_factor: as in label_with_margins ("no crystalline phase"); where the ring
          width is known, a single peak at least width_factor times as broad is left out too.
        draws, seed: the random ring sets.
        Leading phase (sendepsic.labels.leading_phase): every component the rule reads also gets the phase that
          leads for it, whatever its label: leading_phase, runner_up, lead (its ring evidence over the runner-up's;
          for the labeled and the undecided between candidates) and leading_chance (how often random rings do as
          well as it). The label is not changed: an undecided component stays undecided whatever its lead.
        borderline_factor: a label is borderline when it changes with the chance limit divided or multiplied by this
          factor (2: with 5%, at 2.5% or 10%). The column borderline says what it would be there; empty = the same label
          at all three. Such a label can change between two measurements of the same film. None or 1 leaves it out.
        At the q-factor limit (sendepsic.labels.beyond_limit): the column limit_note names a structure whose rings fit
          only at or beyond 1 +- scale_bound (looked for up to twice as far), for the components concerned. The table of
          tests says it for every structure (at_limit, beyond_*). Neither column changes a label.
        A structure declared absent in a sample (phase_matching_initialization) is not tested there, so it is neither its
        label nor its leading phase; label_if_allowed says what the label would be without the declaration.
        Saved as labels_together.csv, with every structure's test in labels_together_tests.csv; returns the table."""
        call = {k: v for k, v in locals().items() if k != "self"}
        import contextlib, io
        if not hasattr(self, "profile") or not hasattr(self, "cif_files"):
            raise ValueError("Run phase_matching_initialization first.")
        ms = getattr(self, "matching_settings", None) or {}
        step = getattr(self, "profile_step", None) or (ms.get("profile_step_list") or [None])[0]
        if step is None:
            raise ValueError("No profile step: give profile_step to phase_matching_initialization.")
        if num_peaks < 1 or min_rings < 1:
            raise ValueError("num_peaks and min_rings must be at least 1.")
        if prominence is None:
            prominence = ms.get("profile_prominence", 1e-8)
        if ring_width is not None:
            width_source = "declared"
        elif au_reference is not None:
            ref, _ = match_reference(step, read_au_references(au_reference))
            ring_width = au_ring_width(ref["file"])["width"]
            width_source = "Au scan %s" % os.path.basename(ref["file"])
        else:
            width_source = "not given: the no-crystalline-phase test is not applied"
        q_lo, q_hi = self.crop[0] * step, (self.crop[1] - 1) * step
        cifs = {os.path.basename(adr).split('.')[0]: adr for adr in self.cif_files}
        reflections, wide_reflections = {}, {}    # the CIFs' rings within the q-factor limit, and within twice the limit
        with contextlib.redirect_stdout(io.StringIO()):
            for name in self.target_structures:
                if name not in cifs:
                    continue
                for bound, out in ((scale_bound, reflections), (2 * scale_bound, wide_reflections)):
                    q, inten = cif_rings(cifs[name], q_lo / (1 + bound), q_hi / (1 - bound))
                    inside = (q >= q_lo) & (q <= q_hi)
                    if inside.any():
                        out[name] = q[inten >= min_intensity * inten[inside].max()]
        if not reflections:
            raise ValueError("None of the candidate structures has a ring in the crop.")

        without = self._labels_if_allowed("label_together", call)
        rows, tests, notes, in_library = [], [], [], reflections
        for i in range(self.num_sub):
            reflections = {n: r for n, r in in_library.items() if n in self._allowed(i)}
            if not reflections:
                raise ValueError("No candidate structure left with a ring in the crop for %s." % self.sample_names[i])
            sample, sample_name = "SI%d" % (i + 1), self.sample_names[i]
            mine, comps = [], {}
            for lv in range(self.num_comp):
                line = np.asarray(self.profile[i * self.num_comp + lv], dtype=float)
                comp = "LV%d" % (lv + 1)
                row = {"sample": sample, "sample_name": sample_name, "component": comp, "fit_id": self.fit_id,
                       "cif_library": self.cif_library_id,
                       "frequency_label": getattr(self, "frequency_winners", {}).get(sample, {}).get(comp)}
                mine.append(row)
                fp = component_peaks(line, step, self.crop, prominence, num_peaks, max_peaks, significance)
                if not len(fp["q"]):
                    row.update(status="no profile", label="-", candidates="", reason="no peak in the crop (empty profile)")
                    continue
                clear = fp["clear"]
                row.update(peaks=len(clear), clear_peaks=int(clear.sum()),
                           peaks_q=", ".join("%.4f" % v for v in fp["q"]),
                           peaks_error=", ".join("%.4f" % v for v in fp["q_error"]),
                           peaks_significance=", ".join("%.1f" % v for v in fp["significance"]))
                if not clear.any():
                    row.update(status=NO_PEAK, label=NO_PEAK, candidates="",
                               reason="no peak stands %g times the profile's noise above its surroundings" % significance)
                elif ring_width is not None and fp["width"][clear].min() >= width_factor * ring_width:
                    row.update(status=NO_PHASE, label=NO_PHASE, candidates="",
                               reason="no clear peak is narrower than %g ring widths" % width_factor)
                else:
                    if ring_width is not None:     # a broad hump of the background is no ring
                        sharp = fp["width"] < width_factor * ring_width
                        fp = {k: v[sharp] for k, v in fp.items()}
                    comps[comp] = fp
            known = {}
            read = lambda limit: read_together(comps, reflections, (q_lo + step, q_hi - step), step, scale_bound,
                                               calibration_uncertainty, limit, min_rings, draws, seed, known)
            found, rounds, accepted = read(chance_limit)
            other_limits = {} if borderline_factor in (None, 1) else {
                limit: read(limit)[0] for limit in (chance_limit / borderline_factor, min(chance_limit * borderline_factor, 1.0))}
            beyond = beyond_limit(rounds, wide_reflections, (q_lo + step, q_hi - step), step, scale_bound,
                                  calibration_uncertainty, chance_limit, min_rings, draws, seed)
            notes += ["%s: %s" % (sample_name, limit_text(name, b, scale_bound)) for name, b in beyond.items()]
            for n, info in enumerate(rounds):
                for name, t in sorted(info["tests"].items(), key=lambda kv: (kv[1]["chance_all"], kv[1]["chance"])):
                    tests.append({"sample": sample, "sample_name": sample_name, "fit_id": self.fit_id, "round": n + 1,
                                  "structure": name, "cif_rings": len(reflections[name]), "rings": t["of"],
                                  "explained": t["explained"], "q_factor": t["factor"], "chance": t["chance"],
                                  "chance_all": t["chance_all"],
                                  "explained_q": ", ".join("%.4f" % v for v in np.sort(info["rings"][t["on"]])),
                                  "accepted": name == info["accepted"], "also_fits": name in info.get("rivals", []),
                                  "ratio": t.get("ratio", np.nan),
                                  "at_limit": scale_bound > 0 and abs(t["factor"] - 1) > scale_bound - FACTOR_STEP / 2})
                    b = beyond.get(name)
                    if b is not None and (name == info["accepted"] if b["accepted"] else n == len(rounds) - 1):
                        tests[-1].update(beyond_q_factor=b["factor"], beyond_explained=b["explained"], beyond_chance=b["chance"])
            for row in mine:
                if row["component"] not in comps:
                    continue
                r, fp = found[row["component"]], comps[row["component"]]
                row["borderline"] = borderline_text(r, {limit: o[row["component"]] for limit, o in other_limits.items()})
                row["limit_note"] = "; ".join(
                    limit_text(name, b, scale_bound) for name, b in beyond.items()
                    if (name == r["structure"] if b["accepted"] else r["structure"] is None and b["beats_chance"] and
                        holds_peaks(fp, wide_reflections[name], b["factor"], calibration_uncertainty)))
                if r["structure"] is None:
                    closest = []
                    for name, f in accepted:
                        on = on_rings(fp["q"], fp["q_error"], reflections[name], f, calibration_uncertainty)
                        off = fp["q"][fp["decides"] & ~on]
                        closest.append("%s leaves its clear peak%s at %s 1/Å" % (
                            name, "" if len(off) == 1 else "s", ", ".join("%.4f" % v for v in off)))
                    last = next((x["reason"] for x in reversed(rounds) if x["reason"]), "")
                    status = NOT_EXPLAINED if accepted else "undecided"
                    row.update(status=status, label=status if accepted else no_structure_text(rounds),
                               candidates="", reason="; ".join(closest + ([last] if last else [])))
                    continue
                info = rounds[r["round"] - 1]
                t = info["tests"][r["structure"]]
                on = on_rings(fp["q"], fp["q_error"], reflections[r["structure"]], r["factor"], calibration_uncertainty)
                names = [r["structure"]] + list(r["rivals"])
                why = ["%s explains %d of the sample's %d distinct rings%s at one q factor of %.3f; random rings do as well in %s of "
                       "the draws" % (r["structure"], t["explained"], t["of"], "" if t["of"] == len(info["rings"]) else " with a clear peak", r["factor"],
                                      "under 0.1%" if t["chance_all"] < 0.001 else "%.1f%%" % (100 * t["chance_all"]))]
                if r["rivals"]:
                    why.append("%s explain%s it about as well" % (" and ".join(r["rivals"]), "s" if len(r["rivals"]) == 1 else ""))
                off = fp["q"][~on]
                if len(off):
                    why.append("smaller peak%s off its rings: %s 1/Å" % ("" if len(off) == 1 else "s", ", ".join("%.4f" % v for v in off)))
                status = "undecided" if r["rivals"] else "labeled"
                label = label_text(status, names, r["structure"])
                row.update(status=status, label=label, candidates=", ".join(sorted(names)), reason="; ".join(why),
                           q_factor=r["factor"], peaks_on_rings=int(on.sum()), own_chance=r["own_chance"],
                           sample_rings=t["of"], rings_explained=t["explained"], chance=t["chance_all"],
                           round=r["round"])
            for row in mine:                      # the leading phase, beside the label (which it does not change)
                if row["component"] in comps:
                    row.update(leading_phase(comps[row["component"]], found[row["component"]], rounds, reflections,
                                             calibration_uncertainty))
                    if not row["leading_phase"]:
                        row["reason"] = "; ".join([x for x in (row.get("reason"), "no leading phase: no candidate holds its "
                                                               "deciding peaks at the sample's shared q factors") if x])
            rows += mine
        columns = ["sample", "sample_name", "component", "fit_id", "cif_library", "frequency_label", "status", "label",
                   "candidates", "leading_phase", "runner_up", "lead", "leading_chance", "reason", "q_factor", "peaks", "clear_peaks", "peaks_on_rings", "own_chance",
                   "rings_explained", "sample_rings", "chance", "round", "peaks_q", "peaks_error", "peaks_significance",
                   "borderline", "limit_note"]
        table = self._add_if_allowed(pd.DataFrame(rows, columns=columns), without)
        self.together_labels = table
        self.together_tests = pd.DataFrame(tests, columns=[
            "sample", "sample_name", "fit_id", "round", "structure", "cif_rings", "rings", "explained", "q_factor", "chance",
            "chance_all", "explained_q", "accepted", "also_fits", "ratio", "at_limit", "beyond_q_factor", "beyond_explained",
            "beyond_chance"])
        self.together_limit_notes = notes
        self.together_settings = {"num_peaks": num_peaks, "prominence": prominence, "significance": significance,
                                  "max_peaks": max_peaks, "scale_bound": scale_bound,
                                  "calibration_uncertainty": calibration_uncertainty, "chance_limit": chance_limit,
                                  "min_rings": min_rings, "min_intensity": min_intensity,
                                  "ring_width": ring_width, "ring_width_source": width_source, "width_factor": width_factor,
                                  "draws": draws, "seed": seed, "cif_library": self.cif_library_id,
                                  "borderline_factor": borderline_factor}
        if save:
            for note in notes:
                print("At the q-factor limit, " + note)
            hanging = table[table["borderline"].fillna("").astype(str) != ""]
            if len(hanging):
                print("Borderline labels (another label with the chance limit divided or multiplied by %g): %s" % (
                    borderline_factor, ", ".join("%s %s" % (r["sample_name"], r["component"]) for _, r in hanging.iterrows())))
        if save and getattr(self, "run_dir", None):
            table.to_csv(self.run_path("labels_together.csv"), index=False)
            self.together_tests.to_csv(self.run_path("labels_together_tests.csv"), index=False)
            if getattr(self, "_record_depth", 1) <= 1:
                self.run_record.resolve(labels_table="labels_together.csv", tests_table="labels_together_tests.csv",
                                        status_counts=table["status"].value_counts().to_dict(), **self.together_settings)
        return table

    def control_report(self, control=None, absent=None, label_rule="margins", save=True):
        """On declared control sample(s), every component whose label, or the structures that can come first,
        include a structure declared absent there; with today's Frequency label beside it.
        control: sample name(s) (sample_names) or "SI#" label(s); absent: structure name(s). label_rule: "margins"
        (label_with_margins) or "together" (label_together).
        Without control and absent, the declaration given to phase_matching_initialization is used. Where a sample has
        that declaration, the report shows what the rules would say without it (today_label, label, candidates), how
        often the absent structure would have been named, and label_now, the label with the declaration."""
        table_of = {"margins": ("margin_labels", "label_with_margins"), "together": ("together_labels", "label_together")}
        if label_rule not in table_of:
            raise ValueError("label_rule: 'margins' or 'together'")
        if not hasattr(self, table_of[label_rule][0]):
            raise ValueError("Run %s first." % table_of[label_rule][1])
        declared = getattr(self, "absent", {})
        if control is None and absent is None:
            if not declared:
                raise ValueError("Give control and absent, or declare absent structures in phase_matching_initialization.")
            control = list(declared)
        elif control is None or absent is None:
            raise ValueError("Give both control and absent, or neither (the declaration is used then).")
        control = [control] if isinstance(control, str) else list(control)
        given = None if absent is None else [absent] if isinstance(absent, str) else list(absent)
        t = getattr(self, table_of[label_rule][0])
        unknown = [c for c in control if c not in set(t["sample"]) | set(t["sample_name"])]
        if unknown:
            raise ValueError("unknown control sample(s) %s; the samples are %s" % (unknown, list(t["sample_name"].unique())))
        mine = t[t["sample"].isin(control) | t["sample_name"].isin(control)]
        undeclared = self.winners_if_allowed()
        rows = []
        for _, r in mine.iterrows():
            gone = given if given is not None else declared.get(r["sample"], [])
            without = r["sample"] in declared and "label_if_allowed" in t.columns
            of = (lambda c: r[c + "_if_allowed"]) if without else (lambda c: r.get(c, ""))
            today = undeclared.get(r["sample"], {}).get(r["component"], {}).get("frequency") if without else r.get("frequency_label")
            cands = [c for c in str(of("candidates")).split(", ") if c]
            if today in gone or any(a in cands for a in gone):
                rows.append({"sample": r["sample"], "sample_name": r["sample_name"], "component": r["component"],
                             "today_label": today, "today_label_absent": today in gone, "label": of("label"),
                             "label_absent": of("status") == "labeled" and of("label") in gone,
                             "candidates": of("candidates"), "label_now": r["label"]})
        table = pd.DataFrame(rows, columns=["sample", "sample_name", "component", "today_label", "today_label_absent",
                                            "label", "label_absent", "candidates", "label_now"])
        shown = {n for g in declared.values() for n in g} if given is None else given
        absent = [n for n in self.target_structures if n in shown] or list(shown)
        names = dict(zip(t["sample"], t["sample_name"]))
        control = [names.get(c, c) for c in control]
        self.control_table = table
        self.control_settings = {"control": control, "absent": absent, "label_rule": label_rule,
                                 "components": len(mine), "declared": bool(set(mine["sample"]) & set(declared))}
        if save and getattr(self, "run_dir", None):
            table.to_csv(self.run_path("control_report.csv"), index=False)
            if getattr(self, "_record_depth", 1) <= 1:
                self.run_record.resolve(control_table="control_report.csv", control=control, absent=absent,
                                        today_labels_absent=int(table["today_label_absent"].sum()) if len(table) else 0,
                                        labels_absent=int(table["label_absent"].sum()) if len(table) else 0)
        return table

    def best_match_diff(self):
        """Diff rule: the parameter set with the largest mean gap between the scores of each
        component's ranked structures. One set is chosen for the whole comparison, from the
        gaps of every sample and component together, and applied to every sample."""

        # The set is chosen from the gaps of all candidates, declared absent or not: a declaration in one sample must not
        # change the set, and with it the labels, of the others.
        with_all = getattr(self, "match_results_if_allowed", {})
        self.diffs = []
        self.params = []
        self.matchings = []
        pooled_gaps = None  # per parameter set: the gaps of every sample and component

        for i in range(self.num_sub):
            diffs_sub = []
            params_sub = []
            matchings_sub = []
            gaps_sub = []
            for r, result in enumerate(self.match_results[i]):
                # result = [parameters, good_match, df_summary]; good_match holds the
                # num_good_match best structures of every component, in rank order
                good_match = with_all["SI%d" % (i + 1)][r][1] if "SI%d" % (i + 1) in with_all else result[1]
                diff = []
                for j in range(1, len(good_match)):
                    if good_match[j][1] == good_match[j-1][1]:
                        upper, lower = float(good_match[j][3]), float(good_match[j-1][3])
                        # a structure without simulated peaks scores "inf"; it gives no gap
                        if np.isfinite(upper) and np.isfinite(lower):
                            diff.append(np.abs(upper - lower))

                if diff:
                    diffs_sub.append([np.mean(diff), np.std(diff)])
                else:
                    diffs_sub.append([np.nan, np.nan])
                gaps_sub.append(diff)
                params_sub.append(result[0])
                matchings_sub.append(result[2].values)

            if pooled_gaps is None:
                pooled_gaps = [list(g) for g in gaps_sub]
                first_params = params_sub
            else:
                if len(params_sub) != len(first_params) or not np.allclose(np.asarray(params_sub, dtype=float), np.asarray(first_params, dtype=float)):
                    raise ValueError("The samples were matched with different parameter sets, so one set cannot be chosen for all of them.")
                for r, g in enumerate(gaps_sub):
                    pooled_gaps[r].extend(g)

            self.diffs.append(np.asarray(diffs_sub))
            self.params.append(np.asarray(params_sub))
            self.matchings.append(np.asarray(matchings_sub))

        self.diff_pooled = np.asarray([[np.mean(g), np.std(g)] if g else [np.nan, np.nan] for g in pooled_gaps])
        best_ind = _best_param_index(self.diff_pooled)
        self.diff_best_index = best_ind
        if np.all(np.isnan(self.diff_pooled[:, 0])):
            print("No parameter set gives a score gap: every component needs at least two structures "
                  "with finite scores (num_good_match >= 2). The Diff result below is arbitrary.")

        sort_diff_ind = np.argsort(np.where(np.isnan(self.diff_pooled[:, 0]), -np.inf, self.diff_pooled[:, 0]))
        print("*"*50)
        print("One parameter set for all %d samples, from the gaps of every sample and component"%self.num_sub)
        print("Largest means of differences, all samples together (up to three)")
        print(*[self.diff_pooled[ind] for ind in sort_diff_ind[::-1][:3]])
        print("Parameters (profile step size, xrd step size, broadening, xrd peak prominence)")
        print(self.params[0][best_ind])
        print("*"*50)

        for i in range(self.num_sub):
            print("*"*50)
            print("Matching Result for Sub Index %d"%(i+1))
            print("*"*50)
            best_diff, best_match_result = self.diffs[i][best_ind], self.matchings[i][best_ind]

            print("Mean of MMAD differences between phases in this sample, at the chosen set")
            print(best_diff)
            print("\n")
            print("Full MMAD scores")
            print(best_match_result)
            print("\n")
            print("Best Match")
            for k in range(0, len(best_match_result), len(self._allowed(i))):
                print(best_match_result[k])

            print("*"*50)
            print("*"*50)

    def _diff_best_index(self, i):
        """The Diff rule's parameter set: the one shared by all samples."""
        if getattr(self, 'diff_best_index', None) is not None:
            return self.diff_best_index
        return _best_param_index(self.diffs[i])

    def best_match_median(self):
            print("*"*50)
            print("Median MMAD Score Analysis")
            print("*"*50)

            # Dictionary to store the #1 ranked structures for future use
            self.median_winners = {} 
            self.median_scores = {}

            for i in range(self.num_sub):
                sub_name = f"SI{i+1}"
                self.median_winners[sub_name] = {}
                print(f"\nEvaluating Sub Index {i+1}...")

                all_summaries = [run[2] for run in self.match_results[i]]
                if not all_summaries:
                    continue

                combined_df = pd.concat(all_summaries, ignore_index=True)
                # "inf" = the structure has no simulated peaks in that run. It counts as that run's
                # worst score instead of being skipped, so a structure cannot rank on only the
                # runs where it has peaks (more than half "inf" gives a median of inf).
                combined_df['SAD Score'] = pd.to_numeric(combined_df['SAD Score'].replace('inf', np.inf))
                clean_df = combined_df.dropna(subset=['SAD Score'])

                rank_dict = {}

                for lv in range(self.num_comp):
                    lv_name = f"LV{lv+1}"
                    lv_data = clean_df[clean_df['LV'] == lv_name]

                    if lv_data.empty:
                        continue

                    median_scores = lv_data.groupby('Structure')['SAD Score'].median()
                    ranked_medians = median_scores.sort_values(ascending=True)

                    # Store the absolute best (Rank 1) match for later comparison
                    self.median_winners[sub_name][lv_name] = ranked_medians.index[0]
                    if not hasattr(self, 'median_scores'):
                        self.median_scores = {}
                    if sub_name not in self.median_scores:
                        self.median_scores[sub_name] = {}
                    self.median_scores[sub_name][lv_name] = ranked_medians.to_dict()

                    current_rank = 1
                    for structure, score in ranked_medians.items():
                        if current_rank not in rank_dict:
                            rank_dict[current_rank] = []
                        rank_dict[current_rank].append((lv_name, structure, score))
                        current_rank += 1

                max_rank = max(rank_dict.keys()) if rank_dict else 0
                for r in range(1, max_rank + 1):
                    if r in rank_dict:
                        print(f"\n--- Rank {r} ---")
                        for lv_name, structure, score in rank_dict[r]:
                            print(f"{lv_name}: {structure} (Median Score: {score:.6f})")

    def best_match_frequency(self):
            
            # Dictionary to store the #1 ranked structures for future use
            self.frequency_winners = {} 
            self.frequency_counts = {}

            for i in range(self.num_sub):
                sub_name = f"SI{i+1}"
                self.frequency_winners[sub_name] = {}

                # full ranking tables of every parameter set (does not need best_match_diff)
                matchings_i = np.asarray([run[2].values for run in self.match_results[i]])
                ind = np.where(matchings_i == 1)
                print("*"*50)
                print("Matching Result for Sub Index %d"%(i+1))
                print("Best result in terms of frequency")
                print("*"*50)
                
                for lv in range(self.num_comp):
                    lv_name = f"LV{lv+1}"
                    temp_sort = matchings_i[ind[0], ind[1]]
                    ind_lv = np.where(temp_sort == lv_name)
                    
                    count = Counter(temp_sort[ind_lv[0]][:, 3])
                    
                    if count:
                        # Store the absolute best match 
                        best_structure = count.most_common(1)[0][0]
                        self.frequency_winners[sub_name][lv_name] = best_structure
                        if not hasattr(self, 'frequency_counts'):
                            self.frequency_counts = {}
                        if sub_name not in self.frequency_counts:
                            self.frequency_counts[sub_name] = {}
                        self.frequency_counts[sub_name][lv_name] = dict(count)
                    
                    print(f"Sub Index {i+1} {lv_name}", count.most_common(3))
                print("*"*50)
                print("*"*50)


    def _absent_lines(self):
        """Per sample with a declared-absent structure: how many components each of the three rules would have given it."""
        lines, undeclared = [], self.winners_if_allowed()
        for sample, gone in getattr(self, "absent", {}).items():
            line = "%s: declared absent %s" % (self.sample_names[int(sample[2:]) - 1], ", ".join(gone))
            lvs = undeclared.get(sample, {})
            if lvs:
                line += ". Without the declaration it would be the label of " + ", ".join(
                    "%d (%s)" % (sum(w[rule] in gone for w in lvs.values()), rule.capitalize())
                    for rule in ("diff", "frequency", "median") if any(w[rule] is not None for w in lvs.values())
                ) + " of %d components" % len(lvs)
            lines.append(line)
        if 0 < len(lines) < self.num_sub:
            others = [n for i, n in enumerate(self.sample_names) if "SI%d" % (i + 1) not in self.absent]
            line = ("%s may still get these labels, so a different label there can come from the declaration alone: compare "
                    "them by the label without it" % ", ".join(others))
            same, total = 0, 0
            for sample, lvs in undeclared.items():       # labels that part only because of the declaration
                for lv, w in lvs.items():
                    named = self.frequency_winners.get(sample, {}).get(lv) if hasattr(self, "frequency_winners") else None
                    if w["frequency"] in self.absent[sample] and named is not None:
                        total += 1
                        same += any(self.frequency_winners.get("SI%d" % (i + 1), {}).get(lv) == w["frequency"]
                                    for i, n in enumerate(self.sample_names) if n in others)
            if total:
                line += (". For the Frequency rule that is the case for %d of the %d labels the declaration changed: another sample "
                         "keeps the declared-absent label for the same component" % (same, total))
            lines.append(line)
        return lines

    def compare_all_methods(self):
        print("\n" + "*"*70)
        print("Comprehensive Match Summary (Diff vs. Frequency vs. Median)")
        print("*"*70)

        if not hasattr(self, 'matchings') or not self.matchings:
            print("Error: Please run best_match_diff() first.")
            return
            
        if not hasattr(self, 'frequency_winners') or not hasattr(self, 'median_winners'):
            print("Error: Please run both best_match_frequency() and best_match_median() first.")
            return

        summary_data = []

        for i in range(self.num_sub):
            sub_name = f"SI{i+1}"
            
            # Reconstruct the best match result array from the diff method's stored variables
            diffs_sub = self.diffs[i]
            matchings_sub = self.matchings[i]
            best_diff_match_result = matchings_sub[self._diff_best_index(i)]

            for lv in range(self.num_comp):
                lv_name = f"LV{lv+1}"
                
                # 1. Extract Diff Winner
                diff_winner = "N/A"
                for row in best_diff_match_result:
                    if row[1] == lv_name and row[2] == 1:
                        diff_winner = row[3]
                        break

                # 2. Extract Frequency Winner from the newly stored dictionary
                freq_winner = self.frequency_winners.get(sub_name, {}).get(lv_name, "N/A")

                # 3. Extract Median Winner from the newly stored dictionary
                median_winner = self.median_winners.get(sub_name, {}).get(lv_name, "N/A")

                summary_data.append({
                    "Sub Index": sub_name,
                    "LV": lv_name,
                    "Diff Winner": diff_winner,
                    "Frequency Winner": freq_winner,
                    "Median Winner": median_winner
                })

        # Display the final comparative table
        if summary_data:
            summary_df = pd.DataFrame(summary_data)
            summary_df.set_index(['Sub Index', 'LV'], inplace=True)
            print("\n")
            print(summary_df.to_string())
            for line in self._absent_lines():
                print(line)
            print("\n" + "*"*70)
        else:
            print("No valid data found to summarize.")


    def neighbor_phase_initialization(self, pkl_adr):
        print(pkl_adr)

        with open(pkl_adr, "rb") as f:
            run_object = pickle.load(f)
            
        print(run_object.keys())

        self.pos_lv_pixel_split = run_object["pos_lv_pixel_split"]

        small_area_split = []
        for i in range(len(self.pos_lv_pixel_split)):
            sub_data = self.pos_lv_pixel_split[i]
            small_area_sub = []
            for j in range(len(sub_data)):
                indv_data = sub_data[j]
                small_area_indv = []
                for lv in range(len(indv_data)):
                    # files written before the sub-index names call the entries 'nominal_LV#'
                    name = 'sub_index_%d_LV%d'%(i+1, lv+1)
                    lv_data = indv_data[name if name in indv_data else 'nominal_LV%d'%(lv+1)]
                    small_area_lv = []
                    # print(len(lv_data))
                    for cluster in lv_data:
                        small_area_lv.append(len(cluster))
                    small_area_indv.append(small_area_lv)
                small_area_sub.append(small_area_indv)
            small_area_split.append(small_area_sub)

        self.small_area_split = small_area_split

        self.centroid_lv_split = run_object["centroid_lv_split"]

        table_data = []
        skipped = 0
        for i in range(len(self.centroid_lv_split)):
            sub_centroid = self.centroid_lv_split[i]
            for j in range(len(sub_centroid)):
                indv_centroid = sub_centroid[j]
                for lv in range(len(indv_centroid)):
                    lv_centroid = indv_centroid[lv]
                    for k, ct in enumerate(lv_centroid):
                        try:
                            table_data.append({
                            "Sub Index": i+1,
                            "Data Index": j+1,
                            "LV": lv+1,
                            "Centroid Y": ct[0],
                            "Centroid X": ct[1],
                            "Area": small_area_split[i][j][lv][k]    
                            })
                        except (IndexError, TypeError):
                            skipped += 1

        self.df_summary = pd.DataFrame(table_data)
        if skipped:
            print(f"Warning: {skipped} centroids have no matching area entry and were left out of the neighbor table.")
        if len(self.df_summary) > 0:
            n_empty = int(np.sum(self.df_summary["Area"].values == 0))
            if n_empty:
                print(f"Warning: {n_empty} of {len(self.df_summary)} areas have no pixels in this file "
                      "(their outline could not be filled, or they were cut as too large, when it was written). "
                      "They stay in the neighbor table with area 0.")

    def area_analysis(self):
        label_list = np.unique(self.df_summary['LV'].values)
        label_list = np.sort(label_list)

        mean_areas = []
        std_areas = []
        total_areas = []
        sub_index_list = np.unique(self.df_summary['Sub Index'].values)
        sub_index_list = np.sort(sub_index_list)
        
        for sub_index in sub_index_list:
            mean_area_sub = []
            std_area_sub = []
            total_area_sub = []
            for label in label_list:            
                area = self.df_summary[self.df_summary['LV'] == label]
                area = area[area["Sub Index"] == sub_index]["Area"].values
                # a component with no areas in this sample has no mean or spread
                mean_area_sub.append(np.mean(area) if len(area) > 0 else np.nan)
                std_area_sub.append(np.std(area) if len(area) > 0 else np.nan)
                total_area_sub.append(np.sum(area))

            mean_areas.append(mean_area_sub)
            total_areas.append(total_area_sub)
            std_areas.append(std_area_sub)

        self.mean_areas = np.asarray(mean_areas)
        # print(self.mean_areas.shape)
        self.std_areas = np.asarray(std_areas)
        # print(self.std_areas.shape)
        self.total_areas = np.asarray(total_areas)
        # print(self.total_areas.shape)

        print("Cluster Size and Area Information")
        for s, sub_index in enumerate(sub_index_list):
            print("Subfolder Index: %d"%(sub_index))
            print("LV\tMean\tSTD\tTotal\tPercentage")
            for i, label in enumerate(label_list):
                mean_text = f"{int(mean_areas[s][i])}" if np.isfinite(mean_areas[s][i]) else "-"
                total_sum = np.sum(total_areas[s])
                pct = total_areas[s][i]*100/total_sum if total_sum > 0 else 0.0
                print(f"{label}\t{mean_text}\t{std_areas[s][i]:.2f}\t{int(total_areas[s][i])}\t{pct:.1f}")

    def closest_neighbor_analysis(self, prox_neighbors=3, plot_result=False, save_path=None, max_neighbors=5):
        """Shares of each component's nearest areas (prox_neighbors per area; up to max_neighbors
        are listed in neighbor_data). Raw shares depend on how many areas each component has, so
        each count is also divided by the count expected if areas were placed at random with the
        same numbers per component in each scan: 1 = random, above 1 = found together more often.
        Same-component neighbors are reported apart, as the diagonal share."""
        if prox_neighbors > max_neighbors:
            raise ValueError("prox_neighbors (%d) cannot exceed max_neighbors (%d)" % (prox_neighbors, max_neighbors))
        base_dir = self._default_figure_save_path if self._default_figure_save_path is not None else (getattr(self, 'run_dir', None) or os.getcwd() if self.global_save else None)
        _eff_save = save_path if save_path is not None else (os.path.join(base_dir, 'closest_neighbor_analysis') if base_dir is not None else None)
        self.df_summary['ID'] = range(len(self.df_summary))
        
        # Trackers for global and sub-index levels
        global_lv_neighborhoods = defaultdict(list)
        sub_lv_neighborhoods = defaultdict(lambda: defaultdict(list))
        
        neighbor_data = []
        all_lvs = sorted(list(set(self.df_summary['LV'])))
        # counts expected under random placement, accumulated like the observed counts
        global_expected = defaultdict(lambda: defaultdict(float))
        sub_expected = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))

        grouped = self.df_summary.groupby(['Sub Index', 'Data Index'])

        for name, group in grouped:
            if len(group) <= 1:
                continue

            # Extract the Sub Index from the groupby tuple
            sub_index = name[0]

            coordinates = group[['Centroid X', 'Centroid Y']].values
            distance_matrix = squareform(pdist(coordinates, 'euclidean'))
            lv_counts = group['LV'].value_counts().to_dict()
            n_areas = len(group)
            
            for i in range(len(group)):
                distances = distance_matrix[i]
                sorted_indices = np.argsort(distances)
                
                num_neighbors = min(max_neighbors, len(group) - 1)
                closest_indices = sorted_indices[1:1+num_neighbors]
                
                source_centroid = group.iloc[i]
                source_lv = source_centroid['LV']

                # --- Data collection for CSV output ---
                for rank, neighbor_index in enumerate(closest_indices, 1):
                    neighbor = group.iloc[neighbor_index]
                    distance = distances[neighbor_index]
                    neighbor_data.append({
                        'Source_ID': source_centroid['ID'], 'Source_LV': source_centroid['LV'],
                        'Source_X': source_centroid['Centroid X'], 'Source_Y': source_centroid['Centroid Y'],
                        'Neighbor_Rank': rank, 'Neighbor_ID': neighbor['ID'], 'Neighbor_LV': neighbor['LV'],
                        'Neighbor_X': neighbor['Centroid X'], 'Neighbor_Y': neighbor['Centroid Y'],
                        'Distance': distance
                    })
                
                # --- Counts expected if this scan's areas were placed at random ---
                k_counted = len(closest_indices[:prox_neighbors])
                for n_lv in all_lvs:
                    others = lv_counts.get(n_lv, 0) - (1 if n_lv == source_lv else 0)
                    expected = k_counted * others / (n_areas - 1)
                    global_expected[source_lv][n_lv] += expected
                    sub_expected[sub_index][source_lv][n_lv] += expected

                # --- Data collection for matrices ---
                for neighbor_index in closest_indices[:prox_neighbors]:
                    neighbor_lv = group.iloc[neighbor_index]['LV']
                    
                    # 1. Append to Global tracker
                    global_lv_neighborhoods[source_lv].append(neighbor_lv)
                    
                    # 2. Append to Sub Index tracker
                    sub_lv_neighborhoods[sub_index][source_lv].append(neighbor_lv)

        # --- Generate DataFrames for summaries ---
        
        # Helper function to build matrices
        def create_matrices(neighborhood_dict):
            h_df = pd.DataFrame(0.0, index=all_lvs, columns=all_lvs)
            p_df = pd.DataFrame(0.0, index=all_lvs, columns=all_lvs)
            for s_lv, neighbors in neighborhood_dict.items():
                total_neighbors = len(neighbors)
                if total_neighbors > 0:
                    counts = pd.Series(neighbors).value_counts()
                    for n_lv, count in counts.items():
                        h_df.loc[s_lv, n_lv] = int(count)
                        p_df.loc[s_lv, n_lv] = (count / total_neighbors * 100)
            return h_df, p_df

        def create_enrichment(h_df, expected_dict):
            e_df = pd.DataFrame(np.nan, index=all_lvs, columns=all_lvs)
            for s_lv in all_lvs:
                for n_lv in all_lvs:
                    expected = expected_dict.get(s_lv, {}).get(n_lv, 0.0)
                    if expected > 0:
                        e_df.loc[s_lv, n_lv] = h_df.loc[s_lv, n_lv] / expected
            return e_df

        # Build Global Matrices
        global_hist_df, global_prox_df = create_matrices(global_lv_neighborhoods)
        global_enrichment_df = create_enrichment(global_hist_df, global_expected)
        
        # Build Sub Index Matrices
        sub_index_histograms = {}
        sub_index_proximities = {}
        sub_index_enrichments = {}
        for sub_idx, neighborhoods in sub_lv_neighborhoods.items():
            h_df, p_df = create_matrices(neighborhoods)
            sub_index_histograms[sub_idx] = h_df
            sub_index_proximities[sub_idx] = p_df
            sub_index_enrichments[sub_idx] = create_enrichment(h_df, sub_expected[sub_idx])

        # --- Generate and display plots ---
        if plot_result or _eff_save is not None:
            print("--- Global Nearest Neighboring Phase ---")
            print("Source LV\tNeighbor LV")
            for i, row in global_prox_df.iterrows():
                values = row.tolist()
                if sum(values) > 0:
                    print("%d\t\t%d" % (i, all_lvs[np.argmax(values)]))

            base, ext = ("", "")
            if _eff_save is not None:
                os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                base, ext = os.path.splitext(_eff_save)
                if not ext:
                    ext = '.png'

            self._plot_heatmap(global_hist_df, "Count", 'Closest Neighbor LV', 'Source LV', 'seismic', title="Global Neighborhood: Count", save_path=f"{base}_global_count{ext}" if _eff_save else None)
            self._plot_heatmap(global_prox_df, "Percentage (%)", 'Neighbor LV', 'Source LV', 'seismic', title="Global Neighborhood: Percentage", is_percentage=True, save_path=f"{base}_global_percentage{ext}" if _eff_save else None)
            print("--- Observed / random (1 = random placement) ---")
            print(global_enrichment_df.round(2).to_string())
            self._plot_heatmap(global_enrichment_df, "Observed / random", 'Neighbor LV', 'Source LV', 'seismic', title="Global Neighborhood: Observed / Random", is_percentage=True, save_path=f"{base}_global_enrichment{ext}" if _eff_save else None)

            if len(sub_index_histograms) > 1:
                for sub_idx in sub_index_histograms:
                    print(f"--- Nearest Neighboring Phase for Sub Index [{sub_idx}] ---")
                    print("Source LV\tNeighbor LV")
                    for i, row in sub_index_histograms[sub_idx].iterrows():
                        values = row.tolist()
                        if sum(values) > 0:
                            print("%d\t\t%d" % (i, all_lvs[np.argmax(values)]))
                    
                    self._plot_heatmap(
                        sub_index_histograms[sub_idx], "Count", 'Closest Neighbor LV', 'Source LV', 'seismic', 
                        title=f"Sub Index [{sub_idx}]: Count",
                        save_path=f"{base}_sub_{sub_idx}_count{ext}" if _eff_save else None
                    )
                    self._plot_heatmap(
                        sub_index_proximities[sub_idx], "Percentage (%)", 'Neighbor LV', 'Source LV', 'seismic', 
                        title=f"Sub Index [{sub_idx}]: Percentage", is_percentage=True,
                        save_path=f"{base}_sub_{sub_idx}_percentage{ext}" if _eff_save else None
                    )

        self.global_hist_df = global_hist_df
        self.global_prox_df = global_prox_df
        self.sub_index_histograms = sub_index_histograms
        self.sub_index_proximities = sub_index_proximities
        self.global_enrichment_df = global_enrichment_df
        self.sub_index_enrichments = sub_index_enrichments
        self.neighbor_settings = {"prox_neighbors": prox_neighbors, "max_neighbors": max_neighbors}

        return global_hist_df, global_prox_df, sub_index_histograms, sub_index_proximities

    # Updated to accept a 'title' parameter
    def _plot_heatmap(self, df, cbar_label, xlabel, ylabel, cmap, title="", is_percentage=False, save_path=None):
        base_dir = self._default_figure_save_path if self._default_figure_save_path is not None else (getattr(self, 'run_dir', None) or os.getcwd() if self.global_save else None)
        _eff_save = save_path if save_path is not None else (os.path.join(base_dir, '_plot_heatmap') if base_dir is not None else None)
        fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
        im = ax.imshow(df, cmap=cmap)

        cbar = ax.figure.colorbar(im, ax=ax)
        cbar.ax.set_ylabel(cbar_label, rotation=-90, va="bottom")

        ax.set_xticks(np.arange(len(df.columns)))
        ax.set_yticks(np.arange(len(df.index)))
        ax.set_xticklabels(df.columns)
        ax.set_yticklabels(df.index)
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        
        # Add the title if one was provided
        if title:
            ax.set_title(title, fontsize=14, pad=15)

        for i in range(len(df.index)):
            for j in range(len(df.columns)):
                val = df.iloc[i, j]
                color = "black" if 0.2 < im.norm(val) < 0.8 else "white"
                text_format = f"{val:.1f}" if is_percentage else f"{int(val)}"
                ax.text(j, i, text_format, ha="center", va="center", color=color)
        
        ax.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False)
        fig.tight_layout()
        if _eff_save is not None:
            fig.savefig(_eff_save, bbox_inches='tight')
            plt.close(fig)
        else:
            plt.show()

    def summary_report(self):
        """Generates a comprehensive Markdown report of the phase matching and structure allocation results."""
        report = []
        report.append("# Phase Analysis Summary Report\n")
        
        report.append("## 1. Configuration")
        if getattr(self, "run_dir", None):
            report.append(f"- **Run Folder** (outputs and run_record.json): `{self.run_dir}`")
        report.append(f"- **Target Structures (CIF Library)**: {self.target_structures}"
                      + (f" (library `{self.cif_library_id}`)" if getattr(self, "cif_library_id", None) else ""))
        for line in self._absent_lines():
            report.append(f"- **Declared Absences**: {line}")
        if getattr(self, "fit_id", None):
            report.append(f"- **Profiles from Fit**: `{self.fit_id}`")
        if getattr(self, "averaged_over", None):
            report.append("- **Profiles Averaged over**: " + {"mask": "every pixel of each component's mask",
                          "areas": "the pixels inside the areas' outlines (DBSCAN)"}.get(self.averaged_over, str(self.averaged_over)))
        report.append(f"- **Profile Shape**: {self.profile.shape}")
        report.append(f"- **Crop Window**: `{self.crop}` (indices: `{self.crop[0]}~{self.crop[1]}`)")
        if getattr(self, 'crop_q', None) is not None:
            report.append(f"  - given as `{list(self.crop_q)}` 1/Å at the file's step `{self.profile_step:.7g}` 1/Å")
        report.append(f"- **Number of Loading Vectors**: {self.num_comp}")
        report.append(f"- **Number of Sub-indices (Samples)**: {self.num_sub}")
        if hasattr(self, 'matching_settings'):
            report.append("- **MMAD Matching Settings**:")
            for key, value in self.matching_settings.items():
                report.append(f"  - `{key}`: {value}")
        report.append("")
        
        if hasattr(self, 'match_results') and self.match_results:
            report.append("## 2. Match Scores & Best Allocations")
            
            # Check if winners dictionaries are available to build the comprehensive comparative table
            has_diff = hasattr(self, 'matchings') and self.matchings
            has_freq = hasattr(self, 'frequency_winners') and self.frequency_winners
            has_med = hasattr(self, 'median_winners') and self.median_winners
            
            if has_diff and has_freq and has_med:
                report.append("### Comprehensive Match Summary (Diff vs. Frequency vs. Median)")
                headers = ["Sub Index", "Loading Vector", "Diff Winner", "Frequency Winner", "Median Winner"]
                rows = []
                for i in range(self.num_sub):
                    sub_name = f"SI{i+1}"
                    diffs_sub = self.diffs[i]
                    matchings_sub = self.matchings[i]
                    best_diff_match_result = matchings_sub[self._diff_best_index(i)] 
                    
                    for lv in range(self.num_comp):
                        lv_name = f"LV{lv+1}"
                        
                        diff_winner = "N/A"
                        for row in best_diff_match_result:
                            if row[1] == lv_name and row[2] == 1:
                                diff_winner = row[3]
                                break
                                
                        freq_winner = self.frequency_winners.get(sub_name, {}).get(lv_name, "N/A")
                        median_winner = self.median_winners.get(sub_name, {}).get(lv_name, "N/A")
                        
                        rows.append([sub_name, lv_name, diff_winner, freq_winner, median_winner])
                
                table_lines = []
                table_lines.append("| " + " | ".join(headers) + " |")
                table_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
                for row in rows:
                    table_lines.append("| " + " | ".join(row) + " |")
                report.append("\n".join(table_lines))
                report.append("")
                
                # --- ADDING RAW CALCULATION DATA ---
                report.append("## 3. Raw Calculation Data by Matching Criterion")
                
                # A. Raw Data for Diff matching (full ranks and scores for the best parameter set)
                report.append("### 3.1 Difference (Diff) Criterion Raw MMAD Scores")
                report.append("Below are the full MMAD ranking scores for the best matching parameter set (based on the largest mean of differences between matching scores):")
                diff_headers = ["Sub Index", "LV", "Rank", "Structure", "MMAD Score"]
                diff_rows = []
                for i in range(self.num_sub):
                    diffs_sub = self.diffs[i]
                    matchings_sub = self.matchings[i]
                    best_diff_match_result = matchings_sub[self._diff_best_index(i)]
                    for row in best_diff_match_result:
                        diff_rows.append([str(row[0]), str(row[1]), str(row[2]), str(row[3]), str(row[4])])
                
                table_lines = []
                table_lines.append("| " + " | ".join(diff_headers) + " |")
                table_lines.append("| " + " | ".join(["---"] * len(diff_headers)) + " |")
                for row in diff_rows:
                    table_lines.append("| " + " | ".join(row) + " |")
                report.append("\n".join(table_lines))
                report.append("")

                # A.1. Parameter Set Selection (Mean Differences)
                report.append("### 3.1.1 Parameter Set Selection (Mean Differences)")
                report.append("Below are the evaluated parameter sets and their corresponding mean and standard deviation of differences in MMAD scores (used to determine the best parameter set for the Diff matching criterion):")
                sel_headers = ["Run Index", "Profile Step", "XRD Step", "Broadening", "XRD Prominence", "Mean Diff", "Std Diff", "Selected?"]
                if getattr(self, 'diff_pooled', None) is not None:
                    report.append("One set is chosen for all samples, from the gaps of every sample and component together:")
                    report.append("#### All samples together:")
                    params_all = self.params[0]
                    table_lines = []
                    table_lines.append("| " + " | ".join(sel_headers) + " |")
                    table_lines.append("| " + " | ".join(["---"] * len(sel_headers)) + " |")
                    for r_idx in range(len(self.diff_pooled)):
                        p = params_all[r_idx]
                        mean_d, std_d = self.diff_pooled[r_idx]
                        table_lines.append("| " + " | ".join([
                            str(r_idx + 1), f"{p[0]:.6f}", f"{p[1]:.6f}", f"{p[2]:.6f}", f"{p[3]:.6f}",
                            f"{mean_d:.6f}", f"{std_d:.6f}",
                            "Yes" if r_idx == self.diff_best_index else "No"]) + " |")
                    report.append("\n".join(table_lines))
                    report.append("")
                for i in range(self.num_sub):
                    report.append(f"#### Sub Index SI{i+1}:")
                    sel_rows = []
                    diffs_sub = self.diffs[i]
                    params_sub = self.params[i]
                    best_idx = self._diff_best_index(i)
                    
                    for r_idx in range(len(diffs_sub)):
                        p = params_sub[r_idx]
                        mean_d = diffs_sub[r_idx][0]
                        std_d = diffs_sub[r_idx][1]
                        is_best = "Yes" if r_idx == best_idx else "No"
                        sel_rows.append([
                            str(r_idx + 1),
                            f"{p[0]:.6f}",
                            f"{p[1]:.6f}",
                            f"{p[2]:.6f}",
                            f"{p[3]:.6f}",
                            f"{mean_d:.6f}" if mean_d != float('inf') else "inf",
                            f"{std_d:.6f}" if std_d != float('inf') else "inf",
                            is_best
                        ])
                    
                    table_lines = []
                    table_lines.append("| " + " | ".join(sel_headers) + " |")
                    table_lines.append("| " + " | ".join(["---"] * len(sel_headers)) + " |")
                    for row in sel_rows:
                        table_lines.append("| " + " | ".join(row) + " |")
                    report.append("\n".join(table_lines))
                    report.append("")

                # A.2. All Raw MMAD Scores (All Parameter Sets)
                report.append("### 3.1.2 Complete Raw MMAD Scores (All Parameter Sets)")
                report.append("<details>")
                report.append("<summary>Click to expand/collapse the complete raw MMAD scores for all evaluated parameter combinations</summary>\n")
                raw_headers = ["Sub Index", "LV", "Parameters (p_step / x_step / broad / prom)", "Structure", "MMAD Score", "Rank"]
                raw_rows = []
                for i in range(self.num_sub):
                    for r_idx, run_data in enumerate(self.match_results[i]):
                        p = run_data[0]
                        p_str = f"{p[0]:.5f} / {p[1]:.5f} / {p[2]:.4f} / {p[3]:.4f}"
                        df_sum = run_data[2]
                        for idx, row in df_sum.iterrows():
                            raw_rows.append([
                                str(row["Sub Index"]),
                                str(row["LV"]),
                                p_str,
                                str(row["Structure"]),
                                str(row["SAD Score"]),
                                str(row["Rank (reciprocal distance)"])
                            ])
                table_lines = []
                table_lines.append("| " + " | ".join(raw_headers) + " |")
                table_lines.append("| " + " | ".join(["---"] * len(raw_headers)) + " |")
                for row in raw_rows:
                    table_lines.append("| " + " | ".join(row) + " |")
                report.append("\n".join(table_lines))
                report.append("\n</details>\n")
                
                # B. Raw Data for Frequency matching (counts of top-rank appearances across parameter sets)
                if hasattr(self, 'frequency_counts'):
                    report.append("### 3.2 Frequency Criterion Raw Counts")
                    report.append("Below are the number of times each structure was ranked 1st across all evaluated parameter sets:")
                    freq_headers = ["Sub Index", "LV", "Structure", "First-Rank Count"]
                    freq_rows = []
                    for sub_name, lvs in self.frequency_counts.items():
                        for lv_name, counts in lvs.items():
                            for struct_name, count_val in counts.items():
                                freq_rows.append([sub_name, lv_name, struct_name, str(count_val)])
                                
                    table_lines = []
                    table_lines.append("| " + " | ".join(freq_headers) + " |")
                    table_lines.append("| " + " | ".join(["---"] * len(freq_headers)) + " |")
                    for row in freq_rows:
                        table_lines.append("| " + " | ".join(row) + " |")
                    report.append("\n".join(table_lines))
                    report.append("")
                    
                # C. Raw Data for Median matching (median MMAD score across parameter sets)
                if hasattr(self, 'median_scores'):
                    report.append("### 3.3 Median Criterion Raw Scores")
                    report.append("Below are the median MMAD scores for each target structure computed across all parameter sets:")
                    med_headers = ["Sub Index", "LV", "Structure", "Median MMAD Score"]
                    med_rows = []
                    for sub_name, lvs in self.median_scores.items():
                        for lv_name, scores in lvs.items():
                            for struct_name, score_val in scores.items():
                                med_rows.append([sub_name, lv_name, struct_name, f"{score_val:.6f}"])
                                
                    table_lines = []
                    table_lines.append("| " + " | ".join(med_headers) + " |")
                    table_lines.append("| " + " | ".join(["---"] * len(med_headers)) + " |")
                    for row in med_rows:
                        table_lines.append("| " + " | ".join(row) + " |")
                    report.append("\n".join(table_lines))
                    report.append("")
            else:
                # If comparative winners aren't compiled yet, show best match from match_results
                report.append("### MMAD Best Matches (Rank 1)")
                headers = ["Sub Index", "LV", "Best Matched Structure", "MMAD Score"]
                rows = []
                for i in range(self.num_sub):
                    if len(self.match_results[i]) > 0:
                        # good_match is a list of ["SI%d"%(i+1), lv_name, structure, score]
                        for run_data in self.match_results[i]:
                            good_matches = run_data[1]
                            for match in good_matches:
                                rows.append([match[0], match[1], match[2], match[3]])
                            break # just show the first run's top matches
                
                table_lines = []
                table_lines.append("| " + " | ".join(headers) + " |")
                table_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
                for row in rows:
                    table_lines.append("| " + " | ".join(row) + " |")
                report.append("\n".join(table_lines))
                report.append("")
        else:
            report.append("## 2. Match Scores & Best Allocations")
            report.append("*MMAD phase matching has not been executed yet.*")
            report.append("")

        if getattr(self, "lookalike", None) is not None and len(self.lookalike):
            report.append("## Look-alike Check")
            st = self.lookalike_settings
            report.append(f"Reflections inside {st['q_range'][0]:.3f}–{st['q_range'][1]:.3f} 1/Å that one structure of a pair has and "
                          f"the other lacks (no partner within {st['tolerance']:.4f} 1/Å), and whether each component's profile "
                          "shows them. Labels are not changed. The full table is lookalike_reflections.csv.")
            summary = self.lookalike_summary()
            if len(summary):
                headers = ["Component", "Label (Frequency)", "Against", "Reflections Only in Label", "Seen", "Seen at (1/Å)"]
                lines_ = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
                for _, r in summary.iterrows():
                    lines_.append(f"| {r['component']} | {r['label']} | {r['against']} | {r['reflections_only_in_label']} | {r['seen']} | {r['seen_q'] or '-'} |")
                report.append("\n".join(lines_))
            report.append("")

        def cell(v):
            return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) or v == "" else str(v)
        if getattr(self, "together_labels", None) is not None and len(self.together_labels):
            t, st = self.together_labels, self.together_settings
            report.append("## Labels from All Components Together")
            report.append(f"The components of a sample are read together. Each component gives its {st['num_peaks']} most prominent peaks "
                          f"and every further clear peak ({st['significance']:g} noise levels or more). For each structure, one q factor within "
                          f"{100 * st['scale_bound']:g}% is shared by all components. A structure is accepted when it explains at least "
                          f"{st['min_rings']} distinct rings of the sample and random rings would be explained as well in at most "
                          f"{100 * st['chance_limit']:g}% of {st['draws']} draws, counting every structure tried. A component gets the label when "
                          f"the clear ones among its {st['num_peaks']} most prominent peaks lie on the structure's rings, each within its own position error and "
                          f"{100 * st['calibration_uncertainty']:g}% of q"
                          + f". CIF library `{st['cif_library']}`. Full tables: labels_together.csv, labels_together_tests.csv.")
            report.append("- " + "; ".join("%s: %d" % (k, v) for k, v in t["status"].value_counts().items()))
            if "leading_phase" in t.columns:
                report.append("Leading phase: for every component the rule reads, the phase that leads, whatever its label. Among "
                              "candidates, the leader has the most ring evidence, and its lead is that evidence over the "
                              "runner-up's (a label needs %g×). Where no structure is accepted, the leader is the structure "
                              "random rings match least often among those that hold the component's peaks. The label is not "
                              "changed. A lead is a hint, not a label" % (1 / st["chance_limit"])
                              + (": " + LEAD_GUIDE if LEAD_GUIDE else ".") + " No leader can be right when the right CIF "
                              "is not among the candidates.")
            has = lambda column: column in t.columns and (t[column].fillna("").astype(str) != "").any()
            if has("borderline"):
                f = st.get("borderline_factor") or 1
                report.append("Borderline: a label that changes when the chance limit is %g%% or %g%% instead of %g%%. It hangs on the "
                              "choice of the limit and can change between two measurements of the same film." % (
                                  100 * st["chance_limit"] / f, 100 * min(st["chance_limit"] * f, 1), 100 * st["chance_limit"]))
            if getattr(self, "together_limit_notes", None):
                report.append("At the q-factor limit (a CIF farther off the data than the limit cannot give a label; the limit is the "
                              "setting scale_bound):")
                report += ["- " + note for note in self.together_limit_notes]
            headers = ["Sample", "Component", "Label", "Leading Phase", "Frequency Label (Today)", "q Factor", "Own Peaks on Rings",
                       "Sample Rings Explained", "Chance", "Why"] + (["Borderline"] if has("borderline") else [])
            declared = "label_if_allowed" in t.columns
            headers += ["Label Without the Declaration"] if declared else []
            lines_ = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
            for _, r in t.iterrows():
                fitted = np.isfinite(r["q_factor"]) if isinstance(r["q_factor"], (int, float)) else False
                lines_.append("| " + " | ".join([
                    str(r["sample_name"]), str(r["component"]), str(r["label"]),
                    lead_text(r.get("leading_phase"), r.get("runner_up"), r.get("lead"), r.get("leading_chance"), r["status"]),
                    cell(r["frequency_label"]), "%.3f" % r["q_factor"] if fitted else "-",
                    "%d of %d" % (r["peaks_on_rings"], r["peaks"]) if fitted else "-",
                    "%d of %d" % (r["rings_explained"], r["sample_rings"]) if fitted else "-",
                    "%.1f%%" % (100 * r["chance"]) if fitted else "-", cell(r["reason"])]
                    + ([cell(r["borderline"])] if has("borderline") else [])
                    + ([cell(r["label_if_allowed"])] if declared else [])) + " |")
            report.append("\n".join(lines_))
            report.append("")

        if getattr(self, "margin_labels", None) is not None and len(self.margin_labels):
            t, st = self.margin_labels, self.margin_settings
            counts = t["status"].value_counts()
            report.append("## Labels with Margins")
            width = ("%.4f 1/Å (%s)" % (st["ring_width"], st["ring_width_source"])) if st["ring_width"] is not None \
                else st["ring_width_source"]
            sig = st.get("significance", 5)
            matched = (f"its significant peaks (each standing {sig:g} times the profile's noise above its surroundings, up to "
                       f"{st.get('max_peaks', 12)}; a component with none is \"no peak above the noise\")"
                       if st.get("peaks", "matching") == "significant" else "the peaks the matching used")
            simulated = ("each candidate simulated once per profile step, broadened to the component's own peak width (the "
                         "median width of its significant peaks; Broadening below, as a Gaussian sigma)"
                         if st.get("broadening", "screened") == "measured" else "each candidate simulated under every screened broadening")
            scaled = st.get("scaled_first_place", False)
            own_q = (f", each structure first taking its own q factor within {100 * st['scale_bound']:g}%" if scaled else "")
            lookalike = (f"a look-alike that explains every significant peak about as well, each structure at its own q factor "
                         f"within {100 * st['scale_bound']:g}%, leaves the label undecided"
                         if st.get("broadening", "screened") == "measured" and "scale_bound" in st else
                         "a look-alike that explains every peak too blocks the label unless one of the label's own reflections is seen")
            report.append(f"A label is given only when it survives the measurement's own uncertainty. The rule matches {matched} "
                          f"against {simulated}. The structure must come first under every setting ({st.get('settings', '-')}), "
                          f"with every peak moved within its position uncertainty ({st['position_error']}) and the q-axis "
                          f"stretched by up to {100 * st['calibration_uncertainty']:g}%{own_q}; {lookalike}. A component with no significant "
                          f"peak narrower than {st['width_factor']:g} ring widths is \"no crystalline phase\". Ring width: {width}. "
                          f"CIF library `{st['cif_library']}`. Today's rules above are unchanged. Full table: labels_with_margins.csv.")
            if "scale_bound" in st:
                use = ("It is used in the first-place test and the look-alike check" if scaled else
                       "It is reported, not used in the first-place test")
                report.append(f"q factor: how far the data's rings sit from each candidate's simulated rings (data q = factor x CIF q, "
                              f"fitted to the significant peaks within {100 * st['scale_bound']:g}%). {use}: real crystals need "
                              f"not match an ideal CIF (strain, composition, temperature, "
                              f"calibration), so a few percent is expected. Reflection family: the significant peaks are orders "
                              f"of one reflection (or there is one peak), so the label rests on one spacing, which many "
                              f"structures share.")
            report.append("- " + "; ".join("%s: %d" % (k, v) for k, v in counts.items()))
            headers = ["Sample", "Component", "Label", "Frequency Label (Today)", "Margin (1/Å)", "Broadening (1/Å)",
                       "q Factor", "Reflection Family", "Why"]
            declared = "label_if_allowed" in t.columns
            headers += ["Label Without the Declaration"] if declared else []
            lines_ = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]

            for _, r in t.iterrows():
                m = r.get("margin")
                margin = "-" if m is None or not np.isfinite(m) else "%.4f" % m
                lines_.append(f"| {r['sample_name']} | {r['component']} | {r['label']} | {r.get('frequency_label') or '-'} | "
                              f"{margin} | {cell(r.get('broadening'))} | {cell(r.get('q_factor'))} | "
                              f"{cell(r.get('reflection_family'))} | {cell(r.get('reason'))} |"
                              + (f" {cell(r['label_if_allowed'])} |" if declared else ""))
            report.append("\n".join(lines_))
            report.append("")

        if getattr(self, "control_table", None) is not None:
            c, cs = self.control_table, self.control_settings
            verb = "would label" if cs.get("declared") else "labels"
            report.append(f"### Control: {', '.join(cs['control'])} (declared absent: {', '.join(cs['absent'])})")
            report.append(("Without the declaration, today's" if cs.get("declared") else "Today's")
                          + f" Frequency rule {verb} {int(c['today_label_absent'].sum()) if len(c) else 0} control "
                          f"component(s) as a declared-absent structure; the new rule {verb} "
                          f"{int(c['label_absent'].sum()) if len(c) else 0}. Every component where an absent structure "
                          + ("would be the label or could come first" if cs.get("declared") else "is the label today or can come first")
                          + ": control_report.csv." + (" With the declaration it is no label there." if cs.get("declared") else ""))
            report.append("")

        if hasattr(self, 'mean_areas') and self.mean_areas is not None:
            report.append("## 4. Cluster Size and Area Analysis")
            label_list = np.unique(self.df_summary['LV'].values)
            label_list = np.sort(label_list)
            sub_index_list = np.unique(self.df_summary['Sub Index'].values)
            sub_index_list = np.sort(sub_index_list)
            
            for s, sub_index in enumerate(sub_index_list):
                report.append(f"### Subfolder Index: {sub_index}")
                headers = ["LV", "Mean Area", "STD Area", "Total Area", "Percentage (%)"]
                rows = []
                total_total = np.sum(self.total_areas[s])
                for i, label in enumerate(label_list):
                    pct = (self.total_areas[s][i] * 100 / total_total) if total_total > 0 else 0.0
                    rows.append([
                        f"LV{label}",
                        f"{int(self.mean_areas[s][i])}" if np.isfinite(self.mean_areas[s][i]) else "-",
                        f"{self.std_areas[s][i]:.2f}",
                        f"{int(self.total_areas[s][i])}",
                        f"{pct:.1f}%"
                    ])
                table_lines = []
                table_lines.append("| " + " | ".join(headers) + " |")
                table_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
                for row in rows:
                    table_lines.append("| " + " | ".join(row) + " |")
                report.append("\n".join(table_lines))
                report.append("")

        if hasattr(self, 'global_prox_df') and self.global_prox_df is not None:
            report.append("## 5. Closest Neighbor Analysis")
            if getattr(self, 'neighbor_settings', None):
                report.append(f"- **Neighbors counted per area**: {self.neighbor_settings['prox_neighbors']} (up to {self.neighbor_settings['max_neighbors']} listed per area)")
                report.append("- Raw shares depend on how many areas each component has. Section 5.4 divides each count by the count expected if the areas of each scan were placed at random: 1 = random, above 1 = found together more often. Same-component neighbors are the diagonal.")
                report.append("")
            report.append("### 5.1 Global Nearest Neighbor Proximity Matrix (%)")
            
            headers = ["Source LV / Neighbor LV"] + [f"LV{col}" for col in self.global_prox_df.columns]
            rows = []
            for idx, row in self.global_prox_df.iterrows():
                row_str = [f"LV{idx}"] + [f"{val:.1f}%" for val in row]
                rows.append(row_str)
                
            table_lines = []
            table_lines.append("| " + " | ".join(headers) + " |")
            table_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
            for row in rows:
                table_lines.append("| " + " | ".join(row) + " |")
            report.append("\n".join(table_lines))
            report.append("")
            
            report.append("### 5.2 Global Dominant Neighbor Phase Relationships")
            report.append("| Source LV | Most Dominant Neighbor LV | Probability (%) |")
            report.append("| --- | --- | --- |")
            for idx, row in self.global_prox_df.iterrows():
                values = row.tolist()
                if sum(values) > 0:
                    max_idx = np.argmax(values)
                    dominant_neighbor = self.global_prox_df.columns[max_idx]
                    prob = values[max_idx]
                    report.append(f"| LV{idx} | LV{dominant_neighbor} | {prob:.1f}% |")
            report.append("")

            if hasattr(self, 'sub_index_proximities') and self.sub_index_proximities:
                report.append("### 5.3 Sub-index Proximity Analysis")
                for sub_idx, prox_df in self.sub_index_proximities.items():
                    report.append(f"#### Sub Index [{sub_idx}] Nearest Neighbor Proximity Matrix (%)")
                    headers = ["Source LV / Neighbor LV"] + [f"LV{col}" for col in prox_df.columns]
                    rows = []
                    for idx, row in prox_df.iterrows():
                        row_str = [f"LV{idx}"] + [f"{val:.1f}%" for val in row]
                        rows.append(row_str)
                    table_lines = []
                    table_lines.append("| " + " | ".join(headers) + " |")
                    table_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
                    for row in rows:
                        table_lines.append("| " + " | ".join(row) + " |")
                    report.append("\n".join(table_lines))
                    report.append("")

        if getattr(self, 'global_enrichment_df', None) is not None:
            def enrichment_table(df):
                headers = ["Source LV / Neighbor LV"] + [f"LV{col}" for col in df.columns]
                lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
                for idx, row in df.iterrows():
                    lines.append("| " + " | ".join([f"LV{idx}"] + ["-" if not np.isfinite(val) else f"{val:.2f}" for val in row]) + " |")
                return "\n".join(lines)
            report.append("### 5.4 Neighbors Normalized by Area Counts (observed / random; 1 = random)")
            report.append(enrichment_table(self.global_enrichment_df))
            report.append("")
            report.append("Same-component share of each component's neighbors (%): " + ", ".join(
                [f"LV{lv} {self.global_prox_df.loc[lv, lv]:.1f}" for lv in self.global_prox_df.index]))
            report.append("")
            for sub_idx, e_df in getattr(self, 'sub_index_enrichments', {}).items():
                report.append(f"#### Sub Index [{sub_idx}] observed / random")
                report.append(enrichment_table(e_df))
                report.append("")

        return "\n".join(report)

    def save_state(self, filepath):
        """Pickles the object state to a file for downstream cross-analysis."""
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        print(f"Object state successfully saved to {filepath}")


# Steps whose settings go into the run record.
for _name in ("phase_matching_initialization", "MMAD_matching", "best_match_diff", "best_match_frequency",
              "best_match_median", "neighbor_phase_initialization", "closest_neighbor_analysis", "lookalike_report",
              "label_with_margins", "label_together", "control_report"):
    setattr(phase_analysis, _name, recorded(getattr(phase_analysis, _name)))
