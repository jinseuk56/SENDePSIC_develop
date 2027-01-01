"""The synthesis: one table that joins, per scan and component, the NMF run (the component's share of the
scan under the run's mask rule), the phase label and the ACOM orientations.

- One fit: the NMF run, the phase labels (made from the run's profiles) and per-area ACOM results (made from
  the run's area patterns) must come from the same NMF fit. Inputs from different fits are refused, naming
  the fit IDs, unless allow_mixed=True is given with a reason. An input without a fit ID (made before fit IDs
  were recorded) gives a warning, since it cannot be checked.
- Labels: label_rule="together" (default) takes the labels read from all components of a sample together
  (phase_analysis.label_together), "margins" the labels that judge each component alone (label_with_margins).
  A component "undecided between X and Y" gets an orientation cell for each candidate; "not explained", "no
  crystalline phase" and "no peak above the noise" get none. "median", "frequency" and "diff" take today's rules, and
  "today" the order the synthesis used before (Median, else Frequency, else Diff, else the first setting).
- Orientations, each component's own: from per-area ACOM results (datasets
  <run>_2D_DP_sub_index_<i>_LV<j>_clustering, saved with acom.area_result_entries), a component's cell in a
  scan pools only its own areas in that scan, weighted by their pixel counts. From a whole-scan ACOM result
  (keyed by scan), only the component's mask pixels count, and only when the ACOM map has the scan's shape.
  A cell names the pole family nearest the most of that area, for the beam (out-of-plane) and the scan-x
  (in-plane) direction, beside the share that uniformly random orientations give.
"""
import os
import pickle
import warnings

import numpy as np
import pandas as pd

from . import texture
from .labels import lead_text
from .runrecord import RunRecord, new_run_dir

TABLE_RULES = {"together": ("together_labels", "label_together", "labels read together"),
               "margins": ("margin_labels", "label_with_margins", "labels with margins")}
LABEL_RULES = ("together", "margins", "median", "frequency", "diff", "today")
COLUMNS = ["Sample", "Scan", "Component", "Label", "Label From", "Leading Phase", "Lead", "Area %", "Orientation From",
           "Beam (Out-of-Plane)", "Scan x (In-Plane)"]


def _load(obj, what):
    """An object, or the path of its pickle."""
    if isinstance(obj, str):
        if not os.path.exists(obj):
            raise FileNotFoundError("%s file not found: %s" % (what, obj))
        with open(obj, "rb") as f:
            return pickle.load(f)
    return obj


def phase_info(crystal, min_correlation=0.0):
    """Symmetry, pole families and random baseline of one crystal, for the orientation cells."""
    group, _, system = texture.laue_group(crystal)
    uvw = texture.DEFAULT_POLES[system]
    kept_uvw, poles, _ = texture.merged_pole_families(uvw, texture.pole_vectors(crystal, uvw), group)
    return {"group": group, "poles": poles, "poles_uvw": kept_uvw, "baseline": texture.random_baseline(poles, group),
            "min_correlation": min_correlation}


def phase_infos(cif_paths, min_correlation=0.0):
    """{crystal name (the CIF's file name, as in the ACOM result): phase_info}."""
    infos = {}
    if cif_paths:
        for cif_path in cif_paths:
            name = os.path.basename(cif_path).split(".")[0]
            infos[name] = phase_info(texture.read_crystal(cif_path), min_correlation)
    return infos


def _orientation_cells(matrices, corr, weights, info):
    """('<011> 61% (random 45%)', ...): for the beam and the scan-x direction, the pole family nearest the most
    of the indexed area (patterns weighted by their pixel counts)."""
    indexed = np.asarray(corr) > info["min_correlation"]
    w = np.asarray(weights, dtype=float)[indexed]
    if not indexed.any() or w.sum() <= 0:
        return "no indexed pattern", "no indexed pattern"
    cells = []
    for dirs in texture.directions_from_matrices(np.asarray(matrices)[indexed]):
        idx, _ = texture.nearest_pole(dirs, info["poles"], info["group"])
        shares = np.array([w[idx == k].sum() for k in range(len(info["poles"]))]) / w.sum()
        k = int(np.argmax(shares))
        cells.append("%s %.0f%% (random %.0f%%)" % (texture._uvw_str(info["poles_uvw"][k]), 100 * shares[k],
                                                    100 * info["baseline"][k]))
    return cells[0], cells[1]


def _area_datasets(acom):
    """{(sub_index, lv): dataset name} of the per-area datasets in an ACOM result."""
    out = {}
    for key in acom or {}:
        if not (key.endswith("_orientation_maps") and "_sub_index_" in key and "_LV" in key):
            continue
        name = key[:-len("_orientation_maps")]
        try:
            sub = int(name.split("_sub_index_")[1].split("_")[0])
            lv = int(name.split("_LV")[1].split("_")[0])
        except ValueError:
            continue
        if (sub, lv) in out:
            raise ValueError("Two per-area ACOM datasets for sub_index %d LV%d: %s and %s. Give one run's result."
                             % (sub, lv, out[(sub, lv)], name))
        out[(sub, lv)] = name
    return out


def _whole_scan_key(acom, scan):
    for key in acom or {}:
        if key.endswith("_orientation_maps") and "_sub_index_" not in key and scan in key:
            return key
    return None


def component_orientation(acom, areas, sub, lv, scan, file_index, mask, phases, infos):
    """(out-of-plane cell, in-plane cell, where the orientations come from) for one component in one scan.
    phases: the crystals to give cells for (one per candidate when the label is undecided)."""
    if acom is None:
        return "N/A", "N/A", "no ACOM result"
    if not phases:
        return "-", "-", "no phase to match"
    name = areas.get((sub, lv))
    if name is not None:
        maps = acom[name + "_orientation_maps"]
        n = int(np.asarray(next(iter(maps.values())).corr).shape[0]) if maps else 0
        source = acom.get(name + "_source")
        if source is None:
            return "N/A", "N/A", "the ACOM result does not record which scan each area came from"
        scans = list(source.get("scan", []))
        if len(scans) == n:
            sel = np.array([str(s) == scan for s in scans])
        else:
            sel = np.asarray(source["file_index"]).reshape(-1) == file_index
        weights = acom.get(name + "_num_pixel")
        weights = np.ones(n) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
        if not sel.any():
            return "-", "-", "no area of this component in this scan"
        n_areas = int(sel.sum())
        where = "%d area%s (%d px)" % (n_areas, "" if n_areas == 1 else "s", int(weights[sel].sum()))
    else:
        key = _whole_scan_key(acom, scan)
        if key is None:
            return "N/A", "N/A", "no ACOM result for this component or scan"
        maps = acom[key]
        shape = tuple(np.asarray(next(iter(maps.values())).corr).shape[:-1]) if maps else ()
        if mask is None or shape != tuple(np.shape(mask)):
            return "N/A", "N/A", ("whole-scan ACOM map %s, scan %s: the component's pixels cannot be picked"
                                  % (" x ".join(map(str, shape)), " x ".join(map(str, np.shape(mask)))))
        sel = np.asarray(mask, dtype=bool).reshape(-1)
        weights = np.ones(sel.size)
        if not sel.any():
            return "-", "-", "no pixel of this component in this scan"
        where = "%d scan pixels in the mask" % int(sel.sum())
    oop, ip = [], []
    for ph in phases:
        prefix = (ph + ": ") if len(phases) > 1 else ""
        if ph not in maps:
            cells = ("no ACOM match with %s" % ph,) * 2
        elif ph not in infos:
            cells = ("N/A (pass cif_paths)",) * 2
        else:
            matrices, corr = texture._first_match(maps[ph])
            cells = _orientation_cells(matrices[sel], corr[sel], weights[sel], infos[ph])
        oop.append(prefix + cells[0])
        ip.append(prefix + cells[1])
    return "; ".join(oop), "; ".join(ip), where


def _winner(winners, i, lv_name):
    return (winners or {}).get("SI%d" % (i + 1), {}).get(lv_name)


def _diff_label(pa, i, lv_name):
    """The Diff rule's label: at its one parameter set for all samples (diff_best_index), or, for results made
    before that, at each sample's own best set."""
    if not (getattr(pa, "matchings", None) and getattr(pa, "diffs", None)):
        return None, None
    if getattr(pa, "diff_best_index", None) is not None:
        best, source = pa.matchings[i][pa.diff_best_index], "Diff rule"
    else:
        best, source = pa.matchings[i][np.argsort(pa.diffs[i][:, 0])[-1]], "Diff rule (per sample)"
    for row in best:
        if row[1] == lv_name and row[2] == 1:
            return row[3], source
    return None, None


def component_leaders(pa, label_rule="together"):
    """{(sample index from 0, "LV#"): (leading phase, lead)} from the labels read together (label_together's
    leading_phase columns); empty for the other label rules. The lead is a hint beside the label, never the label."""
    t = getattr(pa, "together_labels", None) if pa is not None and label_rule == "together" else None
    if t is None or "leading_phase" not in getattr(t, "columns", ()):
        return {}
    out = {}
    for _, r in t.iterrows():
        leader = r["leading_phase"] if isinstance(r["leading_phase"], str) and r["leading_phase"] else None
        if leader is None:
            continue
        text = lead_text(leader, r["runner_up"], r["lead"], r["leading_chance"], r["status"])
        out[(int(str(r["sample"])[2:]) - 1, str(r["component"]))] = (leader, text[len(leader):].strip(" ,;()") or "-")
    return out


def component_labels(pa, num_sub, num_comp, label_rule="together"):
    """{(sample index from 0, "LV#"): (label text, crystals for the orientation cells, where the label comes from)}."""
    if label_rule not in LABEL_RULES:
        raise ValueError("label_rule: one of %s" % ", ".join(LABEL_RULES))
    out = {}
    if pa is None:
        return out
    if label_rule in TABLE_RULES:
        attribute, method, name = TABLE_RULES[label_rule]
        t = getattr(pa, attribute, None)
        if t is None or not len(t):
            raise ValueError("label_rule=%r needs the %s: run phase_analysis.%s first, or pass label_rule='today' for the "
                             "labels the synthesis gave before." % (label_rule, name, method))
        for _, r in t.iterrows():
            i = int(str(r["sample"])[2:]) - 1
            if r["status"] == "labeled":
                phases = [str(r["label"])]
            elif r["status"] == "undecided":
                phases = [c for c in str(r["candidates"]).split(", ") if c and c != "nan"]
            else:
                phases = []
            out[(i, str(r["component"]))] = (str(r["label"]), phases, name)
        return out
    attr = {"median": "median_winners", "frequency": "frequency_winners"}
    if label_rule in attr and not getattr(pa, attr[label_rule], None):
        raise ValueError("label_rule=%r: the phase analysis has no %s (run best_match_%s first)."
                         % (label_rule, attr[label_rule], label_rule))
    if label_rule == "diff" and not getattr(pa, "matchings", None):
        raise ValueError("label_rule='diff': run best_match_diff first.")
    for i in range(num_sub):
        for lv in range(num_comp):
            lv_name = "LV%d" % (lv + 1)
            phase, source = None, "-"
            if label_rule == "median":
                phase, source = _winner(pa.median_winners, i, lv_name), "Median rule"
            elif label_rule == "frequency":
                phase, source = _winner(pa.frequency_winners, i, lv_name), "Frequency rule"
            elif label_rule == "diff":
                phase, source = _diff_label(pa, i, lv_name)
            else:   # today: the order the synthesis used before
                if getattr(pa, "median_winners", None) and "SI%d" % (i + 1) in pa.median_winners:
                    phase, source = _winner(pa.median_winners, i, lv_name) or "Unknown", "Median rule"
                elif getattr(pa, "frequency_winners", None) and "SI%d" % (i + 1) in pa.frequency_winners:
                    phase, source = _winner(pa.frequency_winners, i, lv_name) or "Unknown", "Frequency rule"
                elif getattr(pa, "matchings", None) and getattr(pa, "diffs", None):
                    phase, source = _diff_label(pa, i, lv_name)
                elif getattr(pa, "match_results", None) and len(pa.match_results[i]) > 0:
                    for match in pa.match_results[i][0][1]:
                        if match[1] == lv_name:
                            phase, source = match[2], "first parameter set only"
                            break
            known = phase is not None and phase not in ("Unknown", "Unknown Phase")
            out[(i, lv_name)] = (phase if phase is not None else "Unknown Phase", [phase] if known else [],
                                 source or "-")
    return out


def check_one_fit(rpa, pa, acom, areas, allow_mixed=False, reason=None):
    """The fit IDs of the inputs; refuses inputs from different fits unless allow_mixed with a reason.
    Returns {"ids": {input: fit ID}, "missing": [inputs without one], "mixed": bool, "reason": reason}."""
    ids = {"NMF run": getattr(rpa, "fit_id", None)}
    if pa is not None:
        ids["phase labels"] = getattr(pa, "fit_id", None)
    acom_ids = {}
    for (sub, lv), name in sorted(areas.items()):
        acom_ids[name] = (acom or {}).get(name + "_fit_id")

    def known(v):
        return v is not None and str(v) not in ("", "None", "nan")

    seen = {k: str(v) for k, v in ids.items() if known(v)}
    by_fit = {}
    for name, v in acom_ids.items():
        if known(v):
            by_fit.setdefault(str(v), []).append(name)
    for v, names in by_fit.items():
        seen["ACOM (%d per-area dataset%s)" % (len(names), "" if len(names) == 1 else "s")
             + ("" if len(by_fit) == 1 else " " + ", ".join(names))] = v
    missing = [k for k, v in ids.items() if not known(v)] + [n for n, v in acom_ids.items() if not known(v)]
    mixed = len(set(seen.values())) > 1
    if mixed:
        text = "; ".join("%s: fit %s" % (k, v) for k, v in seen.items())
        if not allow_mixed:
            raise ValueError("Not joined: the inputs come from different fits (%s). Match the phases and run ACOM on "
                             "this run's profiles and patterns, or pass allow_mixed=True with a reason." % text)
        if not reason:
            raise ValueError("allow_mixed=True needs a reason; the report and the run record keep it.")
        warnings.warn("Joined inputs from different fits (%s): %s" % (text, reason))
    if missing:
        warnings.warn("No fit ID recorded for %s (made before fit IDs were recorded): not checked against the others."
                      % ", ".join(missing))
    return {"ids": seen, "missing": missing, "mixed": mixed, "reason": reason if mixed else None}


def mask_rule_text(rpa):
    info = getattr(rpa, "mask_settings", None) or {}
    if info.get("description"):
        return info["description"]
    settings = getattr(rpa, "scan_table_settings", None) or {}
    if settings.get("mask_rule"):
        return settings["mask_rule"]
    thr = getattr(rpa, "percentile_threshold", None)
    return "percentile" + ("" if thr is None else ": top %g%% of each component's coefficients" % (100 - thr))


def synthesis_table(rpa, pa, acom=None, cif_paths=None, min_correlation=0.0, label_rule="together", allow_mixed=False,
                    reason=None, infos=None):
    """The synthesis table (one row per scan and component, COLUMNS) and what made it (a dict: fit IDs, mask
    rule, label rule, CIF library, ACOM settings). rpa, pa: the radial and phase analyses (or their pickles);
    acom: the ACOM result dict (or the path of ACOM_result.pkl); cif_paths: the CIFs ACOM matched with (named by
    file name), for the orientation cells; infos: phase_infos made already (instead of cif_paths)."""
    rpa = _load(rpa, "Radial profile analysis")
    pa = _load(pa, "Phase analysis")
    acom = _load(acom, "ACOM result")
    if not (hasattr(rpa, "loaded_data_path") and rpa.loaded_data_path):
        raise ValueError("The radial profile analysis has no loaded data (loaded_data_path).")
    areas = _area_datasets(acom)
    fit = check_one_fit(rpa, pa, acom, areas, allow_mixed, reason)
    infos = infos if infos is not None else phase_infos(cif_paths, min_correlation)
    labels = component_labels(pa, len(rpa.subfolders), rpa.num_comp, label_rule)
    leaders = component_leaders(pa, label_rule)
    masks = getattr(rpa, "thresh_coeff_split", None)
    rows = []
    for i, sub in enumerate(rpa.subfolders):
        for j, fpath in enumerate(rpa.loaded_data_path[i]):
            scan = os.path.basename(fpath)[:15]
            for lv in range(rpa.num_comp):
                lv_name = "LV%d" % (lv + 1)
                label, phases, source = labels.get((i, lv_name), ("Unknown Phase", [], "-"))
                mask = np.asarray(masks[lv][i][j]) if masks else None
                area = "%.1f" % (100 * np.sum(mask > 0) / mask.size) if mask is not None else "N/A"
                oop, ip, where = component_orientation(acom, areas, i + 1, lv + 1, scan, j, mask, phases, infos)
                leader, lead = leaders.get((i, lv_name), ("-", "-"))
                rows.append([sub, scan, lv_name, label, source, leader, lead, area, where, oop, ip])
    table = pd.DataFrame(rows, columns=COLUMNS)
    acom_settings = {}
    for name in sorted(areas.values()):
        st = (acom or {}).get(name + "_settings") or {}
        for k in ("threshold_mode", "disk_threshold", "beam_energy_kv", "layout"):
            if k in st:
                acom_settings.setdefault(k, set()).add(str(st[k]))
    info = {"fit": fit, "mask_rule": mask_rule_text(rpa), "label_rule": label_rule,
            "label_settings": getattr(pa, {"margins": "margin_settings", "together": "together_settings"}.get(label_rule, ""), None),
            "cif_library": getattr(pa, "cif_library_id", None),
            "declared_absent": {pa.sample_names[int(k[2:]) - 1]: v for k, v in (getattr(pa, "absent", None) or {}).items()},
            "acom_datasets": len(areas),
            "acom_settings": {k: sorted(v) for k, v in acom_settings.items()},
            "acom_crystals": sorted(infos), "min_correlation": min_correlation}
    return table, info


def _markdown(table):
    lines = ["| " + " | ".join(table.columns) + " |", "| " + " | ".join(["---"] * len(table.columns)) + " |"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines)


def comprehensive_scientific_synthesis(rpa, pa, acom_pkl_path, crystal_system='cubic', num_clusters=2, cif_paths=None,
                                       min_correlation=0.0, label_rule="together", allow_mixed=False, reason=None,
                                       output_dir=None, save=True):
    """The synthesis report (Markdown): per scan and component, the area share under the run's mask rule, the
    phase label and the component's own orientations (see the module's docstring and synthesis_table).
    acom_pkl_path: ACOM_result.pkl (per-area or whole-scan results) or None. cif_paths: the CIFs ACOM matched
    with; without them the orientation cells read "N/A (pass cif_paths)". label_rule: "together" (default),
    "margins", "median", "frequency", "diff" or "today". allow_mixed, reason: join inputs from different fits anyway.
    save: write synthesis_table.csv, synthesis_report.md and run_record.json into a new run folder under
    output_dir (the working folder by default). crystal_system and num_clusters are kept for older calls and
    unused."""
    table, info = synthesis_table(rpa, pa, acom_pkl_path, cif_paths, min_correlation, label_rule, allow_mixed, reason)
    fit = info["fit"]
    report = ["# Comprehensive Data Synthesis & Scientific Insights Report", "",
              "## 1. What Made This Table"]
    ids = sorted(set(fit["ids"].values()))
    if len(ids) == 1:
        report.append(f"- **Fit**: `{ids[0]}`, on every input that records one ({', '.join(fit['ids'])})")
    elif ids:
        report.append("- **Fits**: inputs from different fits, joined on request: "
                      + "; ".join(f"{k} `{v}`" for k, v in fit["ids"].items()) + f". Reason: {fit['reason']}")
    if fit["missing"]:
        report.append(f"- **No fit ID recorded** (not checked): {', '.join(fit['missing'])}")
    report.append(f"- **Area %**: the component's mask pixels over the scan's pixels; mask rule {info['mask_rule']}")
    if label_rule == "together":
        st = info["label_settings"] or {}
        report.append("- **Labels**: read from all components of a sample together (label_together"
                      + (f"; one q factor per structure within {100 * st['scale_bound']:g}%, chance at most "
                         f"{100 * st['chance_limit']:g}%" if "chance_limit" in st else "")
                      + "). \"Undecided between X and Y\" gets an orientation cell for each candidate; \"not explained\", \"no "
                        "crystalline phase\" and \"no peak above the noise\" get none. Leading Phase and Lead name the phase "
                        "that leads for the component and by how much; they never change the label")
    elif label_rule == "margins":
        st = info["label_settings"] or {}
        report.append("- **Labels**: labels with margins (label_with_margins"
                      + (f"; q factor within {100 * st['scale_bound']:g}%" if "scale_bound" in st else "")
                      + "). \"Undecided between X and Y\" gets an orientation cell for each candidate; \"no crystalline "
                        "phase\" and \"no peak above the noise\" get none")
    else:
        report.append(f"- **Labels**: label_rule \"{label_rule}\" (today's rules, without margins)")
    if info["cif_library"]:
        report.append(f"- **CIF library**: `{info['cif_library']}`")
    if info["declared_absent"]:
        report.append("- **Declared absent** (cannot be a label there): "
                      + "; ".join("%s: %s" % (k, ", ".join(v)) for k, v in info["declared_absent"].items()))
    if acom_pkl_path is None:
        report.append("- **Orientations**: no ACOM result given")
    else:
        settings = "; ".join(f"{k} {', '.join(v)}" for k, v in info["acom_settings"].items())
        report.append(f"- **Orientations**: {info['acom_datasets']} per-area ACOM dataset(s)"
                      + (f" ({settings})" if settings else "") + f"; crystals with symmetry given: "
                      + (", ".join(info["acom_crystals"]) or "none (pass cif_paths)")
                      + f"; patterns at or below correlation {min_correlation:g} count as unindexed")
    report += ["", "## 2. Integrated Phase and Orientation Synthesis",
               "Each orientation cell names the pole family nearest the most of the component's own area in that scan "
               "(its areas' patterns weighted by their pixel counts, or its mask pixels in a whole-scan result), for the "
               "beam (out-of-plane) and the scan-x (in-plane) direction, beside the share that uniformly random "
               "orientations give. A share well above its random share points to a preferred orientation; a share near "
               "it does not. Orientation From says which patterns were used.", "", _markdown(table), ""]

    report.append("## 3. Summary by Phase")
    decided = table[table["Label"].map(lambda s: not str(s).startswith(("undecided", "no ", "not explained"))
                                       and s not in ("Unknown Phase", "Unknown", "-"))]
    if len(decided):
        counts = decided.groupby("Label").size().sort_values(ascending=False)
        report.append("- Components (scan by scan) per label: " + ", ".join(f"{p} {n}" for p, n in counts.items()))
        area = decided[decided["Area %"] != "N/A"].copy()
        if len(area):
            area["a"] = area["Area %"].astype(float)
            mean = area.groupby("Label")["a"].mean().sort_values(ascending=False)
            report.append("- Mean area % per label, over the scans where the component is present: "
                          + ", ".join(f"{p} {v:.1f}%" for p, v in mean.items()))
    undecided = table[table["Label"].astype(str).str.startswith("undecided")]
    if len(undecided):
        report.append(f"- Undecided: {len(undecided)} of {len(table)} rows; their orientation cells come per candidate.")
    if not len(decided) and not len(undecided):
        report.append("No phase labels to summarize.")
    text = "\n".join(report)

    if save:
        run_dir = new_run_dir(output_dir)
        record = RunRecord(run_dir, "synthesis")
        record.set_inputs(rpa=rpa if isinstance(rpa, str) else type(rpa).__name__,
                          pa=pa if isinstance(pa, str) else type(pa).__name__, acom=acom_pkl_path, cif_paths=cif_paths,
                          min_correlation=min_correlation, label_rule=label_rule, allow_mixed=allow_mixed, reason=reason)
        record.add_step("synthesis", {k: v for k, v in info.items() if k != "label_settings"})
        table.to_csv(os.path.join(run_dir, "synthesis_table.csv"), index=False)
        with open(os.path.join(run_dir, "synthesis_report.md"), "w", encoding="utf-8") as f:
            f.write(text)
        record.resolve(table="synthesis_table.csv", report="synthesis_report.md", rows=int(len(table)))
        print("synthesis written to", run_dir)
    return text
