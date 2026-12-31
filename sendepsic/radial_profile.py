import os
import glob
import time
import warnings
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.gridspec as gridspec
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.patheffects as path_effects
import matplotlib.path as mpath
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter, binary_fill_holes
import hyperspy.api as hs
import tifffile
from sklearn.decomposition import NMF, PCA
from sklearn.manifold import TSNE
from sklearn.cluster import DBSCAN, HDBSCAN, OPTICS
from collections import Counter, defaultdict
from scipy.spatial.distance import pdist, squareform
import shapely
from shapely.geometry import Polygon, Point

# Import package modules
from .utils import (
    data_load_3d, data_load_4d, zero_one_rescale, binning_SI,
    radial_indices, flattening, circle_flatten, indices_at_r,
    reshape_coeff, label_arrangement, profile_peak, simul_xrd_peak,
    mmad_score, ConcaveHull, rebin_scan_to_256, resample_profiles
)
from .feature_extract import feature_extract
from .runrecord import new_run_dir, RunRecord, recorded
from .patterns import PatternList, flush_all
from .reference import read_au_references, reference_spread, match_reference
from .masks import RULES as MASK_RULES, component_masks, describe_rule, weak_pattern_values as _weak_measure_values
from .compare import (input_identity, fit_identity, t_interval, sample_contrasts as _sample_contrasts, main_ring,
                      component_name)


def _format_scan_step(step):
    """'6.25 nm x 6.25 nm' from ((6.25, 'nm'), (6.25, 'nm'))."""
    return " x ".join("%g %s"%(scale, units) for scale, units in step)


def _file_name(adr):
    # file name without folders; accepts both '/' and Windows '\\' separators
    return adr.replace('\\', '/').split('/')[-1]


class radial_profile_analysis():
    def __init__(self, base_dir, subfolders, profile_length, num_load, final_dir=None,
                 include_key=None, exclude_key=None, simult_edx=False, rebin_256=False, roll_axis=True, 
                 verbose=True, zernike=False, use_gpu=False, boundary_method="custom", fill_method="shapely", concave_ratio=0.2,
                 selection_seed=None, q_step=None, output_dir=None, edx_energy_axis=(-0.2, 0.01),
                 au_reference=None, au_tolerance=0.005, au_correct=False):
        """q_step: the step (1/Å per channel) of the common q-grid used when the files' steps
        differ. None takes the coarsest step among the files.
        au_reference: the session's Au cross-grating calibration (see sendepsic.reference): a folder
        (searched for the *_CL_*.json files the ePSIC processing writes), a .json file, a list of
        them, or a dict {subfolder: any of these} when subfolders come from different sessions
        (a subfolder left out has no reference). Each file's q step is matched to the nearest Au
        scan and the match goes in the report and run record. None: no reference, nothing checked.
        au_tolerance: relative difference from every Au scan above which a file is named in a
        warning (0.005 = 0.5%).
        au_correct: give such a file its nearest Au scan's step before anything else (the file's own
        step is kept in the run record). False: only warn.
        output_dir: the run's outputs and run record go into <output_dir>/<timestamp>/; None uses
        the working folder.
        edx_energy_axis: (energy of channel 0 in keV, keV per channel) of the EDX spectra. The
        exported EDX files carry no calibration, so this one recorded setting is used everywhere;
        check_edx_energy compares it with known lines."""
        
        now = time.localtime()
        self.formatted = time.strftime("%Y%m%d_%H%M%S", now)
        print(f"Formatted local time: {self.formatted}")
        requested_profile_length = profile_length

        colors_yellows = [(1, 1, 1), (1, 1, 0.9), (1, 1, 0.7), (1, 1, 0.5), (0.9, 0.9, 0.3), (0.8, 0.8, 0.1)]
        cmap_yellows = mcolors.LinearSegmentedColormap.from_list("Yellows", colors_yellows)
        colors_cyans = [(1, 1, 1), (0.95, 1, 1), (0.8, 1, 1), (0.5, 0.9, 1), (0.3, 0.8, 0.95), (0.1, 0.6, 0.8)]
        cmap_cyans = mcolors.LinearSegmentedColormap.from_list("Cyans", colors_cyans)
        colors_limes = [(1, 1, 1), (0.95, 1, 0.95), (0.9, 1, 0.8), (0.7, 1, 0.5), (0.5, 0.9, 0.3), (0.3, 0.7, 0.1)]
        cmap_limes = mcolors.LinearSegmentedColormap.from_list("Limes", colors_limes)
        colors_magenta = [(1, 1, 1), (1, 0.95, 1), (1, 0.8, 1), (1, 0.5, 1), (0.95, 0.3, 0.95), (0.8, 0.1, 0.8)]
        cmap_magenta = mcolors.LinearSegmentedColormap.from_list("Magenta", colors_magenta)

        # create a customized colorbar
        self.color_rep = ["black", "red", "green", "blue", "orange", "purple", "yellow", "lime", 
                    "cyan", "magenta", "lightgray", "peru", "springgreen", "deepskyblue", 
                    "hotpink", "darkgray"]

        self.cm_rep = ["gray", "Reds", "Greens", "Blues", "Oranges", "Purples", cmap_yellows, cmap_limes, cmap_cyans, cmap_magenta]  
        

        edx_split = []
        edx_avg_split = []
        radial_var_split = []
        radial_var_sum_split = []
        pixel_size_split = []
        scan_step_split = []
        loaded_data_path = []
        loaded_edx_path = []
        
        print(final_dir)

        if include_key is None:
            include_key = []
        if exclude_key is None:
            exclude_key = []

        # Scans are drawn at random when a subfolder holds more files than num_load.
        # The draw comes from a recorded seed, so the same selection can be repeated
        # by passing selection_seed again.
        if selection_seed is None:
            selection_seed = int(np.random.SeedSequence().entropy % (2**63))
        selection_rng = np.random.default_rng(selection_seed)
        print("scan selection seed = %d (pass selection_seed=%d to repeat this selection)"%(selection_seed, selection_seed))

        for i, sub in enumerate(subfolders):
            if final_dir == None or final_dir == [] or final_dir == '':
                file_pattern = base_dir+'/'+sub+'/*/*_azimuthal_var.hspy'
            else:
                file_pattern = base_dir+'/'+sub+'/*/%s/*_azimuthal_var.hspy'%final_dir
            file_adrs = sorted(glob.glob(file_pattern, recursive=True))
            if file_adrs == []:
                raise FileNotFoundError("No file matches '%s'. Please make sure that the base directory and subfolder name are correct."%file_pattern)

            if simult_edx:
                edx_pattern = base_dir+'/'+sub+'/EDX/*.rpl'
                edx_adrs = sorted(glob.glob(edx_pattern, recursive=True))
                if edx_adrs == []:
                    raise FileNotFoundError("No file matches '%s'. Please make sure that the base directory and subfolder name are correct."%edx_pattern)

            # keyword screening: a file is kept once, if it contains any include_key
            # (or include_key is empty) and none of the exclude_key
            key_list = []
            for adr in file_adrs:
                if include_key != [] and not any(key in adr for key in include_key):
                    continue
                if any(key in adr for key in exclude_key):
                    continue
                key_list.append(adr)
            print(len(key_list))

            # each scan is paired with the one EDX file that carries its datetime
            # (the first 15 characters of the scan file name)
            if simult_edx:
                edx_list = []
                for adr in key_list:
                    datetime = _file_name(adr)[:15]
                    matches = [e_adr for e_adr in edx_adrs if datetime in _file_name(e_adr)]
                    if len(matches) != 1:
                        raise ValueError("Scan %s needs exactly one EDX file with '%s' in its name in %s, but %d were found: %s"
                                         %(adr, datetime, os.path.dirname(edx_pattern), len(matches), matches))
                    edx_list.append(matches[0])

            if len(key_list) > num_load:
                ri = np.sort(selection_rng.choice(len(key_list), num_load, replace=False))
            else:
                ri = np.arange(len(key_list))
            file_adr_ = [key_list[r] for r in ri]
            if simult_edx:
                edx_adr_ = [edx_list[r] for r in ri]

            print("number of data in subfolder '%s'"%sub)
            print(len(file_adr_))

            edx_tmp_list = []
            edx_avg_list = []
            radial_var_list = []
            avg_radial_var_list = []
            file_adr = []
            pixel_size_list = []
            scan_step_list = []
            edx_adr = []
            for e, adr in enumerate(file_adr_):
                data = hs.load(adr)
                print('original profile size = ', data.data.shape[-1])
                scan_shape = data.data.shape[:2] # before any rebinning; the EDX map is cropped to it
                        
                if rebin_256:
                    data = rebin_scan_to_256(data)
                        
                file_adr.append(adr)
                data.data = data.data[:, :, :profile_length]
                local_radial_var_sum = data.mean()
                pixel_size_inv_Ang = local_radial_var_sum.axes_manager[-1].scale

                if simult_edx:                 
                    edx_data = hs.load(edx_adr_[e]).data
                    edx_adr.append(edx_adr_[e])
                    if roll_axis:
                        # crop to the scan before rebinning, so both are rebinned from the same pixels
                        edx_data = np.rollaxis(edx_data, 0, 3)[:scan_shape[0], :scan_shape[1]]
                    edx_data = hs.signals.Signal1D(edx_data)
                    
                    if rebin_256:
                        edx_data = rebin_scan_to_256(edx_data)
                            
                    if data.data.shape[:2] != edx_data.data.shape[:2]:
                        raise ValueError("The scan shapes are different between 4DSTEM %s and EDX %s: %s vs %s"
                                         %(adr, edx_adr_[e], data.data.shape[:2], edx_data.data.shape[:2]))

                if verbose:
                    print("radial profile data information")
                    print(adr)
                    print(data)
                    print(data.axes_manager)
                    if simult_edx:
                        print("EDX data information")
                        print(edx_adr_[e])
                        print(edx_data)
                        print(edx_data.axes_manager)                   

                radial_var_list.append(data)
                avg_radial_var_list.append(local_radial_var_sum.data)
                pixel_size_list.append(pixel_size_inv_Ang)
                # real-space step of the scan as analyzed (after any rebinning), per navigation axis
                scan_step_list.append(tuple((ax.scale, str(ax.units)) for ax in data.axes_manager.navigation_axes))
                if simult_edx:
                    edx_tmp_list.append(edx_data)
                    edx_avg_list.append(edx_data.mean().data)
                    
        
            avg_radial_var_list = np.asarray(avg_radial_var_list)
            radial_var_split.append(radial_var_list)
            radial_var_sum_split.append(avg_radial_var_list)
            pixel_size_split.append(pixel_size_list)
            scan_step_split.append(scan_step_list)
        
            loaded_data_path.append(file_adr)

            if simult_edx:
                edx_avg_list = np.asarray(edx_avg_list)
                edx_split.append(edx_tmp_list)
                edx_avg_split.append(edx_avg_list)
                loaded_edx_path.append(edx_adr)

        # mean profile data load
        loaded_data_mean_path = []
        radial_avg_split = []
        radial_avg_sum_split = []
        for i, sub in enumerate(subfolders):
            radial_avg_list = []
            radial_avg_sum_list = []
            loaded_data_mean = []
            for adr in loaded_data_path[i]:
                dir_path = os.path.dirname(adr)
                data_name = os.path.basename(adr).split("_")
                data_name = data_name[0]+'_'+data_name[1]
                
                adr_ = dir_path+"/"+data_name+"_azimuthal_mean.hspy"
                if not os.path.exists(adr_):
                    raise FileNotFoundError("The mean profile file %s is missing for the variance profile file %s."%(adr_, adr))
                data = hs.load(adr_)
                        
                if rebin_256:
                    data = rebin_scan_to_256(data)
                        
                loaded_data_mean.append(adr_)
                data.data = data.data[:, :, :profile_length]
                local_radial_avg_sum = data.mean()
                radial_avg_list.append(data)
                radial_avg_sum_list.append(local_radial_avg_sum.data)

            loaded_data_mean_path.append(loaded_data_mean)
            radial_avg_split.append(radial_avg_list)
            radial_avg_sum_split.append(radial_avg_sum_list)

        # aligned center beam image load
        BF_disc_align = []
        for i, sub in enumerate(subfolders):
            BF_disc_list = []
            for adr in loaded_data_path[i]:
                dir_path = os.path.dirname(adr)
                data_name = os.path.basename(adr).split("_")
                data_name = data_name[0]+'_'+data_name[1]

                adr_ = dir_path+"/"+data_name+"_azimuthal_data_centre.png"
                data = plt.imread(adr_) 

                BF_disc_list.append(data)
            BF_disc_align.append(BF_disc_list)
            
        # load zernike
        if zernike:
            loaded_data_zernike_path = []
            zernike_split = []
            zernike_sum_split = []
            for i, sub in enumerate(subfolders):
                zernike_list = []
                zernike_sum_list = []
                loaded_data_zernike = []
                for adr in loaded_data_path[i]:
                    dir_path = os.path.dirname(adr)
                    data_name = os.path.basename(adr).split("_")
                    data_name = data_name[0]+'_'+data_name[1]

                    adr_ = dir_path+"/"+data_name+"_zernike.hspy"
                    data = hs.load(adr_)
                    local_zernike_sum = data.mean()
                    
                    self.zernike_length = data.data.shape[2]

                    if rebin_256:
                        data = rebin_scan_to_256(data)

                    loaded_data_zernike.append(adr_)
                    zernike_list.append(data)
                    zernike_sum_list.append(local_zernike_sum.data)

                loaded_data_zernike_path.append(loaded_data_zernike)
                zernike_split.append(zernike_list)
                zernike_sum_split.append(zernike_sum_list)          
        

        self.zernike = zernike
        if zernike:
            self.loaded_data_zernike_path = loaded_data_zernike_path
            self.zernike_split = zernike_split
            self.zernike_sum_split = zernike_sum_split
            
        # The Au cross-grating reference: which measured pixel size each file carries.
        au_matches = [[None] * len(paths) for paths in loaded_data_path]
        au_spreads = {}
        if au_reference is not None:
            if isinstance(au_reference, dict):
                unknown = set(au_reference) - set(subfolders)
                if unknown:
                    raise ValueError("au_reference names subfolders that are not loaded: %s" % sorted(unknown))
                per_sub = [au_reference.get(sub) for sub in subfolders]
            else:
                per_sub = [au_reference] * len(subfolders)
            off = []
            for i, sub in enumerate(subfolders):
                if per_sub[i] is None:
                    continue
                refs = read_au_references(per_sub[i])
                au_spreads[sub] = {("%g m" % length if length is not None else "unknown"): spread
                                   for length, spread in reference_spread(refs).items()}
                for j, path in enumerate(loaded_data_path[i]):
                    step = float(pixel_size_split[i][j])
                    ref, diff = match_reference(step, refs)
                    outside = abs(diff) > au_tolerance
                    corrected = bool(outside and au_correct)
                    if corrected:
                        for sig in (radial_var_split[i][j], radial_avg_split[i][j]):
                            sig.axes_manager[-1].scale = ref["step"]
                        pixel_size_split[i][j] = ref["step"]
                    au_matches[i][j] = {"au_reference": ref["file"], "au_step": ref["step"],
                                        "au_camera_length_m": ref["camera_length"], "q_step_in_file": step,
                                        "au_difference": diff, "outside_tolerance": bool(outside),
                                        "corrected": corrected}
                    if outside:
                        off.append("%+.2f%%  %s (nearest Au scan %s)" % (100 * diff, path, os.path.basename(ref["file"])))
            if off:
                warnings.warn("%d file(s) differ from every Au cross-grating scan of their session by more than %.2g%%; "
                              "%s:\n" % (len(off), 100 * au_tolerance,
                                          "their steps were replaced by the nearest Au scan's" if au_correct
                                          else "pass au_correct=True to use the nearest Au scan's step")
                              + "\n".join(off))
        self.au_matches = au_matches
        self.au_spreads = au_spreads
        self.au_tolerance = au_tolerance if au_reference is not None else None
        self.au_correct = bool(au_correct) if au_reference is not None else None

        # One q-grid for every file. When the files' reciprocal steps differ (or a q_step is
        # declared), every variance and mean profile is resampled onto one grid, keeping its
        # integral over q, so the same channel means the same q in every file.
        signals = [sig for sub in radial_var_split for sig in sub] + [sig for sub in radial_avg_split for sig in sub]
        file_steps = [sig.axes_manager[-1].scale for sig in signals]
        grid_step = float(q_step) if q_step is not None else max(file_steps)
        self.q_resampled = any(not np.isclose(step, grid_step, rtol=1e-6, atol=0.0) for step in file_steps)
        steps = [(path, step) for paths, sub_steps in zip(loaded_data_path, pixel_size_split)
                 for path, step in zip(paths, sub_steps)]
        if self.q_resampled:
            upper = min((sig.data.shape[-1] - 0.5) * sig.axes_manager[-1].scale for sig in signals)
            n_grid = int(np.floor(upper / grid_step + 0.5))
            for split, sum_split in ((radial_var_split, radial_var_sum_split), (radial_avg_split, radial_avg_sum_split)):
                for i, sub in enumerate(split):
                    sums = []
                    for j, sig in enumerate(sub):
                        step = sig.axes_manager[-1].scale
                        if np.isclose(step, grid_step, rtol=1e-6, atol=0.0):
                            new_data = sig.data[..., :n_grid]
                        else:
                            new_data = resample_profiles(sig.data, step, grid_step, n_grid)
                        new_sig = hs.signals.Signal1D(new_data)
                        for k, ax in enumerate(sig.axes_manager.navigation_axes):
                            new_ax = new_sig.axes_manager.navigation_axes[k]
                            new_ax.scale, new_ax.offset, new_ax.units, new_ax.name = ax.scale, ax.offset, ax.units, ax.name
                        sig_ax = new_sig.axes_manager[-1]
                        sig_ax.scale, sig_ax.offset = grid_step, 0.0
                        sig_ax.units, sig_ax.name = sig.axes_manager[-1].units, sig.axes_manager[-1].name
                        sub[j] = new_sig
                        sums.append(new_data.mean(axis=(0, 1)))
                    sum_split[i] = np.asarray(sums) if isinstance(sum_split[i], np.ndarray) else sums
            profile_length = n_grid
            files_differ = len(set(np.round(file_steps, 9))) > 1
            message = ("%s Every variance and mean profile is resampled onto one grid of %.7g 1/Å (%s), from 0 to "
                       "%.4f 1/Å (%d channels), keeping its integral over q. Steps per file:\n"
                       %("Reciprocal pixel sizes differ between the loaded files." if files_differ
                         else "The files' reciprocal pixel size differs from the declared q_step.",
                         grid_step, "declared q_step" if q_step is not None else "the coarsest step",
                         (n_grid - 1) * grid_step, n_grid)
                       + "\n".join("%.7g 1/Å  %s"%(step, path) for path, step in steps))
            if files_differ:
                warnings.warn(message)
            else:
                print(message)
        self.q_grid_step = grid_step
        self.file_q_steps = steps

        # Clustering works in scan pixels, so scans whose real-space steps differ give areas of
        # different sizes for the same settings: they are named here.
        scan_steps = [(path, step) for paths, sub_steps in zip(loaded_data_path, scan_step_split)
                      for path, step in zip(paths, sub_steps)]
        ref_path, ref_scan = scan_steps[0]
        def _same_scan_step(a, b):
            return len(a) == len(b) and all(np.isclose(sa, sb, rtol=1e-6, atol=0.0) and ua == ub
                                            for (sa, ua), (sb, ub) in zip(a, b))
        differing = [(path, step) for path, step in scan_steps if not _same_scan_step(step, ref_scan)]
        if differing:
            warnings.warn("Scan steps differ between the loaded files, so the clustering settings (eps, min_sample, "
                          "in scan pixels) cover different sizes in different files. Scan step of %s: %s. Files with "
                          "a different scan step:\n"%(ref_path, _format_scan_step(ref_scan))
                          + "\n".join("%s  %s"%(_format_scan_step(step), path) for path, step in differing))
        self.scan_step_split = scan_step_split

        self.pixel_size_inv_Ang = grid_step if self.q_resampled else pixel_size_split[0][0]
        self.selection_seed = selection_seed
        self.base_dir = base_dir
        self.subfolders = subfolders
        self.profile_length = profile_length
        self.num_load = num_load
        self.radial_var_split = radial_var_split
        self.radial_var_sum_split = radial_var_sum_split
        self.radial_avg_split = radial_avg_split
        self.radial_avg_sum_split = radial_avg_sum_split
        self.pixel_size_split = pixel_size_split
        self.edx_split = edx_split
        self.loaded_data_path = loaded_data_path
        self.loaded_data_mean_path = loaded_data_mean_path
        self.BF_disc_align = BF_disc_align
        self.simult_edx = simult_edx
        if simult_edx:
            self.loaded_edx_path = loaded_edx_path
            
        self.rebin_256 = rebin_256
        self.final_dir = final_dir
        self.include_key = include_key
        self.exclude_key = exclude_key
        self.roll_axis = roll_axis
        self.saved_files = []
        self.crop = [0, -1, 0, -1]
        self.use_gpu = use_gpu
        self.boundary_method = boundary_method
        self.fill_method = fill_method
        self.concave_ratio = concave_ratio
        self.global_save = False
        self._custom_figure_save_path = None
        
        # the run's own folder: every output of this run goes there, with its run record
        self.run_dir = new_run_dir(output_dir, self.formatted)
        self.run_record = RunRecord(self.run_dir, "radial_profile_analysis", self.formatted)
        files = []
        for i, sub in enumerate(subfolders):
            for j, path in enumerate(loaded_data_path[i]):
                entry = {"subfolder": sub, "file": path, "mean_file": loaded_data_mean_path[i][j],
                         "edx_file": loaded_edx_path[i][j] if simult_edx else None,
                         "q_step": pixel_size_split[i][j], "scan_step": scan_step_split[i][j]}
                entry.update(au_matches[i][j] or {"au_reference": None})
                files.append(entry)
        self.edx_energy_axis = (float(edx_energy_axis[0]), float(edx_energy_axis[1]))
        self.run_record.set_inputs(base_dir=base_dir, subfolders=subfolders, final_dir=final_dir,
                                   edx_energy_axis_keV=list(self.edx_energy_axis),
                                   profile_length_requested=requested_profile_length, profile_length_used=profile_length,
                                   num_load=num_load, include_key=include_key, exclude_key=exclude_key,
                                   selection_seed=selection_seed, q_step_declared=q_step, q_grid_step=self.q_grid_step,
                                   q_resampled=self.q_resampled, rebin_256=rebin_256, simult_edx=simult_edx,
                                   roll_axis=roll_axis, zernike=zernike, boundary_method=boundary_method,
                                   fill_method=fill_method, concave_ratio=concave_ratio,
                                   au_reference=au_reference, au_tolerance=self.au_tolerance, au_correct=self.au_correct,
                                   au_spread_by_subfolder=au_spreads, files=files)
        print("run folder (outputs and run_record.json):", self.run_dir)
        print("data loaded.")


    def run_path(self, name):
        """Path of an output file in this run's folder."""
        return os.path.join(self.run_dir, name)


    @property
    def _default_figure_save_path(self):
        if self._custom_figure_save_path is not None:
            return self._custom_figure_save_path
        return getattr(self, "run_dir", None) or os.getcwd()

    @_default_figure_save_path.setter
    def _default_figure_save_path(self, value):
        self._custom_figure_save_path = value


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
        self._custom_figure_save_path = path
        if path is not None:
            print(f"Default figure save path set to: {path}")
        else:
            print("Default figure save path cleared. Figures will display in notebook.")


    def print_colormaps(self, save_figure=False):
        if self.global_save:
            save_figure = True

        if save_figure:
            _eff_save = self._default_figure_save_path+'/print_colormaps.png'
        else:
            _eff_save = None

        gradient = np.linspace(0, 1, 256)
        gradient = np.vstack((gradient, gradient))

        fig, ax = plt.subplots(len(self.cm_rep)-1, 1, figsize=(6, 8), dpi=100)
        for i, axs in enumerate(ax.flat):
            axs.imshow(gradient, aspect='auto', cmap=self.cm_rep[i+1])
            axs.set_axis_off()
        fig.tight_layout()
        if _eff_save is not None:
            os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
            fig.savefig(_eff_save, bbox_inches='tight')
            plt.close(fig)
        else:
            plt.show()


    def center_beam_alignment_check(self, crop=[0, -1, 0, -1], visual_title=True, title_font_size=10, save_figure=False):
        if self.global_save:
            save_figure = True

        if save_figure:
            _eff_save = self._default_figure_save_path+'/center_beam_alignment_check'
        else:
            _eff_save = None

        self.crop = crop
        top, bottom, left, right = self.crop
        
        for i in range(len(self.subfolders)):
            num_img = len(self.BF_disc_align[i])
            print(num_img)
            grid_size = int(np.around(np.sqrt(num_img)))
            if num_img == 1:
                fig, ax = plt.subplots(1, 1, figsize=(5, 5), dpi=100)
                ax = np.array([ax])
            elif (num_img - grid_size**2) <= 0 and (num_img - grid_size**2) > -grid_size:
                fig, ax = plt.subplots(grid_size, grid_size, figsize=(12, 12), dpi=100)
            else:
                fig, ax = plt.subplots(grid_size, grid_size+1, figsize=(12, 10), dpi=100)
            for j in range(num_img):
                ax.flat[j].imshow(self.BF_disc_align[i][j][top:bottom, left:right])
                if visual_title:
                    ax.flat[j].set_title(os.path.basename(self.loaded_data_path[i][j])[:15], fontsize=title_font_size)
            
            for a in ax.flat:
                a.axis('off')
            fig.suptitle(self.subfolders[i]+' BF disc align result')
            plt.subplots_adjust(hspace=0.1, wspace=0.1)
            if visual_title:
                fig.tight_layout()
            if _eff_save is not None:
                os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                base, ext = os.path.splitext(_eff_save)
                if not ext:
                    ext = '.png'
                fig.savefig(f"{base}_sub_{i}{ext}", bbox_inches='tight')
                plt.close(fig)
            else:
                plt.show()


    def intensity_integration_image(self, visual_title=True, title_font_size=10, save_figure=False):  
        if self.global_save:
            save_figure = True

        if save_figure:
            _eff_save = self._default_figure_save_path+'/intensity_integration_image'
        else:
            _eff_save = None

        for i in range(len(self.subfolders)):
            num_img = len(self.radial_avg_split[i])
            grid_size = int(np.around(np.sqrt(num_img)))
            if num_img == 1:
                fig, ax = plt.subplots(1, 1, figsize=(5, 5), dpi=100)
                ax = np.array([ax])
            elif (num_img - grid_size**2) <= 0 and (num_img - grid_size**2) > -grid_size:
                fig, ax = plt.subplots(grid_size, grid_size, figsize=(12, 12), dpi=100)
            else:
                fig, ax = plt.subplots(grid_size, grid_size+1, figsize=(12, 10), dpi=100)
            for j in range(num_img):
                sum_map = np.sum(self.radial_avg_split[i][j].data, axis=2)
                ax.flat[j].imshow(sum_map, cmap='inferno')
                if visual_title:
                    ax.flat[j].set_title(os.path.basename(self.loaded_data_path[i][j])[:15], fontsize=title_font_size)
            
            for a in ax.flat:
                a.axis('off')             
            fig.suptitle(self.subfolders[i]+' sum of intensities map')
            plt.subplots_adjust(hspace=0.1, wspace=0.1)
            if visual_title:
                fig.tight_layout()
            if _eff_save is not None:
                os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                base, ext = os.path.splitext(_eff_save)
                if not ext:
                    ext = '.png'
                fig.savefig(f"{base}_sub_{i}{ext}", bbox_inches='tight')
                plt.close(fig)
            else:
                plt.show()


    def basic_setup(self, str_path, from_unit, to_unit, broadening=0.01, 
                    fill_width=0.1, height=None, width=None, threshold=None, 
                    distance=None, prominence=0.001, visual=True, visual_legend=True, save_figure=False):
        if self.global_save:
            save_figure = True

        if save_figure:
            _eff_save = self._default_figure_save_path+'/basic_setup'
        else:
            _eff_save = None

        print("Original scattering vector range = [%.6f, %.6f]"%(0, self.profile_length*self.pixel_size_inv_Ang))
        
        self.str_path = str_path
        self.from_unit = from_unit
        self.to_unit = to_unit

        self.from_ind = int(np.around(from_unit/self.pixel_size_inv_Ang))
        self.to_ind = int(np.around(to_unit/self.pixel_size_inv_Ang))
        self.from_ = self.pixel_size_inv_Ang*self.from_ind
        self.to_ = self.pixel_size_inv_Ang*self.to_ind
        self.x_axis = np.linspace(self.from_, self.to_-self.pixel_size_inv_Ang, self.to_ind-self.from_ind)
        print("Selected scattering vector range = [%.6f, %.6f]"%(self.x_axis.min(), self.x_axis.max()))
        print('Reciprocal pixel size : %.6f (original), %.6f (present)'%(self.pixel_size_inv_Ang, self.x_axis[1]-self.x_axis[0]))

        self.range_ind = [self.from_ind, self.to_ind]
        print('Selected scattering vector index range = [%d, %d]'%(self.range_ind[0], self.range_ind[1]))
        
        if str_path != []:
            int_sf = {}
            peak_sf = {}
            for adr in self.str_path:
                str_name = adr.split('/')[-1].split('.')[0]
                
                crystal = py4DSTEM.process.diffraction.Crystal.from_CIF(adr)
                crystal.calculate_structure_factors(self.to_)
            
                int_sf[str_name] = py4DSTEM.process.diffraction.utils.calc_1D_profile(
                                            self.x_axis,
                                            crystal.g_vec_leng,
                                            crystal.struct_factors_int,
                                            k_broadening=broadening,
                                            int_scale=1.0,
                                            normalize_intensity=True)
                
                peaks = find_peaks(int_sf[str_name], 
                                   height=height, 
                                   width=width, 
                                   threshold=threshold, 
                                   distance=distance, 
                                   prominence=prominence)[0]
                
                peaks = peaks * self.pixel_size_inv_Ang
                peaks = peaks + self.from_

                peak_sf[str_name] = peaks

                if visual or _eff_save is not None:
                    fig, ax = plt.subplots(1, 1, figsize=(8, 6), dpi=100)
                    ax.plot(self.x_axis, int_sf[str_name], 'k-', label=str_name)
                    if visual_legend:
                        ax.legend(loc='right')
    
                    for j, peak in enumerate(peaks):
                        if peak >= self.from_ and peak <= self.to_:
                            print(peak)
                            ax.axvline(peak, ls=':', lw=1.5, c='r')
                            ax.fill_between([peak-fill_width, peak+fill_width], y1=np.max(int_sf[str_name]), y2=np.min(int_sf[str_name]), alpha=0.5, color='orange')
                            ax.text(peak, 1.0, "%d"%(j+1))
                    
                    fig.tight_layout()
                    if _eff_save is not None:
                        os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                        base, ext = os.path.splitext(_eff_save)
                        if not ext:
                            ext = '.png'
                        fig.savefig(f"{base}_{str_name}{ext}", bbox_inches='tight')
                        plt.close(fig)
                    else:
                        plt.show()
            
            if visual or _eff_save is not None:
                int_sf["sum_of_all"] = np.sum(list(int_sf.values()), axis=0)
                fig, ax = plt.subplots(1, 1, figsize=(8, 6), dpi=100)
                ax.plot(self.x_axis, int_sf["sum_of_all"], 'k-', label="sum of all")
                ax.legend(loc='right')
                fig.tight_layout()
                if _eff_save is not None:
                    os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                    base, ext = os.path.splitext(_eff_save)
                    if not ext:
                        ext = '.png'
                    fig.savefig(f"{base}_sum_of_all{ext}", bbox_inches='tight')
                    plt.close(fig)
                else:
                    plt.show()
    
            self.int_sf = int_sf
            self.peak_sf = peak_sf
    
            print('structure name')
            print(*int_sf.keys(), sep="\n")
    

    def sum_radial_profile(self, str_name=None, profile_type="variance", 
                           visual_legend=True, visual_title=True, title_font_size=10,
                           axis_off=True, individual_visual=True, save_figure=False):            
        if self.global_save:
            save_figure = True

        if save_figure:
            _eff_save = self._default_figure_save_path+'/sum_radial_profile'
        else:
            _eff_save = None
        
        fig_tot, ax_tot = plt.subplots(2, 1, figsize=(8, 12), dpi=100)
        
        base, ext = ("", "")
        if _eff_save is not None:
            os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
            base, ext = os.path.splitext(_eff_save)
            if not ext:
                ext = '.png'

        for i in range(len(self.subfolders)):
            num_img = len(self.radial_var_sum_split[i])
            grid_size = int(np.around(np.sqrt(num_img)))

            total_sp = []

            if individual_visual:
                if num_img == 1:
                    fig, ax = plt.subplots(1, 1, figsize=(5, 5), dpi=100)
                    ax = np.array([ax])
                elif (num_img - grid_size**2) <= 0 and (num_img - grid_size**2) > -grid_size:
                    fig, ax = plt.subplots(grid_size, grid_size, figsize=(12, 12), dpi=100)
                else:
                    fig, ax = plt.subplots(grid_size, grid_size+1, figsize=(12, 10), dpi=100)


                fig_sub, ax_sub = plt.subplots(2, 1, figsize=(8, 12), dpi=100)
                ax_sub_twin = ax_sub[1].twinx()

            for j, sp in enumerate(self.radial_var_sum_split[i]):
                if profile_type == "variance":
                    tmp_sp = sp[self.range_ind[0]:self.range_ind[1]]
                elif profile_type == "mean":
                    tmp_sp = self.radial_avg_sum_split[i][j][self.range_ind[0]:self.range_ind[1]]
                else:
                    print("Warning! wrong profile type!")
                    return
                
                total_sp.append(tmp_sp)

                if individual_visual:
                    if profile_type == "variance":
                        ax.flat[j].plot(self.x_axis, tmp_sp, 'k-', label="var_sum")
                    elif profile_type == "mean":
                        ax.flat[j].plot(self.x_axis, tmp_sp, 'k-', label="mean_sum")
                    else:
                        print("Warning! wrong profile type!")
                        return                          
                    
                    if visual_title:
                        ax.flat[j].set_title(os.path.basename(self.loaded_data_path[i][j])[:15], fontsize=title_font_size)
                    if visual_legend:
                        ax.flat[j].legend(loc='upper right')               
                
                    ax_twin = ax.flat[j].twinx()
                    if profile_type == "variance":
                        tmp_ap = self.radial_avg_sum_split[i][j][self.range_ind[0]:self.range_ind[1]]
                        ax_twin.plot(self.x_axis, tmp_ap, 'r:', label="mean_sum")
                    elif profile_type == "mean":
                        tmp_ap = self.radial_var_sum_split[i][j][self.range_ind[0]:self.range_ind[1]]
                        ax_twin.plot(self.x_axis, tmp_ap, 'r:', label="var_sum")
                    else:
                        print("Warning! wrong profile type!")
                        return    
                    if visual_legend:
                        ax_twin.legend(loc='right')
                    
                    if axis_off:
                        ax.flat[j].tick_params(axis="y", labelsize=0, color='white')
                        ax_twin.tick_params(axis="y", labelsize=0, color='white')
                
                    ax_sub[1].plot(self.x_axis, tmp_sp/np.max(tmp_sp), label=self.subfolders[i]+"_"+os.path.basename(self.loaded_data_path[i][j])[:15])
                    ax_sub[1].set_title("max-normalized")
                    ax_sub[0].plot(self.x_axis, tmp_sp, label=self.subfolders[i]+"_"+os.path.basename(self.loaded_data_path[i][j])[:15])
                    ax_sub[0].set_title("without normalization")
                
                    if str_name != None and str_name != []:
                        for key in str_name:
                            ax_sub_twin.plot(self.x_axis, self.int_sf[key], label=key, linestyle=":")
                        ax_sub_twin.legend(loc="right")

            if individual_visual:
                if visual_legend:
                    ax_sub[0].legend(loc="upper right")
                    ax_sub[1].legend(loc="upper right")
                fig.suptitle(self.subfolders[i]+' - scattering vector range %.3f-%.3f (1/Å)'%(self.from_, self.to_))
                fig.tight_layout()

                if profile_type == "variance":
                    fig_sub.suptitle("mean of radial variance profiles - scattering vector range %.3f-%.3f (1/Å)"%(self.from_, self.to_))
                else:
                    fig_sub.suptitle("mean of radial mean profiles - scattering vector range %.3f-%.3f (1/Å)"%(self.from_, self.to_))
                fig_sub.tight_layout()
                
                if _eff_save is not None:
                    fig.savefig(f"{base}_sub_{i}_individual{ext}", bbox_inches='tight')
                    fig_sub.savefig(f"{base}_sub_{i}_summary{ext}", bbox_inches='tight')
                    plt.close(fig)
                    plt.close(fig_sub)

            mean_tot = np.mean(total_sp, axis=0)
            ax_tot[0].plot(self.x_axis, mean_tot, label=self.subfolders[i])
            ax_tot[1].plot(self.x_axis, mean_tot/np.max(mean_tot), label=self.subfolders[i]+" (max-normalized)")
            ax_tot[0].legend(loc="upper right")            
            ax_tot[1].legend(loc="upper right")
            
        if profile_type == "variance":
            fig_tot.suptitle("Compare the mean of radial variance profiles between subfolders")
        else:
            fig_tot.suptitle("Compare the mean of radial mean profiles between subfolders")
        fig_tot.tight_layout()
        if _eff_save is not None:
            fig_tot.savefig(f"{base}_total{ext}", bbox_inches='tight')
            plt.close(fig_tot)
        else:
            plt.show()


    def NMF_decompose(self, num_comp, scale_crop=True, rescale_SI=False, max_normalize=False, rescale_0to1=True, profile_type="variance", verbose=True, tolerance=1E-4, coeff_map_type="absolute", seed=None):
        """seed: sets the NMF input order (and any other random draw of the fit); None draws a new
        one, which is printed and recorded so the fit can be repeated exactly.
        num_comp is the user's declared count; component_sweep can suggest one, but nothing is chosen
        automatically (the report puts the two side by side).
        After the fit: fit_id (from the data the NMF saw, its q values, the samples and scans, the count,
        the seed and the fit settings) and input_id (the same without count, seed and settings) name the
        fit in the run record and in every table made from it; main_ring_q and component_names name
        each component by its loading vector's strongest peak, e.g. 'LV3 (0.276 Å⁻¹)'."""
        
        self.num_comp = num_comp
        self.NMF_profile_type = profile_type
        self.nmf_params = {
            "scale_crop": scale_crop,
            "rescale_SI": rescale_SI,
            "max_normalize": max_normalize,
            "rescale_0to1": rescale_0to1,
            "tolerance": tolerance,
            "coeff_map_type": coeff_map_type
        }
        # NMF - load data
        flat_adr = []
        preloaded_data = []
        if profile_type == "variance":
            for adrs in self.loaded_data_path:
                flat_adr.extend(adrs)
            for sublist in self.radial_var_split:
                preloaded_data.extend(sublist)
        elif profile_type == "mean":
            for adrs in self.loaded_data_mean_path:
                flat_adr.extend(adrs)
            for sublist in self.radial_avg_split:
                preloaded_data.extend(sublist)
        elif profile_type == "zernike":
            for adrs in self.loaded_data_zernike_path:
                flat_adr.extend(adrs)            
            for sublist in self.zernike_split:
                preloaded_data.extend(sublist)
        else:
            print("Warning! wrong profile type!")
            return
        
        # the preloaded profiles were rebinned when loaded (rebin_256), so they are not rebinned again here
        if profile_type == "zernike":
            self.run_SI = feature_extract(flat_adr, dat_dim=3, dat_unit='index j', cr_range=[0, self.zernike_length, 1], 
                                    dat_scale=1, rescale=rescale_SI, DM_file=True, verbose=verbose, rebin_256=False, data_storage=preloaded_data)
        else:
            if scale_crop:
                self.run_SI = feature_extract(flat_adr, dat_dim=3, dat_unit='1/Å', cr_range=[self.from_, self.to_, self.pixel_size_inv_Ang], 
                                        dat_scale=1, rescale=rescale_SI, DM_file=True, verbose=verbose, rebin_256=False, data_storage=preloaded_data)
            else:
                self.run_SI = feature_extract(flat_adr, dat_dim=3, dat_unit='1/Å', cr_range=[self.from_ind, self.to_ind, 1], 
                                        dat_scale=self.pixel_size_inv_Ang, rescale=rescale_SI, DM_file=True, verbose=verbose, rebin_256=False, data_storage=preloaded_data)           

        # NMF - prepare the input dataset
        self.run_SI.make_input(min_val=0.0, max_normalize=max_normalize, rescale_0to1=rescale_0to1, seed=seed)
        self.nmf_seed = self.run_SI.seed
        print("NMF seed = %d (pass seed=%d to repeat this fit)" % (self.nmf_seed, self.nmf_seed))
        if getattr(self, "run_record", None) is not None and getattr(self, "_record_depth", 1) <= 1:
            self.run_record.resolve(seed=self.nmf_seed)   # only when this fit is a recorded step of its own

        # NMF - NMF decomposition and visualization
        self.run_SI.ini_DR(method="nmf", num_comp=num_comp, result_visual=verbose, intensity_range=coeff_map_type, tolerance=tolerance)
        self.nmf_reconstruction_err = getattr(self.run_SI.DR, 'reconstruction_err_', None)

        # the fit's identity (from the data the NMF saw and the fit settings) and each component's main ring
        si = self.run_SI
        samples_flat = [sub for i, sub in enumerate(self.subfolders) for _ in self.loaded_data_path[i]]
        scans = [(sub, os.path.basename(adr), int(c.shape[0]), int(c.shape[1]))
                 for sub, adr, c in zip(samples_flat, flat_adr, si.coeffs_reshape)]
        q = None if profile_type == "zernike" else np.asarray(si.dat_dim_range, dtype=float)
        self.input_id = input_identity(si.dataset_flat, q, scans, profile_type)
        self.fit_settings = {"num_comp": int(num_comp), "seed": int(self.nmf_seed), "tolerance": float(tolerance),
                             "max_iter": int(si.DR.max_iter), "method": "NMF, nndsvda start, mu solver"}
        self.fit_id = fit_identity(self.input_id, self.fit_settings)
        self.main_ring_q = [main_ring(q, v) for v in si.DR_comp_vectors]
        self.component_names = [component_name(lv, qm) for lv, qm in enumerate(self.main_ring_q)]
        print("fit ID %s (NMF input %s) of %s" % (self.fit_id, self.input_id, ", ".join(self.subfolders)))
        print("components: " + "; ".join(self.component_names))
        if getattr(self, "run_record", None) is not None and getattr(self, "_record_depth", 1) <= 1:
            self.run_record.resolve(fit_id=self.fit_id, input_id=self.input_id, fit_samples=list(self.subfolders),
                                    main_ring_q=self.main_ring_q, component_names=self.component_names,
                                    component_count=self._count_check())


    def NMF_result(self, lv_show=None, transparency_percentile=100, visual_title=True, title_font_size=10, save_figure=False):
        if self.global_save:
            save_figure = True

        if save_figure:
            _eff_save = self._default_figure_save_path+'/NMF_result'
        else:
            _eff_save = None

        base, ext = ("", "")
        if _eff_save is not None:
            os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
            base, ext = os.path.splitext(_eff_save)
            if not ext:
                ext = '.png'

        # Loading vectors
        fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi=100)
        for lv in range(self.num_comp):
            if self.NMF_profile_type == "zernike":
                tmp_ax, = ax.plot(self.run_SI.DR_comp_vectors[lv], self.color_rep[lv+1], label=self._component_label(lv))
            else:
                tmp_ax, = ax.plot(self.x_axis, self.run_SI.DR_comp_vectors[lv], self.color_rep[lv+1], label=self._component_label(lv))

            shadow_effect = path_effects.withStroke(linewidth=3, foreground='gray')
            tmp_ax.set_path_effects([shadow_effect])
                
        # ax.set_facecolor("lightgray")
        ax.legend(loc='upper right')
        fig.tight_layout()
        if _eff_save is not None:
            fig.savefig(f"{base}_loading_vectors{ext}", bbox_inches='tight')
            plt.close(fig)
        else:
            plt.show()

        # All coefficient maps in one image plot

        if lv_show == None or lv_show == []:
            if self.num_comp <= len(self.cm_rep)-1:
                num_comp = self.num_comp
                k = 0
                for i in range(len(self.subfolders)):
                    num_img = len(self.radial_var_split[i])
                    grid_size = int(np.around(np.sqrt(num_img)))
                    if num_img == 1:
                        fig, ax = plt.subplots(1, 1, figsize=(5, 5), dpi=100)
                        ax = np.array([ax])
                    elif (num_img - grid_size**2) <= 0 and (num_img - grid_size**2) > -grid_size:
                        fig, ax = plt.subplots(grid_size, grid_size, figsize=(12, 12), dpi=100)
                    else:
                        fig, ax = plt.subplots(grid_size, grid_size+1, figsize=(12, 10), dpi=100)
                    for j in range(num_img):
                        sum_map = np.sum(self.radial_avg_split[i][j].data, axis=2)
                        ax.flat[j].imshow(sum_map, cmap='gray')
                        for lv in range(num_comp):
                            transparency = self.run_SI.coeffs_reshape[k][:, :, lv]/np.max(self.run_SI.coeffs_reshape[k][:, :, lv].flatten())
                            transparency = np.nan_to_num(transparency)
                            if transparency_percentile != 100:
                                transparency[transparency>=np.percentile(self.run_SI.coeffs_reshape[k][:, :, lv].flatten(), transparency_percentile)] = 1.0
                            ax.flat[j].imshow(self.run_SI.coeffs_reshape[k][:, :, lv], 
                                              cmap=self.cm_rep[lv+1], 
                                              alpha=transparency)
                        if visual_title:
                            ax.flat[j].set_title(os.path.basename(self.loaded_data_path[i][j])[:15], fontsize=title_font_size)
                        k += 1
                    for a in ax.flat:
                        a.axis('off')
                    fig.suptitle(self.subfolders[i])
                    plt.subplots_adjust(hspace=0.1, wspace=0.1)
                    if visual_title:
                        fig.tight_layout()
                    if _eff_save is not None:
                        fig.savefig(f"{base}_coeff_maps_sub_{i}{ext}", bbox_inches='tight')
                        plt.close(fig)
                    else:
                        plt.show()
    
            else:
                print("#############################################################################################")
                print("####################################     Caution!      ######################################")
                print("#############################################################################################")
                print('The number of loading vectors exceeds the number of the preset colormaps.')
                print(self.cm_rep[1:])
                print('So, it will show the coefficient maps for only loading vector 1-%d'%(len(self.cm_rep)-1))
                num_comp = len(self.cm_rep)-1
                k = 0
                for i in range(len(self.subfolders)):
                    num_img = len(self.radial_var_split[i])
                    grid_size = int(np.around(np.sqrt(num_img)))
                    if num_img == 1:
                        fig, ax = plt.subplots(1, 1, figsize=(5, 5), dpi=100)
                        ax = np.array([ax])
                    elif (num_img - grid_size**2) <= 0 and (num_img - grid_size**2) > -grid_size:
                        fig, ax = plt.subplots(grid_size, grid_size, figsize=(12, 12), dpi=100)
                    else:
                        fig, ax = plt.subplots(grid_size, grid_size+1, figsize=(12, 10), dpi=100)
                    for j in range(num_img):
                        sum_map = np.sum(self.radial_avg_split[i][j].data, axis=2)
                        ax.flat[j].imshow(sum_map, cmap='gray')
                        for lv in range(num_comp):
                            transparency = self.run_SI.coeffs_reshape[k][:, :, lv]/np.max(self.run_SI.coeffs_reshape[k][:, :, lv].flatten())
                            transparency = np.nan_to_num(transparency)
                            if transparency_percentile != 100:
                                transparency[transparency>=np.percentile(self.run_SI.coeffs_reshape[k][:, :, lv].flatten(), transparency_percentile)] = 1.0
                            ax.flat[j].imshow(self.run_SI.coeffs_reshape[k][:, :, lv], 
                                              cmap=self.cm_rep[lv+1], 
                                              alpha=transparency)
                        if visual_title:
                            ax.flat[j].set_title(os.path.basename(self.loaded_data_path[i][j])[:15], fontsize=title_font_size)
                        k += 1
                    for a in ax.flat:
                        a.axis('off')
                    fig.suptitle(self.subfolders[i])
                    plt.subplots_adjust(hspace=0.1, wspace=0.1)
                    if visual_title:
                        fig.tight_layout()
                    if _eff_save is not None:
                        fig.savefig(f"{base}_coeff_maps_sub_{i}{ext}", bbox_inches='tight')
                        plt.close(fig)
                    else:
                        plt.show()

        elif lv_show != None and lv_show != []:
            print("#############################################################################################")
            print("####################################     Caution!      ######################################")
            print("#############################################################################################")
            num_comp = self.num_comp
            k = 0
            for i in range(len(self.subfolders)):
                num_img = len(self.radial_var_split[i])
                grid_size = int(np.around(np.sqrt(num_img)))
                if num_img == 1:
                    fig, ax = plt.subplots(1, 1, figsize=(5, 5), dpi=100)
                    ax = np.array([ax])
                elif (num_img - grid_size**2) <= 0 and (num_img - grid_size**2) > -grid_size:
                    fig, ax = plt.subplots(grid_size, grid_size, figsize=(12, 12), dpi=100)
                else:
                    fig, ax = plt.subplots(grid_size, grid_size+1, figsize=(12, 10), dpi=100)
                for j in range(num_img):
                    sum_map = np.sum(self.radial_avg_split[i][j].data, axis=2)
                    ax.flat[j].imshow(sum_map, cmap='gray')
                    for c, lvs in enumerate(lv_show):
                        lv = lvs-1
                        if i == 0 and j == 0:
                            print("Color map of loading vector %d = %s"%(lvs, self.cm_rep[c+1]))
                        transparency = self.run_SI.coeffs_reshape[k][:, :, lv]/np.max(self.run_SI.coeffs_reshape[k][:, :, lv].flatten())
                        transparency = np.nan_to_num(transparency)
                        if transparency_percentile != 100:
                            transparency[transparency>=np.percentile(self.run_SI.coeffs_reshape[k][:, :, lv].flatten(), transparency_percentile)] = 1.0
                        ax.flat[j].imshow(self.run_SI.coeffs_reshape[k][:, :, lv], 
                                          cmap=self.cm_rep[c+1], 
                                          alpha=transparency)
                    if visual_title:
                        ax.flat[j].set_title(os.path.basename(self.loaded_data_path[i][j])[:15], fontsize=title_font_size)
                    k += 1
                for a in ax.flat:
                    a.axis('off')
                fig.suptitle(self.subfolders[i])
                plt.subplots_adjust(hspace=0.1, wspace=0.1)
                if visual_title:
                    fig.tight_layout()
                if _eff_save is not None:
                    fig.savefig(f"{base}_coeff_maps_sub_{i}{ext}", bbox_inches='tight')
                    plt.close(fig)
                else:
                    plt.show()            


    def _weak_values(self, measure):
        """One weak-pattern measure ("fit" or "noise", see sendepsic.masks) for every pixel of the current
        fit, as a flat per-scan list (loading order) of (H, W) maps. Both are computed on the NMF input."""
        if not hasattr(self, "run_SI") or getattr(self.run_SI, "coeffs_reshape", None) is None:
            raise ValueError("No NMF fit yet: run NMF_decompose first.")
        si = self.run_SI
        values = _weak_measure_values(measure, si.dataset_flat, si.DR_coeffs, si.DR_comp_vectors)
        maps, k = [], 0
        for c in si.coeffs_reshape:
            n = c.shape[0] * c.shape[1]
            maps.append(values[k:k + n].reshape(c.shape[:2]))
            k += n
        return maps

    def weak_pattern_maps(self, measure="fit"):
        """Maps of a weak-pattern measure for every loaded scan, as [subfolder][scan], to choose a
        weak_limit from (histogram them, or view them beside the scans). "fit": the part of each
        pixel's profile the components leave unexplained; "noise": the profile's noise over its range.
        Neither has units: scaling a pixel's intensity does not change them. Datasets whose per-pixel
        counting noise differs spread differently, so look at each dataset's maps before choosing a limit."""
        return self._split_by_scan(self._weak_values(measure))

    def _component_label(self, lv, ring_only=False):
        """'LV3 (0.276 Å⁻¹)' (or ' (0.276 Å⁻¹)' with ring_only), from the current fit's main rings."""
        names = getattr(self, "component_names", None)
        name = names[lv] if names is not None and lv < len(names) else "LV%d" % (lv + 1)
        if ring_only:
            return name[len("LV%d" % (lv + 1)):]
        return name

    def _split_by_scan(self, per_scan):
        """A flat per-scan list (in loading order) as [subfolder][scan]."""
        out, k = [], 0
        for i in range(len(self.subfolders)):
            n = len(self.radial_var_split[i])
            out.append(list(per_scan[k:k + n]))
            k += n
        return out

    def _component_masks(self, mask_rule="percentile", percentile_threshold=90, share_threshold=0.3,
                         weak_measure=None, weak_limit=None):
        """Masks of every component in every loaded scan from the current NMF fit, under one rule
        (sendepsic.masks.component_masks). Returns (masks per scan, weak-pattern maps per scan, settings)."""
        if not hasattr(self, "run_SI") or getattr(self.run_SI, "coeffs_reshape", None) is None:
            raise ValueError("No NMF fit yet: run NMF_decompose first.")
        values = self._weak_values(weak_measure) if weak_measure is not None else None
        return component_masks(self.run_SI.coeffs_reshape, self.run_SI.DR_comp_vectors, rule=mask_rule,
                               percentile_threshold=percentile_threshold, share_threshold=share_threshold,
                               weak_measure=weak_measure, weak_limit=weak_limit, weak_values=values,
                               pooled_coeffs=self.run_SI.DR_coeffs)

    def NMF_comparison(self, str_name=None, percentile_threshold=90, ref_variance=0.7, 
                       visual_title=True, title_font_size=10, axis_off=True, visual_individual=True, save_figure=False,
                       mask_rule="percentile", share_threshold=0.3, weak_measure=None, weak_limit=None):
        """Component masks and the mean profiles inside them.

        mask_rule: which pixels count for a component (see sendepsic.masks):
          "percentile" (default, today's rule): coefficient above percentile_threshold of that component's
              coefficients pooled over every loaded file;
          "share": the component's share of the pixel's signal is at least share_threshold (a pixel can
              count for several components; the fraction is the area where the component is present);
          "assign": each pixel to the component with the largest share (the area where it dominates).
        weak_measure, weak_limit: the weak-pattern check, the same under every rule (see sendepsic.masks and
          weak_pattern_maps): "fit" (the part of the pixel's profile the components leave unexplained) or
          "noise" (the profile's noise over its range), and the value above which a pixel is a weak pattern
          and counts for no component. Neither measure has units. None (default): no check."""
        if self.global_save:
            save_figure = True

        if save_figure:
            _eff_save = self._default_figure_save_path+'/NMF_comparison'
        else:
            _eff_save = None

        masks, weak, mask_info = self._component_masks(mask_rule, percentile_threshold, share_threshold,
                                                       weak_measure, weak_limit)
        self.mask_rule = mask_rule
        self.mask_settings = mask_info
        self.weak_split = self._split_by_scan(weak)
        self.percentile_threshold = percentile_threshold if mask_rule == "percentile" else None
        print("mask rule: " + mask_info["description"])
        # Show the pixels with high coefficients for each loading vector and the averaged profiles for the mask region
        coeff_split = []
        thresh_coeff_split = []
        lv_mean_split = []
        lv_line = []
        high_coeff_area_split = []
        lv_line_sub = []

        for lv in range(self.num_comp):
            if self.NMF_profile_type == 'zernike':
                lv_tot = np.zeros(self.zernike_length)
            else:
                lv_tot = np.zeros(self.profile_length)
            total_num = 0
            coeff_lv = []
            thresh_coeff_lv = []
            high_coeff_area_lv = []
            lv_mean_lv = []
            fig_lv, ax_lv = plt.subplots(1, 3, figsize=(12, 4), dpi=100)
            if self.NMF_profile_type == 'zernike':
                tmp_ax, = ax_lv[0].plot(self.run_SI.DR_comp_vectors[lv], self.color_rep[lv+1])
            else:
                tmp_ax, = ax_lv[0].plot(self.x_axis, self.run_SI.DR_comp_vectors[lv], self.color_rep[lv+1])

            shadow_effect = path_effects.withStroke(linewidth=3, foreground='gray')
            tmp_ax.set_path_effects([shadow_effect])

            ax_twin = ax_lv[0].twinx()
            if str_name != None and str_name != []:
                for key in str_name:
                    ax_twin.plot(self.x_axis, self.int_sf[key], label=key, linestyle=":")
                ax_twin.legend(loc="right")
            # ax_lv[0].set_facecolor("lightgray")
            fig_lv.suptitle("Loading vector %d"%(lv+1) + self._component_label(lv, ring_only=True))
        
            if mask_rule == "percentile":
                print("threshold coefficient value for loading vector %d = %f"%(lv+1, mask_info["thresholds"][lv]))

            k=0
            sub_lv_line = []
            for i in range(len(self.subfolders)):
                if self.NMF_profile_type == 'zernike':
                    lv_sub = np.zeros(self.zernike_length)
                else:
                    lv_sub = np.zeros(self.profile_length)
                sub_num = 0
                coeff = []
                thresh_coeff = []
                high_coeff_area = []
                lv_mean = []
                num_img = len(self.radial_var_split[i])
                grid_size = int(np.around(np.sqrt(num_img)))
                fig_sub_tot, ax_sub_tot = plt.subplots(1, 1, figsize=(8, 6), dpi=100)
                if visual_individual:
                    if (num_img - grid_size**2) <= 0 and (num_img - grid_size**2) > -grid_size:
                        fig, ax = plt.subplots(grid_size, grid_size*2, figsize=(12*2, 12), dpi=100)
                    else:
                        fig, ax = plt.subplots(grid_size, (grid_size+1)*2, figsize=(12*2, 10), dpi=100)
                    
                for j in range(num_img):
                    coeff.append(self.run_SI.coeffs_reshape[k][:, :, lv])
                    coeff_map = masks[k][:, :, lv].astype(self.run_SI.coeffs_reshape[k].dtype)
                    thresh_coeff.append(coeff_map)
                    area = self.radial_var_split[i][j].axes_manager[0].scale**2 * np.sum(coeff_map)
                    high_coeff_area.append(area)

                    if visual_individual:
                        ax.flat[j*2].imshow(coeff_map, cmap='gray')
                        if visual_title:
                            ax.flat[j*2].set_title(os.path.basename(self.loaded_data_path[i][j])[:15], fontsize=title_font_size)
                        ax.flat[j*2].axis("off")
                    if len(np.where(coeff_map==1)[0]) != 0:
                        tmp_num = len(np.where(coeff_map==1)[0])
                        sub_num += tmp_num
                        total_num += tmp_num
                        if self.NMF_profile_type == "variance":
                            coeff_rv = np.sum(self.radial_var_split[i][j].data[np.where(coeff_map==1)], axis=0)
                            coeff_mean = np.mean(self.radial_var_split[i][j].data[np.where(coeff_map==1)], axis=0)
                        elif self.NMF_profile_type == "mean":
                            coeff_rv = np.sum(self.radial_avg_split[i][j].data[np.where(coeff_map==1)], axis=0)
                            coeff_mean = np.mean(self.radial_avg_split[i][j].data[np.where(coeff_map==1)], axis=0)
                        elif self.NMF_profile_type == "zernike":
                            coeff_rv = np.sum(self.zernike_split[i][j].data[np.where(coeff_map==1)], axis=0)
                            coeff_mean = np.mean(self.zernike_split[i][j].data[np.where(coeff_map==1)], axis=0)
                        else:
                            print("This does not support the current profile type %s"%self.NMF_profile_type)
                            
                        lv_tot += coeff_rv
                        lv_sub += coeff_rv

                        lv_mean.append(coeff_mean)
                        
                        if visual_individual:
                            if self.NMF_profile_type == "zernike":
                                ax.flat[j*2+1].plot(coeff_mean, 'k-')
                            else:
                                ax.flat[j*2+1].plot(self.x_axis, coeff_mean[self.range_ind[0]:self.range_ind[1]], 'k-')
                            if axis_off:
                                ax.flat[j*2+1].tick_params(axis="y", labelsize=0, color='white')
                            #ax.flat[j*2+1].set_ylim(0.0, ref_variance*1.5)
                            #ax.flat[j*2+1].hlines(y=ref_variance, xmin=self.x_axis.min(), xmax=self.x_axis.max(), color="k", linestyle=":", alpha=0.5)
                            #ax.flat[j*2+1].plot(self.x_axis, self.radial_var_sum_split[i][j][self.range_ind[0]:self.range_ind[1]], 'k:', alpha=0.5)
                            ax_lv_contri = ax.flat[j*2+1].twinx()
                            for lva in range(self.num_comp):
                                mean_coeff = np.mean(self.run_SI.coeffs_reshape[k][:, :, lva][np.where(coeff_map==1)])
                                if self.NMF_profile_type == "zernike":
                                    ax_lv_contri.plot(self.run_SI.DR_comp_vectors[lva]*mean_coeff, self.color_rep[lva+1], alpha=0.7)
                                else:
                                    ax_lv_contri.plot(self.x_axis, self.run_SI.DR_comp_vectors[lva]*mean_coeff, self.color_rep[lva+1], alpha=0.7)
                            if visual_title:
                                ax.flat[j*2+1].set_title(os.path.basename(self.loaded_data_path[i][j])[:15], fontsize=title_font_size)
                            ax.flat[j*2+1].set_facecolor("lightgray")
                    else:
                        if self.NMF_profile_type == "zernike":
                            lv_mean.append(np.zeros(self.zernike_length))
                        else:
                            lv_mean.append(np.zeros(self.profile_length))
                        
                    k+=1
                    
                if sub_num != 0:
                    lv_sub /= sub_num
                    
                if self.NMF_profile_type == "zernike":
                    ax_sub_tot.plot(lv_sub, 'k-')
                else:
                    ax_sub_tot.plot(self.x_axis, lv_sub[self.range_ind[0]:self.range_ind[1]], 'k-')
                ax_sub_tot.set_title("sum of profiles for all threshold maps - subfolder by subfolder")
                ax_sub_twin = ax_sub_tot.twinx()
                if str_name != None and str_name != []:
                    for key in str_name:
                        ax_sub_twin.plot(self.x_axis, self.int_sf[key], label=key, linestyle=":")
                    ax_sub_twin.legend(loc="right")
                fig_sub_tot.tight_layout()
                if _eff_save is not None:
                    os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                    base, ext = os.path.splitext(_eff_save)
                    if not ext:
                        ext = '.png'
                    fig_sub_tot.savefig(f"{base}_lv_{lv+1}_sub_{i}_total{ext}", bbox_inches='tight')
                    plt.close(fig_sub_tot)

                if self.NMF_profile_type == "zernike":
                    tmp_ax, = ax_lv[2].plot(lv_sub, c=self.color_rep[i+1], label=self.subfolders[i])
                else:
                    tmp_ax, = ax_lv[2].plot(self.x_axis, lv_sub[self.range_ind[0]:self.range_ind[1]], c=self.color_rep[i+1], label=self.subfolders[i])

                shadow_effect = path_effects.withStroke(linewidth=3, foreground='gray')
                tmp_ax.set_path_effects([shadow_effect])                
                
                if visual_individual:
                    fig.suptitle(self.subfolders[i]+' threshold coefficient map for loading vector %d'%(lv+1))
                    fig.tight_layout()
                    if _eff_save is not None:
                        os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                        base, ext = os.path.splitext(_eff_save)
                        if not ext:
                            ext = '.png'
                        fig.savefig(f"{base}_lv_{lv+1}_sub_{i}{ext}", bbox_inches='tight')
                        plt.close(fig)
                    else:
                        pass  # fig_sub_tot shown below or keep open
                    
                coeff_lv.append(coeff)
                thresh_coeff_lv.append(thresh_coeff)
                high_coeff_area_lv.append(high_coeff_area)
                lv_mean_lv.append(lv_mean)
                sub_lv_line.append(lv_sub)

            lv_line_sub.append(sub_lv_line)
            coeff_split.append(coeff_lv)
            thresh_coeff_split.append(thresh_coeff_lv)
            high_coeff_area_split.append(high_coeff_area_lv)
            lv_mean_split.append(lv_mean_lv)
            
            if total_num != 0:
                lv_tot /= total_num
            lv_line.append(lv_tot)
            if self.NMF_profile_type == "zernike":
                ax_lv[1].plot(lv_tot, 'k-')
            else:
                ax_lv[1].plot(self.x_axis, lv_tot[self.range_ind[0]:self.range_ind[1]], 'k-')
            ax_lv[1].set_title("sum of profiles for all threshold maps - loading vector %d"%(lv+1))
            ax_lv[2].legend()
            fig_lv.tight_layout()
            if _eff_save is not None:
                os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                base, ext = os.path.splitext(_eff_save)
                if not ext:
                    ext = '.png'
                fig_lv.savefig(f"{base}_lv_{lv+1}{ext}", bbox_inches='tight')
                plt.close(fig_lv)

        fig_tot, ax_tot = plt.subplots(1, 1, figsize=(6, 4), dpi=100)
        for l, line in enumerate(lv_line):
            if self.NMF_profile_type == "zernike":
                ax_tot.plot(line, c=self.color_rep[l+1], label='lv %d'%(l+1))
            else:
                ax_tot.plot(self.x_axis, line[self.range_ind[0]:self.range_ind[1]], c=self.color_rep[l+1], label='lv %d'%(l+1))
                
        ax_tot.legend()
        fig_tot.suptitle("Compare the mean of radial profiles between loading vectors")
        fig_tot.tight_layout()
        if _eff_save is not None:
            os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
            base, ext = os.path.splitext(_eff_save)
            if not ext:
                ext = '.png'
            fig_tot.savefig(f"{base}_total{ext}", bbox_inches='tight')
            plt.close(fig_tot)
        else:
            plt.show()
    
        self.coeff_split = coeff_split
        self.thresh_coeff_split = thresh_coeff_split
        self.high_coeff_area_split = high_coeff_area_split
        self.lv_mean_split = lv_mean_split
        self.lv_line_sub = lv_line_sub

        return lv_line


    def high_coeff_area_comparison(self, save_figure=False):
        if self.global_save:
            save_figure = True

        if save_figure:
            _eff_save = self._default_figure_save_path+'/high_coeff_area_comparison'
        else:
            _eff_save = None

        lv_coeff_area_mean = []
        lv_coeff_area_std = []
        for lv in range(self.num_comp):
            lv_coeff_area_sub_mean = []
            lv_coeff_area_sub_std = []
            for i in range(len(self.subfolders)):
                lv_coeff_area_sub_mean.append(np.mean(self.high_coeff_area_split[lv][i]))
                lv_coeff_area_sub_std.append(np.std(self.high_coeff_area_split[lv][i]))
            lv_coeff_area_mean.append(lv_coeff_area_sub_mean)
            lv_coeff_area_std.append(lv_coeff_area_sub_std)
            
        for lv in range(self.num_comp):
            fig, ax = plt.subplots(1, 1, figsize=(15, 6), dpi=100)
            ax.plot(self.subfolders, lv_coeff_area_mean[lv], 'k-')
            ax.scatter(self.subfolders, lv_coeff_area_mean[lv], c='r', marker="*")
            ax.errorbar(self.subfolders, lv_coeff_area_mean[lv], yerr=lv_coeff_area_std[lv], capsize=5, c='b')
            fig.suptitle("Effective high coeffcieint area of loading vector %d by subfolder"%(lv+1))
            # plt.subplots_adjust(hspace=0.02, wspace=0.02)
            fig.tight_layout()
            if _eff_save is not None:
                os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                base, ext = os.path.splitext(_eff_save)
                if not ext:
                    ext = '.png'
                fig.savefig(f"{base}_lv_{lv+1}{ext}", bbox_inches='tight')
                plt.close(fig)
            else:
                plt.show()

        self.lv_coeff_area_mean = lv_coeff_area_mean
        self.lv_coeff_area_std = lv_coeff_area_std


    def NMF_summary_save(self, save=False, also_dp=False, log_scale_dp=True, also_tiff=False, fill_width=0.01, prominence_lv=0.001, prominence_profile=0.001, save_figure=False, save_dir=None):
        if self.global_save:
            save_figure = True

        if save_figure:
            _eff_save = self._default_figure_save_path+'/NMF_summary_save'
        else:
            _eff_save = None

        for i in range(len(self.subfolders)):
            num_img = len(self.radial_var_split[i])
            for j in range(num_img):
                if also_dp:
                    dataset = hs.load(self.loaded_data_path[i][j][:-18]+'corrected_scaled.hspy')
                    if self.rebin_256:
                        dataset = rebin_scan_to_256(dataset)
                
                # outputs go to save_dir, or this run's folder; never into the raw-data folders
                save_path = save_dir if save_dir is not None else self.run_dir
                print("save directory: ", save_path)
                data_name = os.path.basename(self.loaded_data_path[i][j]).split("_")
                data_name = data_name[0]+'_'+data_name[1]
                print("save prefix: ", data_name)
                top, bottom, left, right = self.crop
                fig, ax = plt.subplots(1, 3, figsize=(15, 5), dpi=100)
                ax[0].imshow(self.BF_disc_align[i][j][top:bottom, left:right], cmap='inferno')
                ax[0].set_title("Aligned BF disc")
                ax[0].axis("off")

                sum_map = np.sum(self.radial_avg_split[i][j].data, axis=2)
                ax[1].imshow(sum_map, cmap='inferno')
                ax[1].set_title("Intensity map")
                ax[1].axis("off")                 
        
                rv = self.radial_var_sum_split[i][j]
                ax[2].plot(self.x_axis, rv[self.range_ind[0]:self.range_ind[1]], 'k-', label="var_sum")
                ax[2].set_title("Sum of radial variance/mean profiles")
                ax[2].legend(loc='upper right')
                
                ra = self.radial_avg_sum_split[i][j]
                ax_twin = ax[2].twinx()
                ax_twin.plot(self.x_axis, ra[self.range_ind[0]:self.range_ind[1]], 'r:', label="mean_sum")
                ax_twin.legend(loc='right')

                fig.suptitle(self.subfolders[i]+" - "+os.path.basename(self.loaded_data_path[i][j])[:15])
                fig.tight_layout()
                if save:
                    fig.savefig(save_path+'/'+data_name+"_summary.png")
                if _eff_save is not None:
                    os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                    base, ext = os.path.splitext(_eff_save)
                    if not ext:
                        ext = '.png'
                    fig.savefig(f"{base}_summary_{i}_{j}{ext}", bbox_inches='tight')
                    plt.close(fig)
                else:
                    plt.show()

                if save:
                    sum_map = hs.signals.Signal2D(sum_map)
                    sum_map.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[0].scale
                    sum_map.axes_manager[1].scale = self.radial_var_split[i][j].axes_manager[1].scale
                    sum_map.save(save_path+'/'+data_name+"_intensity_map.hspy", overwrite=True)
                    rv = hs.signals.Signal1D(rv)
                    rv.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[-1].scale
                    rv.save(save_path+'/'+data_name+"_mean_radial_variance_profile.hspy", overwrite=True)
                    ra = hs.signals.Signal1D(ra)
                    ra.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[-1].scale
                    ra.save(save_path+'/'+data_name+"_mean_radial_mean_profile.hspy", overwrite=True)
                    if also_tiff:
                        tifffile.imwrite(save_path+'/'+data_name+"_intensity_map.tif", sum_map.data)
                        tifffile.imwrite(save_path+'/'+data_name+"_mean_radial_variance_profile.tif", rv.data)
                        tifffile.imwrite(save_path+'/'+data_name+"_mean_radial_mean_profile.tif", ra.data)

                for lv in range(self.num_comp):
                    if also_dp:
                        fig_lv, ax_lv = plt.subplots(3, 2, figsize=(14, 21), dpi=100)
                    else:
                        fig_lv, ax_lv = plt.subplots(2, 2, figsize=(14, 14), dpi=100)
                    ax_lv[0, 0].plot(self.x_axis, self.run_SI.DR_comp_vectors[lv], self.color_rep[lv+1])
                    ax_lv[0, 0].set_title("Loading vector %d"%(lv+1) + self._component_label(lv, ring_only=True))
                    peaks = find_peaks(self.run_SI.DR_comp_vectors[lv], prominence=prominence_lv)[0]
                    
                    peaks = peaks * self.pixel_size_inv_Ang
                    peaks = peaks + self.from_
                    print("Peak positions of loading vector %d"%(lv+1))
                    for ip, peak in enumerate(peaks):
                        if peak >= self.from_ and peak <= self.to_:
                            print(peak)
                            ax_lv[0, 0].axvline(peak, ls=':', lw=1.5, c='r')
                            ax_lv[0, 0].fill_between([peak-fill_width, peak+fill_width], y1=np.max(self.run_SI.DR_comp_vectors[lv]), y2=np.min(self.run_SI.DR_comp_vectors[lv]), alpha=0.5, color='orange')
                            ax_lv[0, 0].text(peak, np.max(self.run_SI.DR_comp_vectors[lv]), "%.3f"%(peak))
                    
                    ax_lv[0, 1].plot(self.x_axis, self.lv_mean_split[lv][i][j][self.range_ind[0]:self.range_ind[1]], 'k-')
                    ax_lv[0, 1].set_title("Mean profile for the lv %d coeff threshold map"%(lv+1))
                    peaks = find_peaks(self.lv_mean_split[lv][i][j][self.range_ind[0]:self.range_ind[1]], prominence=prominence_profile)[0]
                    
                    peaks = peaks * self.pixel_size_inv_Ang
                    peaks = peaks + self.from_
                    print("Peak positions of the mean profile")
                    for ip, peak in enumerate(peaks):
                        if peak >= self.from_ and peak <= self.to_:
                            print(peak)
                            ax_lv[0, 1].axvline(peak, ls=':', lw=1.5, c='r')
                            ax_lv[0, 1].fill_between([peak-fill_width, peak+fill_width], 
                                                  y1=np.max(self.lv_mean_split[lv][i][j][self.range_ind[0]:self.range_ind[1]]), 
                                                  y2=np.min(self.lv_mean_split[lv][i][j][self.range_ind[0]:self.range_ind[1]]), 
                                                  alpha=0.5, color='orange')
                            ax_lv[0, 1].text(peak, np.max(self.lv_mean_split[lv][i][j][self.range_ind[0]:self.range_ind[1]]), "%.3f"%(peak))

                    ax_lv[1, 0].imshow(self.coeff_split[lv][i][j], cmap='gray')
                    ax_lv[1, 0].set_title("lv %d coefficient map"%(lv+1))
                    ax_lv[1, 0].axis("off")
                    ax_lv[1, 1].imshow(self.thresh_coeff_split[lv][i][j], cmap='gray')
                    ax_lv[1, 1].set_title("lv %d threshold map"%(lv+1))
                    ax_lv[1, 1].axis("off")

                    if save:
                        coeff_map = hs.signals.Signal2D(self.coeff_split[lv][i][j])
                        coeff_map.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[0].scale
                        coeff_map.axes_manager[1].scale = self.radial_var_split[i][j].axes_manager[1].scale
                        coeff_map.save(save_path+'/'+data_name+"_%d_lv_coeff_map.hspy"%(lv+1), overwrite=True)
                        th_map = hs.signals.Signal2D(self.thresh_coeff_split[lv][i][j])
                        th_map.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[0].scale
                        th_map.axes_manager[1].scale = self.radial_var_split[i][j].axes_manager[1].scale
                        th_map.save(save_path+'/'+data_name+"_%d_lv_coeff_threshold_map.hspy"%(lv+1), overwrite=True)
                        if also_tiff:
                            tifffile.imwrite(save_path+'/'+data_name+"_%d_lv_coeff_map.tif"%(lv+1), coeff_map.data)
                            tifffile.imwrite(save_path+'/'+data_name+"_%d_lv_coeff_threshold_map.tif"%(lv+1), th_map.data)
                    
                    if also_dp and len(np.nonzero(self.thresh_coeff_split[lv][i][j])[0]) != 0:
                        mean_dp = np.sum(dataset.data[np.where(self.thresh_coeff_split[lv][i][j]==1)], axis=0)
                        if save:
                            mean_dp_save = hs.signals.Signal2D(mean_dp)
                            mean_dp_save.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[-1].scale
                            mean_dp_save.axes_manager[1].scale = self.radial_var_split[i][j].axes_manager[-1].scale
                            mean_dp_save.save(save_path+'/'+data_name+"_mean_diffraction_pattern_%d_lv_coeff_threshold_map.hspy"%(lv+1), overwrite=True)
                            if also_tiff:
                                tifffile.imwrite(save_path+'/'+data_name+"_mean_diffraction_pattern_%d_lv_coeff_threshold_map.tif"%(lv+1), mean_dp_save.data)
                                
                        if log_scale_dp:
                            mean_dp[mean_dp <= 0] = 1.0
                            ax_lv[2, 0].imshow(np.log(mean_dp).clip(min=0.0), cmap='gray')
                            ax_lv[2, 0].set_title('(log-scale) Mean diffraction pattern\nfor the high-variance map')
                            ax_lv[2, 0].axis("off")
                        else:
                            ax_lv[2, 0].imshow(mean_dp.clip(min=0.0), cmap='gray')
                            ax_lv[2, 0].set_title('Mean diffraction pattern\nfor the high-variance map')
                            ax_lv[2, 0].axis("off")
                            
                        max_dp = np.max(dataset.data[np.where(self.thresh_coeff_split[lv][i][j]==1)], axis=0)
                        if save:
                            max_dp_save = hs.signals.Signal2D(max_dp)
                            max_dp_save.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[-1].scale
                            max_dp_save.axes_manager[1].scale = self.radial_var_split[i][j].axes_manager[-1].scale
                            max_dp_save.save(save_path+'/'+data_name+"_max_diffraction_pattern_%d_lv_coeff_threshold_map.hspy"%(lv+1), overwrite=True)
                            if also_tiff:
                                tifffile.imwrite(save_path+'/'+data_name+"_max_diffraction_pattern_%d_lv_coeff_threshold_map.tif"%(lv+1), max_dp_save.data)
                                
                        if log_scale_dp:
                            max_dp[max_dp <= 0] = 1.0
                            ax_lv[2, 1].imshow(np.log(max_dp).clip(min=0.0), cmap='gray')
                            ax_lv[2, 1].set_title('(log-scale) Maximum diffraction pattern\nfor the thresholding map')
                            ax_lv[2, 1].axis("off")
                        else:
                            ax_lv[2, 1].imshow(max_dp.clip(min=0.0), cmap='gray')
                            ax_lv[2, 1].set_title('Maximum diffraction pattern\nfor the high-variance map')
                            ax_lv[2, 1].axis("off")

                    fig_lv.tight_layout()
                    if save:
                        fig_lv.savefig(save_path+'/'+data_name+"_NMF_%d_lv_summary.png"%(lv+1))
                    if _eff_save is not None:
                        os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                        base, ext = os.path.splitext(_eff_save)
                        if not ext:
                            ext = '.png'
                        fig_lv.savefig(f"{base}_lv_{lv+1}_{i}_{j}{ext}", bbox_inches='tight')
                        plt.close(fig_lv)
                    else:
                        plt.show()
                    
                if also_dp:
                    del dataset # release the occupied memory

          
    def NMF_summary_save_specific(self, save=False, also_dp=False, log_scale_dp=True, also_tiff=False, fill_width=0.01, prominence_lv=0.001, prominence_profile=0.001, specific_data=[], save_figure=False, save_dir=None):
        if self.global_save:
            save_figure = True

        if save_figure:
            _eff_save = self._default_figure_save_path+'/NMF_summary_save_specific'
        else:
            _eff_save = None

        for i in range(len(self.subfolders)):
            num_img = len(self.radial_var_split[i])
            for j in range(num_img):
                for key in specific_data:
                    if key in self.loaded_data_path[i][j]:
                        if also_dp:
                            dataset = hs.load(self.loaded_data_path[i][j][:-18]+'corrected_scaled.hspy')
                            if self.rebin_256:
                                dataset = rebin_scan_to_256(dataset)

                        # outputs go to save_dir, or this run's folder; never into the raw-data folders
                        save_path = save_dir if save_dir is not None else self.run_dir
                        print("save directory: ", save_path)
                        data_name = os.path.basename(self.loaded_data_path[i][j]).split("_")
                        data_name = data_name[0]+'_'+data_name[1]
                        print("save prefix: ", data_name)
                        top, bottom, left, right = self.crop
                        fig, ax = plt.subplots(1, 3, figsize=(15, 5), dpi=100)
                        ax[0].imshow(self.BF_disc_align[i][j][top:bottom, left:right], cmap='inferno')
                        ax[0].set_title("Aligned BF disc")
                        ax[0].axis("off")

                        sum_map = np.sum(self.radial_avg_split[i][j].data, axis=2)
                        ax[1].imshow(sum_map, cmap='inferno')
                        ax[1].set_title("Intensity map")
                        ax[1].axis("off")                 

                        rv = self.radial_var_sum_split[i][j]
                        ax[2].plot(self.x_axis, rv[self.range_ind[0]:self.range_ind[1]], 'k-', label="var_sum")
                        ax[2].set_title("Sum of radial variance/mean profiles")
                        ax[2].legend(loc='upper right')

                        ra = self.radial_avg_sum_split[i][j]
                        ax_twin = ax[2].twinx()
                        ax_twin.plot(self.x_axis, ra[self.range_ind[0]:self.range_ind[1]], 'r:', label="mean_sum")
                        ax_twin.legend(loc='right')

                        fig.suptitle(self.subfolders[i]+" - "+os.path.basename(self.loaded_data_path[i][j])[:15])
                        fig.tight_layout()
                        if save:
                            fig.savefig(save_path+'/'+data_name+"_summary.png")
                        if _eff_save is not None:
                            os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                            base, ext = os.path.splitext(_eff_save)
                            if not ext:
                                ext = '.png'
                            fig.savefig(f"{base}_summary_{i}_{j}{ext}", bbox_inches='tight')
                            plt.close(fig)
                        else:
                            plt.show()

                        if save:
                            sum_map = hs.signals.Signal2D(sum_map)
                            sum_map.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[0].scale
                            sum_map.axes_manager[1].scale = self.radial_var_split[i][j].axes_manager[1].scale
                            sum_map.save(save_path+'/'+data_name+"_intensity_map.hspy", overwrite=True)
                            rv = hs.signals.Signal1D(rv)
                            rv.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[-1].scale
                            rv.save(save_path+'/'+data_name+"_mean_radial_variance_profile.hspy", overwrite=True)
                            ra = hs.signals.Signal1D(ra)
                            ra.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[-1].scale
                            ra.save(save_path+'/'+data_name+"_mean_radial_mean_profile.hspy", overwrite=True)
                            if also_tiff:
                                tifffile.imwrite(save_path+'/'+data_name+"_intensity_map.tif", sum_map.data)
                                tifffile.imwrite(save_path+'/'+data_name+"_mean_radial_variance_profile.tif", rv.data)
                                tifffile.imwrite(save_path+'/'+data_name+"_mean_radial_mean_profile.tif", ra.data)

                        for lv in range(self.num_comp):
                            if also_dp:
                                fig_lv, ax_lv = plt.subplots(3, 2, figsize=(14, 21), dpi=100)
                            else:
                                fig_lv, ax_lv = plt.subplots(2, 2, figsize=(14, 14), dpi=100)
                            ax_lv[0, 0].plot(self.x_axis, self.run_SI.DR_comp_vectors[lv], self.color_rep[lv+1])
                            ax_lv[0, 0].set_title("Loading vector %d"%(lv+1) + self._component_label(lv, ring_only=True))
                            peaks = find_peaks(self.run_SI.DR_comp_vectors[lv], prominence=prominence_lv)[0]

                            peaks = peaks * self.pixel_size_inv_Ang
                            peaks = peaks + self.from_
                            print("Peak positions of loading vector %d"%(lv+1))
                            for ip, peak in enumerate(peaks):
                                if peak >= self.from_ and peak <= self.to_:
                                    print(peak)
                                    ax_lv[0, 0].axvline(peak, ls=':', lw=1.5, c='r')
                                    ax_lv[0, 0].fill_between([peak-fill_width, peak+fill_width], y1=np.max(self.run_SI.DR_comp_vectors[lv]), y2=np.min(self.run_SI.DR_comp_vectors[lv]), alpha=0.5, color='orange')
                                    ax_lv[0, 0].text(peak, np.max(self.run_SI.DR_comp_vectors[lv]), "%.3f"%(peak))

                            ax_lv[0, 1].plot(self.x_axis, self.lv_mean_split[lv][i][j][self.range_ind[0]:self.range_ind[1]], 'k-')
                            ax_lv[0, 1].set_title("Mean profile for the lv %d coeff threshold map"%(lv+1))
                            peaks = find_peaks(self.lv_mean_split[lv][i][j][self.range_ind[0]:self.range_ind[1]], prominence=prominence_profile)[0]

                            peaks = peaks * self.pixel_size_inv_Ang
                            peaks = peaks + self.from_
                            print("Peak positions of the mean profile")
                            for ip, peak in enumerate(peaks):
                                if peak >= self.from_ and peak <= self.to_:
                                    print(peak)
                                    ax_lv[0, 1].axvline(peak, ls=':', lw=1.5, c='r')
                                    ax_lv[0, 1].fill_between([peak-fill_width, peak+fill_width], 
                                                          y1=np.max(self.lv_mean_split[lv][i][j][self.range_ind[0]:self.range_ind[1]]), 
                                                          y2=np.min(self.lv_mean_split[lv][i][j][self.range_ind[0]:self.range_ind[1]]), 
                                                          alpha=0.5, color='orange')
                                    ax_lv[0, 1].text(peak, np.max(self.lv_mean_split[lv][i][j][self.range_ind[0]:self.range_ind[1]]), "%.3f"%(peak))

                            ax_lv[1, 0].imshow(self.coeff_split[lv][i][j], cmap='gray')
                            ax_lv[1, 0].set_title("lv %d coefficient map"%(lv+1))
                            ax_lv[1, 0].axis("off")
                            ax_lv[1, 1].imshow(self.thresh_coeff_split[lv][i][j], cmap='gray')
                            ax_lv[1, 1].set_title("lv %d threshold map"%(lv+1))
                            ax_lv[1, 1].axis("off")

                            if save:
                                coeff_map = hs.signals.Signal2D(self.coeff_split[lv][i][j])
                                coeff_map.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[0].scale
                                coeff_map.axes_manager[1].scale = self.radial_var_split[i][j].axes_manager[1].scale
                                coeff_map.save(save_path+'/'+data_name+"_%d_lv_coeff_map.hspy"%(lv+1), overwrite=True)
                                th_map = hs.signals.Signal2D(self.thresh_coeff_split[lv][i][j])
                                th_map.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[0].scale
                                th_map.axes_manager[1].scale = self.radial_var_split[i][j].axes_manager[1].scale
                                th_map.save(save_path+'/'+data_name+"_%d_lv_coeff_threshold_map.hspy"%(lv+1), overwrite=True)
                                if also_tiff:
                                    tifffile.imwrite(save_path+'/'+data_name+"_%d_lv_coeff_map.tif"%(lv+1), coeff_map.data)
                                    tifffile.imwrite(save_path+'/'+data_name+"_%d_lv_coeff_threshold_map.tif"%(lv+1), th_map.data)

                            if also_dp and len(np.nonzero(self.thresh_coeff_split[lv][i][j])[0]) != 0:
                                mean_dp = np.sum(dataset.data[np.where(self.thresh_coeff_split[lv][i][j]==1)], axis=0)
                                if save:
                                    mean_dp_save = hs.signals.Signal2D(mean_dp)
                                    mean_dp_save.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[-1].scale
                                    mean_dp_save.axes_manager[1].scale = self.radial_var_split[i][j].axes_manager[-1].scale
                                    mean_dp_save.save(save_path+'/'+data_name+"_mean_diffraction_pattern_%d_lv_coeff_threshold_map.hspy"%(lv+1), overwrite=True)
                                    if also_tiff:
                                        tifffile.imwrite(save_path+'/'+data_name+"_mean_diffraction_pattern_%d_lv_coeff_threshold_map.tif"%(lv+1), mean_dp_save.data)

                                if log_scale_dp:
                                    mean_dp[mean_dp <= 0] = 1.0
                                    ax_lv[2, 0].imshow(np.log(mean_dp).clip(min=0.0), cmap='gray')
                                    ax_lv[2, 0].set_title('(log-scale) Mean diffraction pattern\nfor the high-variance map')
                                    ax_lv[2, 0].axis("off")
                                else:
                                    ax_lv[2, 0].imshow(mean_dp.clip(min=0.0), cmap='gray')
                                    ax_lv[2, 0].set_title('Mean diffraction pattern\nfor the high-variance map')
                                    ax_lv[2, 0].axis("off")

                                max_dp = np.max(dataset.data[np.where(self.thresh_coeff_split[lv][i][j]==1)], axis=0)
                                if save:
                                    max_dp_save = hs.signals.Signal2D(max_dp)
                                    max_dp_save.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[-1].scale
                                    max_dp_save.axes_manager[1].scale = self.radial_var_split[i][j].axes_manager[-1].scale
                                    max_dp_save.save(save_path+'/'+data_name+"_max_diffraction_pattern_%d_lv_coeff_threshold_map.hspy"%(lv+1), overwrite=True)
                                    if also_tiff:
                                        tifffile.imwrite(save_path+'/'+data_name+"_max_diffraction_pattern_%d_lv_coeff_threshold_map.tif"%(lv+1), max_dp_save.data)

                                if log_scale_dp:
                                    max_dp[max_dp <= 0] = 1.0
                                    ax_lv[2, 1].imshow(np.log(max_dp).clip(min=0.0), cmap='gray')
                                    ax_lv[2, 1].set_title('(log-scale) Maximum diffraction pattern\nfor the thresholding map')
                                    ax_lv[2, 1].axis("off")
                                else:
                                    ax_lv[2, 1].imshow(max_dp.clip(min=0.0), cmap='gray')
                                    ax_lv[2, 1].set_title('Maximum diffraction pattern\nfor the high-variance map')
                                    ax_lv[2, 1].axis("off")

                            fig_lv.tight_layout()
                            if save:
                                fig_lv.savefig(save_path+'/'+data_name+"_NMF_%d_lv_summary.png"%(lv+1))
                            if _eff_save is not None:
                                os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                                base, ext = os.path.splitext(_eff_save)
                                if not ext:
                                    ext = '.png'
                                fig_lv.savefig(f"{base}_lv_{lv+1}_{i}_{j}{ext}", bbox_inches='tight')
                                plt.close(fig_lv)
                            else:
                                plt.show()

                        if also_dp:
                            del dataset # release the occupied memory        

                                                
    def _select_data_by_key(self, data_key):
        """Select the one loaded file whose path contains data_key."""
        if data_key is None or str(data_key).strip() == '':
            raise ValueError("data_key is blank. Give a keyword that appears in exactly one loaded file path, "
                             "for example the datetime at the start of its file name.")
        matches = [(i, j) for i in range(len(self.subfolders))
                   for j in range(len(self.radial_var_split[i]))
                   if data_key in self.loaded_data_path[i][j]]
        if len(matches) != 1:
            raise ValueError("data_key '%s' matches %d loaded files; it must match exactly one: %s"
                             %(data_key, len(matches), [self.loaded_data_path[i][j] for i, j in matches]))
        self.sub_ind, self.img_ind = matches[0]
        self.selected_data_path = self.loaded_data_path[self.sub_ind][self.img_ind]

    def effective_small_area(self, data_key, threshold_map="NMF", algorithm="DBSCAN", eps=1.5, min_sample=16, visual_result=True, save_figure=False):
        if self.global_save:
            save_figure = True

        if save_figure:
            _eff_save = self._default_figure_save_path+'/effective_small_area'
        else:
            _eff_save = None

        self.threshold_map_small = threshold_map
        self.clustering_params = {
            "data_key": data_key,
            "threshold_map": threshold_map,
            "algorithm": algorithm,
            "eps": eps,
            "min_sample": min_sample
        }
        if self.threshold_map_small == "NMF":
            self._select_data_by_key(data_key)
            clustered_lv = []                
            for lv in range(self.num_comp):
                binary_map = self.thresh_coeff_split[lv][self.sub_ind][self.img_ind]
                sel_coor = np.nonzero(binary_map)
                X = np.stack((sel_coor[0], sel_coor[1]), axis=1)
                if algorithm == "DBSCAN":
                    db = DBSCAN(eps=eps, min_samples=min_sample)
                elif algorithm == "HDBSCAN":
                    db = HDBSCAN(min_samples=min_sample)
                if len(X) == 0:
                    X = np.array([[0,0]])
                    
                db.fit(X)
                label = db.labels_
                clustered = np.zeros_like(binary_map)
                clustered[X[:, 0], X[:, 1]] = label+1
                clustered_lv.append(clustered)

                if visual_result:
                    fig, ax = plt.subplots(1, 2, figsize=(12, 6), dpi=100)
                    ax[0].imshow(binary_map, cmap='gray')
                    ax[1].imshow(clustered, cmap='tab20')
                    fig.suptitle(self.subfolders[self.sub_ind]+'\nLoading vector %d\n'%(lv+1)+os.path.basename(self.loaded_data_path[self.sub_ind][self.img_ind])[:15]+"\nBefore and After clustering")
                    fig.tight_layout()
                    if _eff_save is not None:
                        os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                        base, ext = os.path.splitext(_eff_save)
                        if not ext:
                            ext = '.png'
                        fig.savefig(f"{base}_lv_{lv+1}{ext}", bbox_inches='tight')
                        plt.close(fig)
                    else:
                        plt.show()
            
            self.clustered_lv = clustered_lv
            
        if self.threshold_map_small == "variance":
            self._select_data_by_key(data_key)

            db = DBSCAN(eps=eps, min_samples=min_sample)
            binary_map = self.thresh_var_split[self.sub_ind][self.img_ind]
            sel_coor = np.nonzero(binary_map)
            X = np.stack((sel_coor[0], sel_coor[1]), axis=1)
            if len(X) == 0:
                X = np.array([[0,0]])
            db.fit(X)
            label = db.labels_
            clustered = np.zeros_like(binary_map)
            clustered[X[:, 0], X[:, 1]] = label+1
            
            if visual_result:
                fig, ax = plt.subplots(1, 2, figsize=(12, 6), dpi=100)
                ax[0].imshow(binary_map, cmap='gray')
                ax[1].imshow(clustered, cmap='tab20')
                fig.suptitle(self.subfolders[self.sub_ind]+' - '+os.path.basename(self.loaded_data_path[self.sub_ind][self.img_ind])[:15]+"\nBefore and After clustering")
                fig.tight_layout()
                if _eff_save is not None:
                    os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                    base, ext = os.path.splitext(_eff_save)
                    if not ext:
                        ext = '.png'
                    fig.savefig(f"{base}_variance{ext}", bbox_inches='tight')
                    plt.close(fig)
                else:
                    plt.show()
            
            self.clustered = clustered
        

    def small_area_investigation(self, visual_cluster=True, visual_dp=False, log_dp=True, save=False, also_tiff=False, virtual_4D=False, save_path=None, boundary_method=None, concave_ratio=None, save_figure=False):
        if self.global_save:
            save_figure = True

        if save_figure:
            _eff_save = self._default_figure_save_path+'/small_area_investigation'
        else:
            _eff_save = None

        if boundary_method is None:
            boundary_method = self.boundary_method
        if concave_ratio is None:
            concave_ratio = self.concave_ratio

        if self.threshold_map_small == 'NMF':
            if virtual_4D:
                dataset = hs.load(self.selected_data_path[:-18]+'corrected_scaled.hspy')
                if self.rebin_256:
                    dataset = rebin_scan_to_256(dataset)

            if save_path is None:
                # this run's folder; never the raw-data folder
                save_path = self.run_dir
            print("save directory: ", save_path)
            data_name = os.path.basename(self.selected_data_path).split("_")
            data_name = data_name[0]+'_'+data_name[1]
            print("save prefix: ", data_name)

            virtual_lv = []
            centroid_lv = []
            boundary_lv = []
            for lv in range(self.num_comp):
                centroid_label = []
                boundary_label = []
                virtual_label = []
                label_cluster = self.clustered_lv[lv]
                label_list = np.unique(label_cluster)
                
                if visual_cluster:
                    fig, ax = plt.subplots(1, 1, figsize=(6, 6), dpi=100)
                    ax.imshow(label_cluster, cmap='tab20')

                for l in label_list[1:]:
                    sel_coor = np.where(label_cluster == l)
                    xy = np.stack((sel_coor[0], sel_coor[1]), axis=1)

                    if boundary_method in ["shapely", "native"]:
                        from shapely.geometry import MultiPoint
                        hull_poly = shapely.concave_hull(MultiPoint(xy), ratio=concave_ratio)
                        if isinstance(hull_poly, Polygon):
                            hull = np.array(hull_poly.exterior.coords)
                        else:
                            hull = xy
                    else:
                        obj = ConcaveHull(xy, 2, use_gpu=self.use_gpu)
                        hull = obj.calculate() # boundary pixel positions

                    com_x, com_y = np.mean(sel_coor[1]), np.mean(sel_coor[0])
                    if visual_cluster:
                        ax.scatter(com_x, com_y, s=15, c='k', marker='*')
                        try:
                            ax.plot(hull[:, 1], hull[:, 0], 'b-')
                            ax.text(com_x, com_y, "%d"%(l))
                            ax.axis("off")
                        except:
                            ax.text(com_x, com_y, "%d"%(l))
                            ax.axis("off")

                    centroid_label.append([com_y, com_x])
                    boundary_label.append(hull)
                
                    if virtual_4D:
                        mean_dp = np.sum(dataset.data[sel_coor], axis=0)
                        max_dp = np.max(dataset.data[sel_coor], axis=0)
                        virtual_label.append(mean_dp)    
                        
                        if save:
                            mean_dp_sig = hs.signals.Signal2D(mean_dp)
                            mean_dp_sig.axes_manager[0].scale = self.radial_var_split[self.sub_ind][self.img_ind].axes_manager[-1].scale
                            mean_dp_sig.axes_manager[1].scale = self.radial_var_split[self.sub_ind][self.img_ind].axes_manager[-1].scale
                            mean_dp_sig.save(save_path+'/'+data_name+"_mean_diffraction_pattern_%d_lv_%02d_cluster.hspy"%(lv+1, l), overwrite=True)
                            if also_tiff:
                                tifffile.imwrite(save_path+'/'+data_name+"_mean_diffraction_pattern_%02d_lv_%02d_cluster.tif"%(lv+1, l), mean_dp_sig.data)

                            max_dp_sig = hs.signals.Signal2D(max_dp)
                            max_dp_sig.axes_manager[0].scale = self.radial_var_split[self.sub_ind][self.img_ind].axes_manager[-1].scale
                            max_dp_sig.axes_manager[1].scale = self.radial_var_split[self.sub_ind][self.img_ind].axes_manager[-1].scale
                            max_dp_sig.save(save_path+'/'+data_name+"_max_diffraction_pattern_%d_lv_%02d_cluster.hspy"%(lv+1, l), overwrite=True)
                            if also_tiff:
                                tifffile.imwrite(save_path+'/'+data_name+"_max_diffraction_pattern_%02d_lv_%02d_cluster.tif"%(lv+1, l), max_dp_sig.data)

                    if visual_dp:
                        fig_dp, ax_dp = plt.subplots(1, 2, figsize=(10, 5), dpi=100)
                        if log_dp:
                            mean_dp_log = mean_dp.copy()
                            max_dp_log = max_dp.copy()
                            mean_dp_log[np.where(mean_dp_log<=0)] = 1.0
                            max_dp_log[np.where(max_dp_log<=0)] = 1.0
                            ax_dp[0].imshow(np.log(mean_dp_log).clip(min=0), cmap='gray')
                            ax_dp[1].imshow(np.log(max_dp_log).clip(min=0), cmap='gray')
                        else:
                            ax_dp[0].imshow(mean_dp.clip(min=0), cmap='gray')
                            ax_dp[1].imshow(max_dp.clip(min=0), cmap='gray')    
                        fig_dp.suptitle(self.subfolders[self.sub_ind]+" - "+os.path.basename(self.selected_data_path)[:15]+'\n%02d lv %02d cluster'%(lv+1, l))

                if _eff_save is not None:
                    os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                    base, ext = os.path.splitext(_eff_save)
                    if not ext:
                        ext = '.png'
                    if visual_cluster:
                        fig.savefig(f"{base}_lv_{lv+1}_cluster{ext}", bbox_inches='tight')
                        plt.close(fig)
                    if visual_dp:
                        fig_dp.savefig(f"{base}_lv_{lv+1}_dp{ext}", bbox_inches='tight')
                        plt.close(fig_dp)
                else:
                    plt.show()
                centroid_lv.append(centroid_label)
                boundary_lv.append(boundary_label)
                virtual_lv.append(virtual_label)

            self.centroid_lv = centroid_lv
            self.boundary_lv = boundary_lv
            
            if virtual_4D:
                self.virtual_lv = virtual_lv
            if 'dataset' in locals():
                del dataset
            import gc
            gc.collect()
            

        if self.threshold_map_small == 'variance':
            if virtual_4D:
                dataset = hs.load(self.selected_data_path[:-18]+'corrected_scaled.hspy')
                if self.rebin_256:
                    dataset = rebin_scan_to_256(dataset)

            if save_path is None:
                # this run's folder; never the raw-data folder
                save_path = self.run_dir
            print("save directory: ", save_path)
            data_name = os.path.basename(self.selected_data_path).split("_")
            data_name = data_name[0]+'_'+data_name[1]
            print("save prefix: ", data_name)

            label_cluster = self.clustered
            label_list = np.unique(label_cluster)
            print(label_list)

            fig, ax = plt.subplots(1, 1, figsize=(6, 6), dpi=100)
            ax.imshow(label_cluster, cmap='tab20')

            centroid_label = []
            boundary_label = []
            virtual_label = []
            for l in label_list[1:]:
                sel_coor = np.where(label_cluster == l)
                xy = np.stack((sel_coor[0], sel_coor[1]), axis=1)

                if boundary_method in ["shapely", "native"]:
                    from shapely.geometry import MultiPoint
                    hull_poly = shapely.concave_hull(MultiPoint(xy), ratio=concave_ratio)
                    if isinstance(hull_poly, Polygon):
                        hull = np.array(hull_poly.exterior.coords)
                    else:
                        hull = xy
                else:
                    obj = ConcaveHull(xy, 2, use_gpu=self.use_gpu)
                    hull = obj.calculate() # boundary pixel positions

                com_x, com_y = np.mean(sel_coor[1]), np.mean(sel_coor[0])
                ax.scatter(com_x, com_y, s=15, c='k', marker='*')
                try:
                    ax.plot(hull[:, 1], hull[:, 0], 'b-')
                    ax.text(com_x, com_y, "%d"%(l))
                    ax.axis("off")
                except:
                    ax.text(com_x, com_y, "%d"%(l))
                    ax.axis("off")

                centroid_label.append([com_y, com_x])
                boundary_label.append(hull)

                if virtual_4D:
                    mean_dp = np.sum(dataset.data[sel_coor], axis=0)
                    max_dp = np.max(dataset.data[sel_coor], axis=0)     
                    virtual_label.append(mean_dp)
                    
                    if save:
                        mean_dp_sig = hs.signals.Signal2D(mean_dp)
                        mean_dp_sig.axes_manager[0].scale = self.radial_var_split[self.sub_ind][self.img_ind].axes_manager[-1].scale
                        mean_dp_sig.axes_manager[1].scale = self.radial_var_split[self.sub_ind][self.img_ind].axes_manager[-1].scale
                        mean_dp_sig.save(save_path+'/'+data_name+"_mean_diffraction_pattern_%d_lv_%02d_cluster.hspy"%(lv+1, l), overwrite=True)
                        if also_tiff:
                            tifffile.imwrite(save_path+'/'+data_name+"_mean_diffraction_pattern_%02d_lv_%02d_cluster.tif"%(lv+1, l), mean_dp_sig.data)

                        max_dp_sig = hs.signals.Signal2D(max_dp)
                        max_dp_sig.axes_manager[0].scale = self.radial_var_split[self.sub_ind][self.img_ind].axes_manager[-1].scale
                        max_dp_sig.axes_manager[1].scale = self.radial_var_split[self.sub_ind][self.img_ind].axes_manager[-1].scale
                        max_dp_sig.save(save_path+'/'+data_name+"_max_diffraction_pattern_%d_lv_%02d_cluster.hspy"%(lv+1, l), overwrite=True)
                        if also_tiff:
                            tifffile.imwrite(save_path+'/'+data_name+"_max_diffraction_pattern_%02d_lv_%02d_cluster.tif"%(lv+1, l), max_dp_sig.data)

                if visual_dp:
                    fig_dp, ax_dp = plt.subplots(1, 2, figsize=(12, 6), dpi=100)
                    if log_dp:
                        mean_dp_log = mean_dp.copy()
                        max_dp_log = max_dp.copy()
                        mean_dp_log[np.where(mean_dp_log<=0)] = 1.0
                        max_dp_log[np.where(max_dp_log<=0)] = 1.0
                        ax_dp[0].imshow(np.log(mean_dp_log).clip(min=0), cmap='gray')
                        ax_dp[1].imshow(np.log(max_dp_log).clip(min=0), cmap='gray')
                    else:
                        ax_dp[0].imshow(mean_dp.clip(min=0), cmap='gray')
                        ax_dp[1].imshow(max_dp.clip(min=0), cmap='gray')                    
                    fig_dp.suptitle(self.subfolders[self.sub_ind]+" - "+os.path.basename(self.selected_data_path)[:15]+'\n%02d lv %02d cluster'%(lv+1, l))

            if _eff_save is not None:
                os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                base, ext = os.path.splitext(_eff_save)
                if not ext:
                    ext = '.png'
                fig.savefig(f"{base}_variance_cluster{ext}", bbox_inches='tight')
                plt.close(fig)
                if visual_dp:
                    fig_dp.savefig(f"{base}_variance_dp{ext}", bbox_inches='tight')
                    plt.close(fig_dp)
            else:
                plt.show()
            self.centroid_label = centroid_label
            self.boundary_label = boundary_label
            if virtual_4D:
                self.virtual_label = virtual_label
            if 'dataset' in locals():
                del dataset
            import gc
            gc.collect()


    def overlap_check(self, visual_lv=False, save_figure=False):
        if self.global_save:
            save_figure = True

        if save_figure:
            _eff_save = self._default_figure_save_path+'/overlap_check'
        else:
            _eff_save = None

        if self.threshold_map_small == 'NMF':
            fig_tot, ax_tot = plt.subplots(1, 1, figsize=(6, 6), dpi=100)
            for lv in range(self.num_comp):
                label_cluster = self.clustered_lv[lv]
                label_list = np.unique(label_cluster).astype(int)
                if visual_lv:
                    fig, ax = plt.subplots(1, 2, figsize=(12, 6), dpi=100)
                    ax[0].imshow(label_cluster, cmap='tab20')
                for l in range(0, len(label_list)-1, 1):
                    try:
                        ax_tot.fill(self.boundary_lv[lv][l][:, 1], self.boundary_lv[lv][l][:, 0], 
                                facecolor=self.color_rep[lv+1], 
                                edgecolor=self.color_rep[lv+1], linewidth=3, alpha=0.5)
                        ax_tot.axis("off")
                    
                        if visual_lv:
                            ax[0].scatter(self.centroid_lv[lv][l][1], self.centroid_lv[lv][l][0], s=15, c='k', marker='*')
                            ax[0].text(self.centroid_lv[lv][l][1], self.centroid_lv[lv][l][0], "%d"%(l+1))
                            ax[0].plot(self.boundary_lv[lv][l][:, 1], self.boundary_lv[lv][l][:, 0], 'b-')
                            ax[0].axis("off")

                            ax[1].imshow(np.zeros_like(label_cluster), alpha=0.0)
                            ax[1].fill(self.boundary_lv[lv][l][:, 1], self.boundary_lv[lv][l][:, 0], 
                                    facecolor=self.color_rep[lv+1], 
                                    edgecolor=self.color_rep[lv+1], linewidth=3, alpha=0.5)
                            ax[1].set_xticks([])
                            ax[1].set_yticks([])
                            ax[1].set_xticklabels([])
                            ax[1].set_yticklabels([])
                            ax[1].set_facecolor('lightgray')
                            ax[1].axis("off")
                    
                    except:
                        ax_tot.axis("off")

                if visual_lv:
                    fig.tight_layout()
            
            ax_tot.set_xticks([])
            ax_tot.set_yticks([])
            ax_tot.set_xticklabels([])
            ax_tot.set_yticklabels([])
            ax_tot.set_facecolor("lightgray")
            fig_tot.tight_layout()
            if _eff_save is not None:
                os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                base, ext = os.path.splitext(_eff_save)
                if not ext:
                    ext = '.png'
                fig_tot.savefig(f"{base}_overlap{ext}", bbox_inches='tight')
                plt.close(fig_tot)
            else:
                plt.show()
            
        else:
            return


    def _add_to_means(self, i, j, lv, points):
        """Adds the profiles (and EDX spectra and moments) of these pixels of scan j of sample i to a component's sums."""
        key, at = 'sub_index_%d_LV%d'%(i+1, lv+1), (points[:, 0], points[:, 1])
        if self.simult_edx and self.edx_range_flag:
            self.mean_edx[key] += np.sum(self.edx_split[i][j].data[at], axis=0)
        if self.zernike:
            self.mean_zernike[key] += np.sum(self.zernike_split[i][j].data[at], axis=0)
        self.mean_rvp[key] += np.sum(self.radial_var_split[i][j].data[at], axis=0)
        self.mean_rmp[key] += np.sum(self.radial_avg_split[i][j].data[at], axis=0)
        self.num_pixel[key] += len(points)
        self.data_num_pixel[key] += len(points)

    def single_phase_investigation(self, visual=True, fig_save=False, dp_shape=[515, 515], crop_ind=[0, 515, 0, 515],
                                   eps=4.5, min_sample=30, virtual_4D=True, diff_size=False, size_list=None, cut_too_large=2/3,
                                   boundary_method=None, fill_method=None, concave_ratio=None, save_figure=False,
                                   average_over="mask", areas=None):
        """Averages the profiles (and EDX spectra and moments) of every component in every sample, and groups the mask
        pixels into areas where one pattern per grain is needed.

        average_over: the pixels averaged.
            "mask" (default): every pixel of the component's high-coefficient mask, once. No clustering, no outline.
            "areas": the pixels inside the outlines of the areas (the rule before January 2027). The clustering drops
            pixels that are isolated or in small grains, more of them where a component is rare, and the outlines add
            pixels that are not in the mask, so the average depends on the sample's grain sizes.
        areas: True makes the areas (DBSCAN: eps in pixels, min_sample; each area's outline is filled), False does not,
        None makes them only when they are needed: for virtual_4D (one summed pattern per area, for orientation mapping)
        or for average_over="areas". Without areas, eps to fill_method have no effect and the area lists stay empty.

        cut_too_large: an area whose filled outline covers more than this share of its scan is left out (of the patterns
        and of average_over="areas"), and listed (printed, in too_large_areas and in the run record). Default 2/3 (owner,
        20 Dec 2026): DBSCAN joins a dense mask into one area over nearly the whole scan, which is not one crystal. None
        keeps every area. The masks, the per-scan table's fractions and average_over="mask" are not changed by it.

        The areas' patterns (virtual_4D) go to area_patterns.h5 in the run folder after every scan, so memory does not
        grow with the number of scans; dp_storage[key] still reads like the list it was (see sendepsic.patterns)."""
        if self.global_save:
            save_figure = True        

        if save_figure:
            _eff_save = self._default_figure_save_path+'/single_phase_investigation'
        else:
            _eff_save = None        

        boundary_method_val = boundary_method if boundary_method is not None else self.boundary_method
        fill_method_val = fill_method if fill_method is not None else self.fill_method
        concave_ratio_val = concave_ratio if concave_ratio is not None else self.concave_ratio

        if average_over not in ("mask", "areas"):
            raise ValueError('average_over: "mask" (every pixel of the component\'s mask) or "areas" (the pixels inside the areas\' outlines)')
        if areas is None:
            areas = bool(virtual_4D) or average_over == "areas"
        elif not areas and (virtual_4D or average_over == "areas"):
            raise ValueError("areas=False: %s needs the areas" % ('average_over="areas"' if average_over == "areas" else
                             "virtual_4D=True (one pattern per area)"))
        self.average_over, self.areas_made = average_over, bool(areas)
        print("profiles and spectra: averaged over " + ("every pixel of each component's mask" if average_over == "mask" else
              "the pixels inside the areas' outlines") + ("" if areas else "; no areas are made (areas=True makes them)"))

        self.mean_edx = {}
        self.mean_zernike = {}
        self.mean_rvp = {}
        self.mean_rmp = {}
        self.num_pixel = {}
        self.dp_storage = {}
        pattern_file = self.run_path("area_patterns.h5")
        if virtual_4D and os.path.exists(pattern_file):       # replaced by the patterns of this call; without new patterns
            os.remove(pattern_file)                           # it stays, as it may belong to a finished run that was loaded
        self.dp_num_pixel = {}
        self.dp_mask_pixel = {}
        self.dp_source = {}
        self.mask_num_pixel = {}       # mask pixels inside the areas
        self.area_num_pixel = {}       # pixels inside the areas' outlines
        self.area_in_mask = {}         # mask pixels inside at least one outline, each counted once
        self.area_not_in_mask = {}     # other pixels inside at least one outline, each counted once
        self.component_num_pixel = {}  # every pixel of the component's mask
        self.num_areas = {}
        self.failed_outlines = []
        self.too_large_areas = []      # (scan, component, area number, pixels, share of the scan)
        self.cluster_settings_per_scan = []
        for s in range(len(self.subfolders)):
            if self.simult_edx and self.edx_range_flag:    
                for i in range(self.num_comp):
                    self.mean_edx['sub_index_%d_LV%d'%(s+1, i+1)] = np.zeros(self.edx_dim)
                    
            if self.zernike:
                for i in range(self.num_comp):
                    self.mean_zernike['sub_index_%d_LV%d'%(s+1, i+1)] = np.zeros(self.zernike_length)
                    
            for i in range(self.num_comp):
                self.mean_rvp['sub_index_%d_LV%d'%(s+1, i+1)] = np.zeros(self.profile_length)

            for i in range(self.num_comp):
                self.mean_rmp['sub_index_%d_LV%d'%(s+1, i+1)] = np.zeros(self.profile_length)

            for i in range(self.num_comp):
                self.num_pixel['sub_index_%d_LV%d'%(s+1, i+1)] = 0

            for i in range(self.num_comp):
                key = 'sub_index_%d_LV%d'%(s+1, i+1)
                self.dp_storage[key] = PatternList(pattern_file, key)
                # pixels summed into each saved pattern (its outline) and the area's mask pixels
                self.dp_num_pixel['sub_index_%d_LV%d'%(s+1, i+1)] = []
                self.dp_mask_pixel['sub_index_%d_LV%d'%(s+1, i+1)] = []
                # per pattern: the scan's datetime, the file's position in the subfolder and the
                # area's position in that file's area list (pos_lv_pixel_split), to map results back
                self.dp_source['sub_index_%d_LV%d'%(s+1, i+1)] = []
                self.mask_num_pixel['sub_index_%d_LV%d'%(s+1, i+1)] = 0
                self.area_num_pixel['sub_index_%d_LV%d'%(s+1, i+1)] = 0
                self.area_in_mask['sub_index_%d_LV%d'%(s+1, i+1)] = 0
                self.area_not_in_mask['sub_index_%d_LV%d'%(s+1, i+1)] = 0
                self.component_num_pixel['sub_index_%d_LV%d'%(s+1, i+1)] = 0
                self.num_areas['sub_index_%d_LV%d'%(s+1, i+1)] = 0


        self.num_lv_pixel_split = []
        self.pos_lv_pixel_split = []
        self.clustered_lv_split = []
        self.centroid_lv_split = []
        self.boundary_lv_split = []
        for i in range(len(self.subfolders)):
            self.sub_num_pixel = []
            self.sub_pos_pixel = []
            self.sub_clustered_lv = []
            self.sub_centroid_lv = []
            self.sub_boundary_lv = []

            for j, adr in enumerate(self.loaded_data_path[i]):
                print(adr)
                self.data_num_pixel = {}
                for lv in range(self.num_comp):
                    self.data_num_pixel['sub_index_%d_LV%d'%(i+1, lv+1)] = 0

                self.data_pos_pixel = {}
                for lv in range(self.num_comp):
                    self.data_pos_pixel['sub_index_%d_LV%d'%(i+1, lv+1)] = []

                data_key = os.path.basename(adr)[:15]
                
                size = self.radial_avg_split[i][j].data.shape[1]
                
                if diff_size:
                    min_size = np.min(size_list)
                    min_sample_used = int(min_sample*size/min_size)
                else:
                    min_sample_used = min_sample
                if areas:
                    self.effective_small_area(data_key=data_key, threshold_map="NMF", eps=eps, min_sample=min_sample_used, visual_result=False)
                    self.cluster_settings_per_scan.append({"file": os.path.basename(adr), "eps": eps, "min_sample": min_sample_used,
                                                           "scan_step": _format_scan_step(self.scan_step_split[i][j])})

                    # the per-area patterns are summed below over each area's outline pixels, so the 4D data is
                    # loaded here rather than there
                    self.small_area_investigation(visual_cluster=False, visual_dp=False, save=False, also_tiff=False, virtual_4D=False,
                                                  boundary_method=boundary_method_val, concave_ratio=concave_ratio_val)
                else:
                    self._select_data_by_key(data_key)
                    self.clustered_lv = [np.zeros(np.shape(self.thresh_coeff_split[lv][i][j])) for lv in range(self.num_comp)]
                    self.centroid_lv = [[] for _ in range(self.num_comp)]
                    self.boundary_lv = [[] for _ in range(self.num_comp)]

                self.sub_clustered_lv.append(self.clustered_lv)
                self.sub_centroid_lv.append(self.centroid_lv)
                self.sub_boundary_lv.append(self.boundary_lv)
                
                if virtual_4D:
                    dataset = hs.load(self.selected_data_path[:-18]+'corrected_scaled.hspy')
                    if self.rebin_256:
                        dataset = rebin_scan_to_256(dataset)
                    data4d = dataset.data
                
                fig, ax = plt.subplots(1, 1, figsize=(5, 5))
                ax.imshow(np.sum(self.radial_avg_split[self.sub_ind][self.img_ind].data, axis=2), cmap="gray")
                failed_outlines = []
                for lv in range(self.num_comp):
                    mask = np.asarray(self.thresh_coeff_split[lv][i][j]) > 0
                    mask_points = np.argwhere(mask)
                    covered = np.zeros(mask.shape, dtype=bool)      # pixels inside at least one of the component's outlines
                    self.component_num_pixel['sub_index_%d_LV%d'%(i+1, lv+1)] += len(mask_points)
                    if average_over == "mask" and len(mask_points):
                        self._add_to_means(i, j, lv, mask_points)
                        if not areas:
                            ax.scatter(mask_points[:, 1], mask_points[:, 0], s=0.5, color=self.color_rep[lv+1], alpha=0.5)
                    label_cluster = self.clustered_lv[lv]
                    label_list = np.unique(label_cluster).astype(int)
                    for l in range(0, len(label_list)-1, 1):
                        area_label = label_list[l+1]
                        try:
                            hull = self.boundary_lv[lv][l]
                            if fill_method_val == "scipy":
                                cluster_mask = (label_cluster == area_label)
                                filled_mask = binary_fill_holes(cluster_mask)
                                inside_points = np.argwhere(filled_mask)
                                if hull is not None and len(hull) > 0:
                                    inside_points = np.vstack((inside_points, hull))
                                inside_points = np.unique(inside_points, axis=0).astype(int)
                            elif fill_method_val in ["path", "matplotlib"]:
                                polygon = Polygon(hull)
                                x_min, y_min, x_max, y_max = polygon.bounds
                                
                                grid_y, grid_x = np.mgrid[int(x_min):int(x_max), int(y_min):int(y_max)]
                                # Pre-cast to float32: mpath.Path.contains_points internally converts
                                # int64 -> float64, creating a hidden transient copy that doubles
                                # peak memory. float32 avoids this and halves the allocation.
                                grid_pts = np.stack((grid_y.ravel(), grid_x.ravel()), axis=1).astype(np.float32)
                                del grid_y, grid_x  # free immediately; grid_pts holds the data
                                path = mpath.Path(hull.astype(np.float32))
                                inside = path.contains_points(grid_pts, radius=-1e-9)
                                inside_points = grid_pts[inside].astype(int)
                                del grid_pts, inside  # free large intermediates before vstack
                                
                                inside_points = np.vstack((inside_points, hull))
                                inside_points = np.unique(inside_points, axis=0).astype(int)
                            else:
                                polygon = Polygon(hull)
                                x_min, y_min, x_max, y_max = polygon.bounds
                                
                                grid_y, grid_x = np.mgrid[int(x_min):int(x_max), int(y_min):int(y_max)]
                                grid_pts = np.stack((grid_y.ravel(), grid_x.ravel()), axis=1)
                                pts_geom = shapely.points(grid_pts)
                                inside = shapely.contains(polygon, pts_geom)
                                inside_points = grid_pts[inside]
                                
                                inside_points = np.vstack((inside_points, hull))
                                inside_points = np.unique(inside_points, axis=0).astype(int)
                            
                        except Exception as err:
                            # the outline could not be filled: the area keeps its own mask pixels
                            inside_points = np.argwhere(label_cluster == area_label).astype(int)
                            failed_outlines.append((lv+1, l+1, len(inside_points), type(err).__name__))

                        share = len(inside_points) / label_cluster.size
                        if cut_too_large is not None and share > cut_too_large:
                            self.too_large_areas.append((data_key, "LV%d" % (lv+1), l+1, len(inside_points), round(share, 3)))
                            print("%s: LV%d area %d covers %.0f%% of the scan (%d pixels), more than the limit of %.0f%%, and is left out"
                                  % (data_key, lv+1, l+1, 100*share, len(inside_points), 100*cut_too_large))
                            self.data_pos_pixel['sub_index_%d_LV%d'%(i+1, lv+1)].append([])
                        else:                           
                            ax.scatter(inside_points[:, 1], inside_points[:, 0], s=0.5, color=self.color_rep[lv+1], alpha=0.5)
                            
                            if average_over == "areas":
                                self._add_to_means(i, j, lv, inside_points)
                            self.area_num_pixel['sub_index_%d_LV%d'%(i+1, lv+1)] += len(inside_points)
                            covered[inside_points[:, 0], inside_points[:, 1]] = True
                            n_mask = int(np.sum(label_cluster == area_label))
                            self.mask_num_pixel['sub_index_%d_LV%d'%(i+1, lv+1)] += n_mask
                            self.num_areas['sub_index_%d_LV%d'%(i+1, lv+1)] += 1
                            if virtual_4D:
                                # summed in chunks of pixels to bound the memory of the indexed copy
                                pattern = np.zeros(data4d.shape[2:], dtype=np.float64)
                                for c in range(0, len(inside_points), 128):
                                    chunk = inside_points[c:c+128]
                                    pattern += np.sum(data4d[chunk[:, 0], chunk[:, 1]], axis=0, dtype=np.float64)
                                self.dp_storage['sub_index_%d_LV%d'%(i+1, lv+1)].append(pattern[crop_ind[0]:crop_ind[1], crop_ind[2]:crop_ind[3]].copy())
                                self.dp_num_pixel['sub_index_%d_LV%d'%(i+1, lv+1)].append(len(inside_points))
                                self.dp_mask_pixel['sub_index_%d_LV%d'%(i+1, lv+1)].append(n_mask)
                                self.dp_source['sub_index_%d_LV%d'%(i+1, lv+1)].append(
                                    (data_key, j, len(self.data_pos_pixel['sub_index_%d_LV%d'%(i+1, lv+1)])))
                                del pattern
                            # Store as numpy array (not .tolist()) to avoid ~5x Python object overhead
                            self.data_pos_pixel['sub_index_%d_LV%d'%(i+1, lv+1)].append(inside_points)
                            del inside_points  # free immediately; stored reference above keeps it alive
                    self.area_in_mask['sub_index_%d_LV%d'%(i+1, lv+1)] += int(np.sum(covered & mask))
                    self.area_not_in_mask['sub_index_%d_LV%d'%(i+1, lv+1)] += int(np.sum(covered & ~mask))

                if failed_outlines:
                    print("%s: %d area outlines could not be filled, so those areas use their mask pixels only "
                          "(LV, area number, pixels, error): %s"%(os.path.basename(adr), len(failed_outlines), failed_outlines))
                self.failed_outlines.append([os.path.basename(adr), failed_outlines])
                
                if fig_save:
                    fig.savefig("%s_%s_single_phase_area.png"%(self.subfolders[i], data_key), dpi=100)
                if visual:            
                    ax.set_xticks([])
                    ax.set_yticks([])
                    ax.set_xticklabels([])
                    ax.set_yticklabels([])  
                    fig.tight_layout()
                if _eff_save is not None:
                    os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                    base, ext = os.path.splitext(_eff_save)
                    if not ext:
                        ext = '.png'
                    fig.savefig(f"{base}_sub_{i}_data_{j}{ext}", bbox_inches='tight')
                    plt.close(fig)
                elif visual:
                    plt.show()
                plt.close(fig)
                        
                self.sub_num_pixel.append(self.data_num_pixel)
                self.sub_pos_pixel.append(self.data_pos_pixel)
                if virtual_4D:
                    del dataset, data4d
                    flush_all(self.dp_storage)
                import gc
                gc.collect()
            self.num_lv_pixel_split.append(self.sub_num_pixel)
            self.pos_lv_pixel_split.append(self.sub_pos_pixel)
            self.clustered_lv_split.append(self.sub_clustered_lv)
            self.centroid_lv_split.append(self.sub_centroid_lv)
            self.boundary_lv_split.append(self.sub_boundary_lv)

        if getattr(self, "run_record", None) is not None:
            self.run_record.resolve(average_over=average_over, areas_made=self.areas_made, pixels_averaged=dict(self.num_pixel),
                                    mask_pixels=dict(self.component_num_pixel), mask_pixels_in_areas=dict(self.area_in_mask),
                                    cluster_settings_per_scan=self.cluster_settings_per_scan,
                                    failed_outlines=self.failed_outlines,
                                    cut_too_large=cut_too_large, too_large_areas=self.too_large_areas,
                                    areas_per_component={k: v for k, v in self.num_areas.items()},
                                    pattern_file=os.path.basename(pattern_file) if os.path.exists(pattern_file) else None)


    def scattering_range_of_interest(self, profile_type="variance", str_name=None, fill_width=0.1, height=None, width=None, threshold=None, distance=None, prominence=0.001, save_figure=False):
        if self.global_save:
            save_figure = True

        if save_figure:
            _eff_save = self._default_figure_save_path+'/scattering_range_of_interest'
        else:
            _eff_save = None        

        if width != None:
            width = width/self.pixel_size_inv_Ang

        if distance != None:
            distance = distance/self.pixel_size_inv_Ang
        
        # sum of radial variance profile by subfolder
        total_sum_split = []
        if profile_type == "variance":
            for split in self.radial_var_sum_split:
                total_sum_split.append(np.mean(split, axis=0))
        elif profile_type == "mean":
            for split in self.radial_avg_sum_split:
                total_sum_split.append(np.mean(split, axis=0))  
        else:
            print("Warning! wrong profile type!")
            return

        peak_sub = {}
        for i, sp in enumerate(total_sum_split):
            fig, ax = plt.subplots(1, 1, figsize=(8, 6), dpi=100)
            tmp_sp = sp[self.range_ind[0]:self.range_ind[1]]
            if np.max(tmp_sp) != 0:
                tmp_sp /= np.max(tmp_sp)

            peaks = find_peaks(tmp_sp, height=height, 
                               width=width, 
                               threshold=threshold, 
                               distance=distance, 
                               prominence=prominence)[0]
            
            peaks = peaks * self.pixel_size_inv_Ang
            peaks = peaks + self.from_
            peak_sub[self.subfolders[i]] = peaks
            
            tmp_ax, = ax.plot(self.x_axis, tmp_sp, c=self.color_rep[i+1], label=self.subfolders[i])
            shadow_effect = path_effects.withStroke(linewidth=3, foreground='gray')
            tmp_ax.set_path_effects([shadow_effect])

            if str_name != None and str_name != []:
                ax_twin = ax.twinx()
                for key in str_name:
                    ax_twin.plot(self.x_axis, self.int_sf[key], label=key, linestyle=":")
                ax_twin.legend(loc="right")

            for j, peak in enumerate(peaks):
                if peak >= self.from_ and peak <= self.to_:
                    print("%d peak position (1/Å):\t"%(j+1), peak)
                    ax.axvline(peak, ls=':', lw=1.5, c=self.color_rep[i+1])
                    ax.fill_between([peak-fill_width, peak+fill_width], y1=np.max(tmp_sp), y2=np.min(tmp_sp), alpha=0.5, color='orange')
                    ax.text(peak, 1.0, "%d"%(j+1))

            ax.set_xlabel('scattering vector (1/Å)')
            # ax.set_facecolor("lightgray")
            ax.legend(loc="right")
            fig.tight_layout()
            if _eff_save is not None:
                os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                base, ext = os.path.splitext(_eff_save)
                if not ext:
                    ext = '.png'
                fig.savefig(f"{base}_sub_{i}{ext}", bbox_inches='tight')
                plt.close(fig)
            else:
                plt.show()

        self.peak_sub = peak_sub

        # Windows found on all subfolders together, so every subfolder is mapped with the same
        # windows. Each subfolder's profile is scaled to its own maximum and weighs the same.
        scaled = []
        for sp in total_sum_split:
            tmp_sp = np.asarray(sp[self.range_ind[0]:self.range_ind[1]], dtype=float)
            if np.max(tmp_sp) != 0:
                tmp_sp = tmp_sp / np.max(tmp_sp)
            scaled.append(tmp_sp)
        pooled = np.mean(scaled, axis=0)
        if np.max(pooled) != 0:
            pooled = pooled / np.max(pooled)
        peaks_all = find_peaks(pooled, height=height,
                               width=width,
                               threshold=threshold,
                               distance=distance,
                               prominence=prominence)[0]
        peaks_all = peaks_all * self.pixel_size_inv_Ang + self.from_
        self.peak_all = peaks_all
        self.peak_half_width = fill_width
        self.peak_profile_type = profile_type
        if getattr(self, "run_record", None) is not None:
            self.run_record.resolve(windows=[[p - fill_width, p + fill_width] for p in peaks_all])

        print("Windows found on all subfolders together (used for every subfolder):")
        fig, ax = plt.subplots(1, 1, figsize=(8, 6), dpi=100)
        for i, tmp_sp in enumerate(scaled):
            ax.plot(self.x_axis, tmp_sp, c=self.color_rep[i+1], lw=1, alpha=0.6, label=self.subfolders[i])
        ax.plot(self.x_axis, pooled, c='k', lw=2, label="all subfolders")
        for j, peak in enumerate(peaks_all):
            print("%d peak position (1/Å):\t"%(j+1), peak, "  window: %.4f ~ %.4f"%(peak-fill_width, peak+fill_width))
            ax.axvline(peak, ls=':', lw=1.5, c='k')
            ax.fill_between([peak-fill_width, peak+fill_width], y1=np.max(pooled), y2=np.min(pooled), alpha=0.5, color='orange')
            ax.text(peak, 1.0, "%d"%(j+1))
        ax.set_xlabel('scattering vector (1/Å)')
        ax.legend(loc="right")
        fig.tight_layout()
        if _eff_save is not None:
            os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
            base, ext = os.path.splitext(_eff_save)
            if not ext:
                ext = '.png'
            fig.savefig(f"{base}_all_subfolders{ext}", bbox_inches='tight')
            plt.close(fig)
        else:
            plt.show()


    def variance_map(self, sv_range=None, peaks=None, fill_width=0.1, visual_title=True, save_figure=False):
        if self.global_save:
            save_figure = True

        if save_figure:
            _eff_save = self._default_figure_save_path+'/variance_map'
        else:
            _eff_save = None       

        if peaks != None:
            for i, peak in enumerate(peaks):
                sv_range = [peak-fill_width, peak+fill_width]
                mean_var_map = []
                std_var_map = []
                for i in range(len(self.subfolders)):
                    num_img = len(self.radial_var_split[i])
                    grid_size = int(np.around(np.sqrt(num_img)))
                    if num_img == 1:
                        fig, ax = plt.subplots(1, 1, figsize=(5, 5), dpi=100)
                        ax = np.array([ax])
                    elif (num_img - grid_size**2) <= 0 and (num_img - grid_size**2) > -grid_size:
                        fig, ax = plt.subplots(grid_size, grid_size, figsize=(12, 12), dpi=100)
                    else:
                        fig, ax = plt.subplots(grid_size, grid_size+1, figsize=(12, 10), dpi=100)
                    for j in range(num_img):
                        var_map = np.sum(self.radial_var_split[i][j].isig[sv_range[0]:sv_range[1]].data, axis=2)
                        mean_var_map.append(np.mean(var_map))
                        std_var_map.append(np.std(var_map))
                        ax.flat[j].imshow(var_map, cmap='inferno')
                        if visual_title:
                            ax.flat[j].set_title(os.path.basename(self.loaded_data_path[i][j])[:15])
                    for a in ax.flat:
                        a.axis('off')
                    fig.suptitle(self.subfolders[i]+' - scattering vector range %.3f-%.3f (1/Å)'%(sv_range[0], sv_range[1]))
                    plt.subplots_adjust(hspace=0.1, wspace=0.1)
                    if visual_title:
                        fig.tight_layout()
                    if _eff_save is not None:
                        os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                        base, ext = os.path.splitext(_eff_save)
                        if not ext:
                            ext = '.png'
                        fig.savefig(f"{base}_peak_{p}_sub_{i}{ext}", bbox_inches='tight')
                        plt.close(fig)
                    else:
                        plt.show()
                
        
                # to specify the absolute threshold value to make the binary variance map
                total_num = 0
                fig, ax = plt.subplots(1, 1, figsize=(10, 6), dpi=100)
                for i in range(0, len(self.subfolders)):
                    num_img = len(self.radial_var_split[i])
                    if i == 0:
                        num_range = np.arange(0, num_img)
                        ax.plot(num_range, mean_var_map[:num_img], c=self.color_rep[i+1], marker='s', label=self.subfolders[i])
                        ax.errorbar(num_range, mean_var_map[:num_img], yerr=std_var_map[:num_img], capsize=5, c=self.color_rep[i+1])
                
                    else:
                        num_range = np.arange(total_num, total_num+num_img)
                        ax.plot(num_range, mean_var_map[total_num:total_num+num_img], c=self.color_rep[i+1], marker='s', label=self.subfolders[i])
                        ax.errorbar(num_range, mean_var_map[total_num:total_num+num_img], 
                                    yerr=std_var_map[total_num:total_num+num_img], capsize=5, c=self.color_rep[i+1])
                    total_num += num_img
                ax.grid()
                ax.legend()
                fig.suptitle("mean and standard deviation of the variance maps above")
                fig.tight_layout()
                if _eff_save is not None:
                    os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                    base, ext = os.path.splitext(_eff_save)
                    if not ext:
                        ext = '.png'
                    fig.savefig(f"{base}_peak_{p}_mean_std{ext}", bbox_inches='tight')
                    plt.close(fig)
                else:
                    plt.show()
            
        elif sv_range != None and sv_range != []:
            self.sv_range = sv_range
            mean_var_map = []
            std_var_map = []
            for i in range(len(self.subfolders)):
                num_img = len(self.radial_var_split[i])
                grid_size = int(np.around(np.sqrt(num_img)))
                if num_img == 1:
                    fig, ax = plt.subplots(1, 1, figsize=(5, 5), dpi=100)
                    ax = np.array([ax])
                elif (num_img - grid_size**2) <= 0 and (num_img - grid_size**2) > -grid_size:
                    fig, ax = plt.subplots(grid_size, grid_size, figsize=(12, 12), dpi=100)
                else:
                    fig, ax = plt.subplots(grid_size, grid_size+1, figsize=(12, 10), dpi=100)
                for j in range(num_img):
                    var_map = np.sum(self.radial_var_split[i][j].isig[self.sv_range[0]:self.sv_range[1]].data, axis=2)
                    mean_var_map.append(np.mean(var_map))
                    std_var_map.append(np.std(var_map))
                    ax.flat[j].imshow(var_map, cmap='inferno')
                    if visual_title:
                        ax.flat[j].set_title(os.path.basename(self.loaded_data_path[i][j])[:15])
                for a in ax.flat:
                    a.axis('off')
                fig.suptitle(self.subfolders[i]+' - scattering vector range %.3f-%.3f (1/Å)'%(self.sv_range[0], self.sv_range[1]))
                plt.subplots_adjust(hspace=0.1, wspace=0.1)
                if visual_title:
                    fig.tight_layout()
                if _eff_save is not None:
                    os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                    base, ext = os.path.splitext(_eff_save)
                    if not ext:
                        ext = '.png'
                    fig.savefig(f"{base}_svrange_sub_{i}{ext}", bbox_inches='tight')
                    plt.close(fig)
                else:
                    plt.show()
            
    
            # to specify the absolute threshold value to make the binary variance map
            total_num = 0
            fig, ax = plt.subplots(1, 1, figsize=(10, 6), dpi=100)
            for i in range(0, len(self.subfolders)):
                num_img = len(self.radial_var_split[i])
                if i == 0:
                    num_range = np.arange(0, num_img)
                    ax.plot(num_range, mean_var_map[:num_img], c=self.color_rep[i+1], marker='s', label=self.subfolders[i])
                    ax.errorbar(num_range, mean_var_map[:num_img], yerr=std_var_map[:num_img], capsize=5, c=self.color_rep[i+1])
            
                else:
                    num_range = np.arange(total_num, total_num+num_img)
                    ax.plot(num_range, mean_var_map[total_num:total_num+num_img], c=self.color_rep[i+1], marker='s', label=self.subfolders[i])
                    ax.errorbar(num_range, mean_var_map[total_num:total_num+num_img], 
                                yerr=std_var_map[total_num:total_num+num_img], capsize=5, c=self.color_rep[i+1])
                total_num += num_img
            ax.grid()
            ax.legend()
            fig.suptitle("mean and standard deviation of the variance maps above")
            fig.tight_layout()
            if _eff_save is not None:
                os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                base, ext = os.path.splitext(_eff_save)
                if not ext:
                    ext = '.png'
                fig.savefig(f"{base}_svrange_mean_std{ext}", bbox_inches='tight')
                plt.close(fig)
            else:
                plt.show()
        
        else:
            print("The scattering vector range must be specified!")
            return
 

    def high_variance_map(self, abs_threshold=None, peaks=None, fill_width=0.1, percentile_threshold=90, visual_title=True, save_figure=False):
        if self.global_save:
            save_figure = True

        if save_figure:
            _eff_save = self._default_figure_save_path+'/high_variance_map'
        else:
            _eff_save = None   

        # binary variance map (leave only large variances for the range specified above)
        # abosulte variance map threshold (pixel value > abs_threshold will be 1, otherwise it will be 0)
        if peaks != None:
            for p, peak in enumerate(peaks):
                fig_tot, ax_tot = plt.subplots(1, 2, figsize=(16, 6), dpi=100)
                sp_tot = np.zeros(self.profile_length)
                total_num = 0
                sv_range = [peak-fill_width, peak+fill_width]
                
                for i in range(len(self.subfolders)):
                    sp_sub = np.zeros(self.profile_length)
                    sub_num = 0
                    num_img = len(self.radial_var_split[i])
                    grid_size = int(np.around(np.sqrt(num_img)))
                if num_img == 1:
                    fig, ax = plt.subplots(1, 1, figsize=(5, 5), dpi=100)
                    ax = np.array([ax])
                elif (num_img - grid_size**2) <= 0 and (num_img - grid_size**2) > -grid_size:
                    fig, ax = plt.subplots(grid_size, grid_size, figsize=(12, 12), dpi=100)
                else:
                    fig, ax = plt.subplots(grid_size, grid_size+1, figsize=(12, 10), dpi=100)
                    for j in range(num_img):
                        var_map = np.sum(self.radial_var_split[i][j].isig[sv_range[0]:sv_range[1]].data, axis=2)
                        abs_threshold = np.percentile(var_map, percentile_threshold)
                        var_map[var_map<=abs_threshold] = 0
                        var_map[var_map>abs_threshold] = 1
                        ax.flat[j].imshow(var_map, cmap='gray')
                        if visual_title:
                            ax.flat[j].set_title(os.path.basename(self.loaded_data_path[i][j])[:15]+"_threshold value=%f"%abs_threshold)

                        tmp_num = len(np.where(var_map==1)[0])
                        total_num += tmp_num
                        sub_num += tmp_num
                        sp_tot += np.sum(self.radial_var_split[i][j].data[np.where(var_map==1)], axis=0)
                        sp_sub += np.sum(self.radial_var_split[i][j].data[np.where(var_map==1)], axis=0)

                    if sub_num != 0:
                        sp_sub /= sub_num
                    ax_tot[1].plot(self.x_axis, sp_sub[self.range_ind[0]:self.range_ind[1]], c=self.color_rep[i], label=self.subfolders[i])
                    
                    for a in ax.flat:
                        a.axis('off')
                    fig.suptitle(self.subfolders[i]+' - scattering vector range %.3f-%.3f (1/Å)'%(sv_range[0], sv_range[1]))
                    plt.subplots_adjust(hspace=0.1, wspace=0.1)
                    if visual_title:
                        fig.tight_layout()

                ax_tot[1].legend()
                if total_num != 0:
                    sp_tot /= total_num
                ax_tot[0].plot(self.x_axis, sp_tot[self.range_ind[0]:self.range_ind[1]], 'k-')
                fig_tot.tight_layout()
                if _eff_save is not None:
                    os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                    base, ext = os.path.splitext(_eff_save)
                    if not ext:
                        ext = '.png'
                    fig_tot.savefig(f"{base}_peaks_{p}{ext}", bbox_inches='tight')
                    plt.close(fig_tot)
                else:
                    plt.show()

        elif abs_threshold == None and percentile_threshold != None:
            # an abs_threshold given by the user takes precedence over the percentile
            thresh_var_split = []
            fig_tot, ax_tot = plt.subplots(1, 2, figsize=(16, 6), dpi=100)
            sp_tot = np.zeros(self.profile_length)
            total_num = 0

            # to obtain the threshold value
            temp_stored_values = []
            for i in range(len(self.subfolders)):
                num_img = len(self.radial_var_split[i])
                for j in range(num_img):
                    var_map = np.sum(self.radial_var_split[i][j].isig[self.sv_range[0]:self.sv_range[1]].data, axis=2)
                    temp_stored_values.extend(var_map.flatten().tolist())
            self.abs_threshold = np.percentile(temp_stored_values, percentile_threshold)
            self.threshold_rule = "percentile %s, pooled over every loaded file"%percentile_threshold

            # leave the pixels of the high variances
            for i in range(len(self.subfolders)):
                sp_sub = np.zeros(self.profile_length)
                sub_num = 0
                thresh_var = []
                num_img = len(self.radial_var_split[i])
                grid_size = int(np.around(np.sqrt(num_img)))
                if num_img == 1:
                    fig, ax = plt.subplots(1, 1, figsize=(5, 5), dpi=100)
                    ax = np.array([ax])
                elif (num_img - grid_size**2) <= 0 and (num_img - grid_size**2) > -grid_size:
                    fig, ax = plt.subplots(grid_size, grid_size, figsize=(12, 12), dpi=100)
                else:
                    fig, ax = plt.subplots(grid_size, grid_size+1, figsize=(12, 10), dpi=100)
                for j in range(num_img):
                    var_map = np.sum(self.radial_var_split[i][j].isig[self.sv_range[0]:self.sv_range[1]].data, axis=2)
                    var_map[var_map<=self.abs_threshold] = 0
                    var_map[var_map>self.abs_threshold] = 1
                    thresh_var.append(var_map)
                    ax.flat[j].imshow(var_map, cmap='gray')
                    if visual_title:
                        ax.flat[j].set_title(os.path.basename(self.loaded_data_path[i][j])[:15])

                    tmp_num = len(np.where(var_map==1)[0])
                    total_num += tmp_num
                    sub_num += tmp_num
                    sp_tot += np.sum(self.radial_var_split[i][j].data[np.where(var_map==1)], axis=0)
                    sp_sub += np.sum(self.radial_var_split[i][j].data[np.where(var_map==1)], axis=0)
                if sub_num != 0:
                    sp_sub /= sub_num
                ax_tot[1].plot(self.x_axis, sp_sub[self.range_ind[0]:self.range_ind[1]], c=self.color_rep[i], label=self.subfolders[i])
                
                for a in ax.flat:
                    a.axis('off')
                fig.suptitle(self.subfolders[i]+' - scattering vector range %.3f-%.3f (1/Å)'%(self.sv_range[0], self.sv_range[1]))
                plt.subplots_adjust(hspace=0.1, wspace=0.1)
                if visual_title:
                    fig.tight_layout()
                thresh_var_split.append(thresh_var)
                
            ax_tot[1].legend()
            if total_num != 0:
                sp_tot /= total_num
            ax_tot[0].plot(self.x_axis, sp_tot[self.range_ind[0]:self.range_ind[1]], 'k-')
            fig_tot.tight_layout()
            if _eff_save is not None:
                os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                base, ext = os.path.splitext(_eff_save)
                if not ext:
                    ext = '.png'
                fig_tot.savefig(f"{base}_percentile{ext}", bbox_inches='tight')
                plt.close(fig_tot)
            else:
                plt.show()
                
            self.thresh_var_split = thresh_var_split
            return sp_tot

        elif abs_threshold != None:     
            thresh_var_split = []
            self.abs_threshold = abs_threshold
            self.threshold_rule = "absolute value given by the user"
            fig_tot, ax_tot = plt.subplots(1, 2, figsize=(16, 6), dpi=100)
            sp_tot = np.zeros(self.profile_length)
            total_num = 0
            
            for i in range(len(self.subfolders)):
                sp_sub = np.zeros(self.profile_length)
                sub_num = 0
                thresh_var = []
                num_img = len(self.radial_var_split[i])
                grid_size = int(np.around(np.sqrt(num_img)))
                if num_img == 1:
                    fig, ax = plt.subplots(1, 1, figsize=(5, 5), dpi=100)
                    ax = np.array([ax])
                elif (num_img - grid_size**2) <= 0 and (num_img - grid_size**2) > -grid_size:
                    fig, ax = plt.subplots(grid_size, grid_size, figsize=(12, 12), dpi=100)
                else:
                    fig, ax = plt.subplots(grid_size, grid_size+1, figsize=(12, 10), dpi=100)
                for j in range(num_img):
                    var_map = np.sum(self.radial_var_split[i][j].isig[self.sv_range[0]:self.sv_range[1]].data, axis=2)
                    var_map[var_map<=self.abs_threshold] = 0
                    var_map[var_map>self.abs_threshold] = 1
                    thresh_var.append(var_map)
                    ax.flat[j].imshow(var_map, cmap='gray')
                    if visual_title:
                        ax.flat[j].set_title(os.path.basename(self.loaded_data_path[i][j])[:15])
                    
                    tmp_num = len(np.where(var_map==1)[0])
                    total_num += tmp_num
                    sub_num += tmp_num                    
                    sp_tot += np.sum(self.radial_var_split[i][j].data[np.where(var_map==1)], axis=0)
                    sp_sub += np.sum(self.radial_var_split[i][j].data[np.where(var_map==1)], axis=0)
                    
                if sub_num != 0:
                    sp_sub /= sub_num
                ax_tot[1].plot(self.x_axis, sp_sub[self.range_ind[0]:self.range_ind[1]], c=self.color_rep[i], label=self.subfolders[i])
                
                for a in ax.flat:
                    a.axis('off')
                fig.suptitle(self.subfolders[i]+' - scattering vector range %.3f-%.3f (1/Å)'%(self.sv_range[0], self.sv_range[1]))
                fig.tight_layout()
                thresh_var_split.append(thresh_var)
                
            ax_tot[1].legend()
            if total_num != 0:
                sp_tot /= total_num
            ax_tot[0].plot(self.x_axis, sp_tot[self.range_ind[0]:self.range_ind[1]], 'k-')
            fig_tot.tight_layout()
            if _eff_save is not None:
                os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                base, ext = os.path.splitext(_eff_save)
                if not ext:
                    ext = '.png'
                fig_tot.savefig(f"{base}_abs_threshold{ext}", bbox_inches='tight')
                plt.close(fig_tot)
            else:
                plt.show()
                
            self.thresh_var_split = thresh_var_split
            return sp_tot
            
        else:
            print("The absolute threshold value or the percentile threshold must be specified")
            return

    
    def Xcorrel(self, str_name=None, profile_type="mean", visual_title=True, save_figure=False):
        if self.global_save:
            save_figure = True

        if save_figure:
            _eff_save = self._default_figure_save_path+'/Xcorrel'
        else:
            _eff_save = None

        xcor_val_split = []
        xcor_sh_split = []

        self.xcor_profile = profile_type
        self.xcor_str = str_name
        
        for i in range(len(self.subfolders)):
            num_img = len(self.radial_var_split[i])
            xcor_val_list = []
            xcor_sh_list = []
            for j in range(num_img):
                if profile_type=="variance":
                    var_data = self.radial_var_split[i][j].data
                elif profile_type=="mean":
                    var_data = self.radial_avg_split[i][j].data
                else:
                    print("Warning! wrong profile type!")
                    return
                    
                xcor_val = []
                xcor_sh = []
                for sy in range(var_data.shape[0]):
                    for sx in range(var_data.shape[1]):
                        sp = var_data[sy, sx][self.range_ind[0]:self.range_ind[1]]
                        xcor = np.correlate(self.int_sf[str_name]/np.max(self.int_sf[str_name]), sp/np.max(sp), mode='full')
                        xcor_val.append(np.max(xcor))
                        # in 'full' mode zero lag sits at index len(sp)-1; a profile lying s bins
                        # above the reference in q peaks at index len(sp)-1-s
                        xcor_sh.append((len(sp) - 1) - np.argmax(xcor))
                xcor_val = np.asarray(xcor_val).reshape(var_data.shape[:2])
                # shift of each pixel's profile from the reference, in 1/Å; positive = at higher q
                xcor_sh = np.asarray(xcor_sh).reshape(var_data.shape[:2])*self.pixel_size_inv_Ang
                xcor_val_list.append(xcor_val)
                xcor_sh_list.append(xcor_sh)
            xcor_val_split.append(xcor_val_list)
            xcor_sh_split.append(xcor_sh_list)

        self.xcor_val_split = xcor_val_split
        self.xcor_sh_split = xcor_sh_split

        for i in range(len(self.subfolders)):
            num_img = len(self.radial_var_split[i])
            grid_size = int(np.around(np.sqrt(num_img)))
            if (num_img - grid_size**2) <= 0 and (num_img - grid_size**2) > -grid_size:
                fig, ax = plt.subplots(grid_size, grid_size*2, figsize=(12*2, 12), dpi=100)
            else:
                fig, ax = plt.subplots(grid_size, (grid_size+1)*2, figsize=(12*2, 10), dpi=100)
            for j in range(num_img):     
                ax.flat[j*2].imshow(xcor_val_split[i][j], cmap='inferno')
                if visual_title:
                    ax.flat[j*2].set_title(self.loaded_data_path[i][j][-29:-14])
                ax.flat[j*2].axis("off")
        
                ax.flat[j*2+1].hist(xcor_val_split[i][j].flatten(), bins=100)
                ax.flat[j*2+1].set_title("cross-correlation values")
                ax.flat[j*2+1].set_facecolor("lightgray")
        
            fig.suptitle(self.subfolders[i]+' cross-correlation - value')
            fig.tight_layout()
            if _eff_save is not None:
                os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                base, ext = os.path.splitext(_eff_save)
                if not ext:
                    ext = '.png'
                fig.savefig(f"{base}_sub_{i}{ext}", bbox_inches='tight')
                plt.close(fig)
            else:
                plt.show()

    
    def high_Xcorr(self, value_threshold=5.0, shift_threshold=0.3, visual_title=True, save_figure=False):
        if self.global_save:
            save_figure = True

        if save_figure:
            _eff_save = self._default_figure_save_path+'/high_Xcorr'
        else:
            _eff_save = None

        thresh_xcor_split = []
        fig_tot, ax_tot = plt.subplots(1, 2, figsize=(16, 6), dpi=100)
        sp_tot = np.zeros(self.profile_length)
        total_num = 0
        for i in range(len(self.subfolders)):
            sp_sub = np.zeros(self.profile_length)
            thresh_xcor = []
            num_img = len(self.radial_var_split[i])
            grid_size = int(np.around(np.sqrt(num_img)))
            sub_num = 0
            
            if (num_img - grid_size**2) <= 0 and (num_img - grid_size**2) > -grid_size:
                fig, ax = plt.subplots(grid_size, grid_size*2, figsize=(12*2, 12), dpi=100)
            else:
                fig, ax = plt.subplots(grid_size, (grid_size+1)*2, figsize=(12*2, 10), dpi=100)
            for j in range(num_img):
                xcor_val_map = self.xcor_val_split[i][j].copy()
                xcor_sh_map = self.xcor_sh_split[i][j].copy()
                val_map = self.xcor_val_split[i][j].copy()
                sh_map = self.xcor_sh_split[i][j].copy()        
                xcor_val_map[val_map<=value_threshold] = 0
                xcor_val_map[val_map>value_threshold] = 1
                xcor_sh_map[np.abs(sh_map)>shift_threshold] = 0
                xcor_sh_map[np.abs(sh_map)<=shift_threshold] = 1
        
                bool_mask = xcor_val_map * xcor_sh_map
                thresh_xcor.append(bool_mask)
                ax.flat[j*2].imshow(bool_mask, cmap='gray')
                if visual_title:
                    ax.flat[j*2].set_title(self.loaded_data_path[i][j][-29:-14])
                ax.flat[j*2].axis("off")
                
                if len(np.nonzero(bool_mask)[0]) != 0:
                    if self.xcor_profile == "variance":
                        avg_rv = np.sum(self.radial_var_split[i][j].data[np.where(bool_mask==1)], axis=0)
                    elif self.xcor_profile == "mean":
                        avg_rv = np.sum(self.radial_avg_split[i][j].data[np.where(bool_mask==1)], axis=0)
                    else:
                        print("Warning! wrong profile type!")
                        return

                    tmp_num = len(np.where(bool_mask==1)[0])
                    total_num += tmp_num
                    sub_num += tmp_num
                    sp_tot += avg_rv
                    sp_sub += avg_rv
                    if np.max(avg_rv) != 0:
                        avg_rv /= np.max(avg_rv)
                    ax.flat[j*2+1].plot(self.x_axis, avg_rv[self.range_ind[0]:self.range_ind[1]], 'k-')
                    ax_twin = ax.flat[j*2+1].twinx()
                    ax_twin.plot(self.x_axis, self.int_sf[self.xcor_str], 'k:')
                    ax.flat[j*2+1].set_facecolor("lightgray")

            if sub_num != 0:
                sp_sub /= sub_num
            ax_tot[1].plot(self.x_axis, sp_sub[self.range_ind[0]:self.range_ind[1]], c=self.color_rep[i], label=self.subfolders[i])

            thresh_xcor_split.append(thresh_xcor)
            fig.suptitle(self.subfolders[i]+' large cross-correlation - value')
            fig.tight_layout()
        
        ax_tot[1].legend()
        if total_num != 0:
            sp_tot /= total_num
        ax_tot[0].plot(self.x_axis, sp_tot[self.range_ind[0]:self.range_ind[1]], 'k-')
        fig_tot.tight_layout()
        if _eff_save is not None:
            os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
            base, ext = os.path.splitext(_eff_save)
            if not ext:
                ext = '.png'
            fig_tot.savefig(f"{base}_xcorr_total{ext}", bbox_inches='tight')
            plt.close(fig_tot)
        else:
            plt.show()
        self.thresh_xcor_split = thresh_xcor_split
        return sp_tot


    def sum_edx(self, edx_from, edx_to, offset=None, edx_scale=None, total_edx=False, visual=True, visual_title=True, title_font_size=10, axis_off=True, save_figure=False):
        """offset and edx_scale default to the run's edx_energy_axis (energy = channel x scale - offset);
        passing other values gives a warning, since one run should use one energy axis."""
        axis_offset, axis_scale = -self.edx_energy_axis[0], self.edx_energy_axis[1]
        if offset is None:
            offset = axis_offset
        if edx_scale is None:
            edx_scale = axis_scale
        if not (np.isclose(offset, axis_offset) and np.isclose(edx_scale, axis_scale)):
            warnings.warn("sum_edx is called with offset %g keV and %g keV per channel, but the run's EDX energy axis is "
                          "offset %g keV and %g keV per channel." % (offset, edx_scale, axis_offset, axis_scale))
        if self.global_save:
            save_figure = True

        if save_figure:
            _eff_save = self._default_figure_save_path+'/sum_edx'
        else:
            _eff_save = None

        if self.simult_edx == False:
            self.edx_range_flag = False
            raise ValueError("EDX data are not loaded. Create radial_profile_analysis with simult_edx=True to use sum_edx.")


        self.edx_range_flag = True
        self.edx_dim = self.edx_split[0][0].data.shape[2]
        self.edx_range = np.arange(self.edx_dim)*edx_scale   # was linspace, which stretched the axis by dim/(dim-1)
        self.edx_offset = offset

        self.edx_from = edx_from
        self.edx_to = edx_to
        self.edx_scale = edx_scale

        self.edx_range_ind = [int(np.around(self.edx_from/self.edx_scale)), int(np.around(self.edx_to/self.edx_scale))]
        self.edx_offset_ind = [int(np.around((self.edx_from+self.edx_offset)/self.edx_scale)), int(np.around((self.edx_to+self.edx_offset)/self.edx_scale))]

        if total_edx:
            tot_edx = np.zeros(self.edx_dim)
            for i in range(len(self.subfolders)):
                num_img = len(self.edx_split[i])
                for j in range(num_img):
                    tot_edx += np.sum(self.edx_split[i][j].data, axis=(0, 1))
                    
            fig, ax = plt.subplots(1, 1, figsize=(10, 4), dpi=100)
            ax.plot(self.edx_range[self.edx_range_ind[0]:self.edx_range_ind[1]], tot_edx[self.edx_offset_ind[0]:self.edx_offset_ind[1]], 'k-')
            ax.tick_params(axis="both", labelsize=15)
            fig.tight_layout()
            if _eff_save is not None:
                os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                base, ext = os.path.splitext(_eff_save)
                if not ext:
                    ext = '.png'
                fig.savefig(f"{base}_total_edx{ext}", bbox_inches='tight')
                plt.close(fig)
            else:
                plt.show()

            self.tot_edx = tot_edx     

        if visual:
            for i in range(len(self.subfolders)):
                num_img = len(self.edx_split[i])
                grid_size = int(np.around(np.sqrt(num_img)))
                if (num_img - grid_size**2) <= 0 and (num_img - grid_size**2) > -grid_size:
                    fig, ax = plt.subplots(grid_size, grid_size*2, figsize=(12*2, 12), dpi=100)
                else:
                    fig, ax = plt.subplots(grid_size, (grid_size+1)*2, figsize=(12*2, 10), dpi=100)
                    
                for j in range(num_img):
                    edx_sum_map = np.sum(self.edx_split[i][j].data[:, :, self.edx_range_ind[0]:self.edx_range_ind[1]], axis=2)
                    ax.flat[j*2].imshow(edx_sum_map, cmap='inferno')
                    if visual_title:
                        ax.flat[j*2].set_title(os.path.basename(self.loaded_data_path[i][j])[:15], fontsize=title_font_size)
                    ax.flat[j*2].axis("off")
                    
                    edx_sum = np.mean(self.edx_split[i][j].data[:, :, self.edx_offset_ind[0]:self.edx_offset_ind[1]], axis=(0, 1))
                    ax.flat[j*2+1].plot(self.edx_range[self.edx_range_ind[0]:self.edx_range_ind[1]], edx_sum, 'k-')
                    if axis_off:
                        ax.flat[j*2+1].tick_params(axis="y", labelsize=0, color='white')
                fig.suptitle(self.subfolders[i]+' EDX intensity map and mean EDX spectrum')
                fig.tight_layout()
                if _eff_save is not None:
                    os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                    base, ext = os.path.splitext(_eff_save)
                    if not ext:
                        ext = '.png'
                    fig.savefig(f"{base}_sub_{i}{ext}", bbox_inches='tight')
                    plt.close(fig)
                else:
                    plt.show()        


    def edx_count(self, save_figure=False):
        if self.global_save:
            save_figure = True

        if save_figure:
            _eff_save = self._default_figure_save_path+'/edx_count'
        else:
            _eff_save = None

        if self.simult_edx == False:
            print("Warning! EDX data not loaded!")
            return
        
        count_list = []
        for i in range(len(self.subfolders)):
            for e in self.edx_split[i]:
                edx_data = e.data
                count = np.sum(edx_data, axis=2)
                count = count.flatten()
                count = count.tolist()
                count_list.extend(count)

        uq_count = np.unique(count_list)

        fig, ax = plt.subplots(1, 1, figsize=(6, 4), dpi = 300)
        ax.hist(count_list, color='black', log=True, bins=len(uq_count))
        ax.tick_params(axis="both", labelsize=15)
        fig.tight_layout()
        if _eff_save is not None:
            os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
            base, ext = os.path.splitext(_eff_save)
            if not ext:
                ext = '.png'
            fig.savefig(f"{base}_edx_count{ext}", bbox_inches='tight')
            plt.close(fig)
        else:
            plt.show()

        self.uq_count = uq_count
        self.count_list = count_list


    def edx_classification(self, threshold_map="NMF", visual_title=True, 
                           title_font_size=10, axis_off=True, visual_individual=True, save_figure=False):
        if self.global_save:
            save_figure = True

        if save_figure:
            _eff_save = self._default_figure_save_path+'/edx_classification'
        else:
            _eff_save = None

        if self.simult_edx == False:
            print("Warning! EDX data not loaded!")
            return

        if threshold_map == "variance":
            fig_tot, ax_tot = plt.subplots(1, 2, figsize=(16, 6), dpi=100)
            sp_tot = np.zeros_like(self.edx_range)
            total_num = 0
            for i in range(len(self.subfolders)):
                num_img = len(self.edx_split[i])
                grid_size = int(np.around(np.sqrt(num_img)))
                sub_num = 0
                
                if visual_individual:
                    if (num_img - grid_size**2) <= 0 and (num_img - grid_size**2) > -grid_size:
                        fig, ax = plt.subplots(grid_size, grid_size*2, figsize=(12*2, 12), dpi=100)
                    else:
                        fig, ax = plt.subplots(grid_size, (grid_size+1)*2, figsize=(12*2, 10), dpi=100)

                sp_sub = np.zeros_like(self.edx_range)
                for j in range(num_img):
                    thresh_map = self.thresh_var_split[i][j]
                    if visual_individual:
                        ax.flat[j*2].imshow(thresh_map, cmap='gray')
                        if visual_title:
                            ax.flat[j*2].set_title(os.path.basename(self.loaded_data_path[i][j])[:15], fontsize=title_font_size)
                        ax.flat[j*2].axis("off")
                    
                    tmp_num = len(np.where(thresh_map==1)[0])
                    total_num += tmp_num
                    sub_num += tmp_num
                    edx_sum = np.sum(self.edx_split[i][j].data[np.where(thresh_map==1)], axis=0)
                    sp_tot += edx_sum
                    sp_sub += edx_sum
                    if visual_individual:
                        ax.flat[j*2+1].plot(self.edx_range[self.edx_range_ind[0]:self.edx_range_ind[1]], sp_sub[self.edx_offset_ind[0]:self.edx_offset_ind[1]], 'k-')
                        if axis_off:
                            ax.flat[j*2+1].tick_params(axis="y", labelsize=0, color='white')

                if visual_individual:
                    fig.suptitle(self.subfolders[i]+' mean EDX spectrum for each high-variance map')
                    fig.tight_layout()
                
                if sub_num != 0:
                    sp_sub /= sub_num
                ax_tot[1].plot(self.edx_range[self.edx_range_ind[0]:self.edx_range_ind[1]], sp_sub[self.edx_offset_ind[0]:self.edx_offset_ind[1]], c=self.color_rep[i], label=self.subfolders[i])
                
            if total_num != 0:
                sp_tot /= total_num
            ax_tot[0].plot(self.edx_range[self.edx_range_ind[0]:self.edx_range_ind[1]], sp_tot[self.edx_offset_ind[0]:self.edx_offset_ind[1]], 'k-')
            ax_tot[1].legend()
            fig_tot.suptitle(self.subfolders[i]+' mean EDX spectrum for all high-variance maps')
            fig_tot.tight_layout()
            if _eff_save is not None:
                os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                base, ext = os.path.splitext(_eff_save)
                if not ext:
                    ext = '.png'
                fig_tot.savefig(f"{base}_variance_edx_total{ext}", bbox_inches='tight')
                plt.close(fig_tot)
            else:
                plt.show()

            return sp_tot

        elif threshold_map == "cross-correlation":
            fig_tot, ax_tot = plt.subplots(1, 2, figsize=(16, 6), dpi=100)
            sp_tot = np.zeros_like(self.edx_range)
            total_num = 0
            for i in range(len(self.subfolders)):
                num_img = len(self.edx_split[i])
                grid_size = int(np.around(np.sqrt(num_img)))
                sub_num = 0
                
                if visual_individual:
                    if (num_img - grid_size**2) <= 0 and (num_img - grid_size**2) > -grid_size:
                        fig, ax = plt.subplots(grid_size, grid_size*2, figsize=(12*2, 12), dpi=100)
                    else:
                        fig, ax = plt.subplots(grid_size, (grid_size+1)*2, figsize=(12*2, 10), dpi=100)

                sp_sub = np.zeros_like(self.edx_range)
                for j in range(num_img):
                    thresh_map = self.thresh_xcor_split[i][j]
                    if visual_individual:
                        ax.flat[j*2].imshow(thresh_map, cmap='gray')
                        if visual_title:
                            ax.flat[j*2].set_title(os.path.basename(self.loaded_data_path[i][j])[:15], fontsize=title_font_size)
                        ax.flat[j*2].axis("off")
                    
                    edx_sum = np.sum(self.edx_split[i][j].data[np.where(thresh_map==1)], axis=0)
                    tmp_num = len(np.where(thresh_map==1)[0])
                    total_num += tmp_num
                    sub_num += tmp_num
                    sp_tot += edx_sum
                    sp_sub += edx_sum
                    
                    if visual_individual:
                        ax.flat[j*2+1].plot(self.edx_range[self.edx_range_ind[0]:self.edx_range_ind[1]], sp_sub[self.edx_offset_ind[0]:self.edx_offset_ind[1]], 'k-')
                        if axis_off:
                            ax.flat[j*2+1].tick_params(axis="y", labelsize=0, color='white')

                if visual_individual:        
                    fig.suptitle(self.subfolders[i]+' mean EDX spectrum for each high-cross-correlation map')
                    fig.tight_layout()
                    
                if sub_num != 0:
                    sp_sub /= sub_num
                ax_tot[1].plot(self.edx_range[self.edx_range_ind[0]:self.edx_range_ind[1]], sp_sub[self.edx_offset_ind[0]:self.edx_offset_ind[1]], c=self.color_rep[i+1], label=self.subfolders[i])

            if total_num != 0:
                sp_tot /= total_num
            ax_tot[0].plot(self.edx_range[self.edx_range_ind[0]:self.edx_range_ind[1]], sp_tot[self.edx_offset_ind[0]:self.edx_offset_ind[1]], 'k-')
            ax_tot[1].legend()
            fig_tot.suptitle(self.subfolders[i]+' mean EDX spectrum for all high-cross-correlation maps')
            fig_tot.tight_layout()
            if _eff_save is not None:
                os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                base, ext = os.path.splitext(_eff_save)
                if not ext:
                    ext = '.png'
                fig_tot.savefig(f"{base}_xcorr_edx_total{ext}", bbox_inches='tight')
                plt.close(fig_tot)
            else:
                plt.show()

            return sp_tot
        
        elif threshold_map == "NMF":
            lv_tot = []
            lv_sub = []
            for lv in range(self.num_comp):
                fig_tot, ax_tot = plt.subplots(1, 2, figsize=(16, 6), dpi=100)
                sp_tot = np.zeros_like(self.edx_range)
                total_num = 0
                sub_lv = []
                for i in range(len(self.subfolders)):
                    num_img = len(self.edx_split[i])
                    grid_size = int(np.around(np.sqrt(num_img)))
                    sub_num = 0
                    
                    if visual_individual:
                        if (num_img - grid_size**2) <= 0 and (num_img - grid_size**2) > -grid_size:
                            fig, ax = plt.subplots(grid_size, grid_size*2, figsize=(12*2, 12), dpi=100)
                        else:
                            fig, ax = plt.subplots(grid_size, (grid_size+1)*2, figsize=(12*2, 10), dpi=100)
    
                    sp_sub = np.zeros_like(self.edx_range)
                    for j in range(num_img):
                        thresh_map = self.thresh_coeff_split[lv][i][j]
                    
                        if visual_individual:
                            ax.flat[j*2].imshow(thresh_map, cmap='gray')
                            if visual_title:
                                ax.flat[j*2].set_title(os.path.basename(self.loaded_data_path[i][j])[:15], fontsize=title_font_size)
                            ax.flat[j*2].axis("off")
                        
                        edx_sum = np.sum(self.edx_split[i][j].data[np.where(thresh_map==1)], axis=0)
                        tmp_num = len(np.where(thresh_map==1)[0])
                        total_num += tmp_num
                        sub_num += tmp_num
                        sp_tot += edx_sum
                        sp_sub += edx_sum
                        
                        if visual_individual:
                            ax.flat[j*2+1].plot(self.edx_range[self.edx_range_ind[0]:self.edx_range_ind[1]], sp_sub[self.edx_offset_ind[0]:self.edx_offset_ind[1]], 'k-')
                            if axis_off:
                                ax.flat[j*2+1].tick_params(axis="y", labelsize=0, color='white')

                    if visual_individual:
                        fig.suptitle(self.subfolders[i]+' mean EDX spectrum for each high-coefficient map for loading vector %d'%(lv+1))
                        fig.tight_layout()                        
                            
                    if sub_num != 0:
                        sp_sub /= sub_num
                    ax_tot[1].plot(self.edx_range[self.edx_range_ind[0]:self.edx_range_ind[1]], sp_sub[self.edx_offset_ind[0]:self.edx_offset_ind[1]], c=self.color_rep[i+1], label=self.subfolders[i])

                    sub_lv.append(sp_sub)

                if total_num != 0:
                    sp_tot /= total_num
                lv_tot.append(sp_tot)
                ax_tot[0].plot(self.edx_range[self.edx_range_ind[0]:self.edx_range_ind[1]], sp_tot[self.edx_offset_ind[0]:self.edx_offset_ind[1]], 'k-')
                ax_tot[1].legend()
                fig_tot.suptitle(self.subfolders[i]+' mean EDX spectrum for all high-coefficient maps for loading vector %d'%(lv+1))
                fig_tot.tight_layout()

                lv_sub.append(sub_lv)

            fig_lv, ax_lv = plt.subplots(1, 1, figsize=(12, 4), dpi=100)
            for l, line in enumerate(lv_tot):
                ax_lv.plot(self.edx_range[self.edx_range_ind[0]:self.edx_range_ind[1]], 
                           line[self.edx_offset_ind[0]:self.edx_offset_ind[1]], c=self.color_rep[l+1], label='lv %d'%(l+1))
            ax_lv.legend()
            fig_lv.suptitle("Compare the mean of EDX spectra between loading vectors")
            fig_lv.tight_layout()
            if _eff_save is not None:
                os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                base, ext = os.path.splitext(_eff_save)
                if not ext:
                    ext = '.png'
                fig_lv.savefig(f"{base}_nmf_edx_lv_compare{ext}", bbox_inches='tight')
                plt.close(fig_lv)
            else:
                plt.show()

            self.edx_lv_sub = lv_sub

            return lv_tot
        
        else:
            print("Warning! unavailable type!")

    
    def summary_save_specific(self, sv_range=None, percentile_threshold=None, save=False, also_dp=False, log_scale_dp=False, also_tiff=False, specific_data=[], save_figure=False, save_dir=None):
        if self.global_save:
            save_figure = True

        if save_figure:
            _eff_save = self._default_figure_save_path+'/summary_save_specific'
        else:
            _eff_save = None

        for i in range(len(self.subfolders)):
            num_img = len(self.radial_var_split[i])
            max_dps = []
            mean_dps = []
            for j in range(num_img):
                for key in specific_data:
                    if key in self.loaded_data_path[i][j]:
                        # outputs go to save_dir, or this run's folder; never into the raw-data folders
                        save_path = save_dir if save_dir is not None else self.run_dir
                        print("save directory: ", save_path)
                        data_name = os.path.basename(self.loaded_data_path[i][j]).split("_")
                        data_name = data_name[0]+'_'+data_name[1]
                        print("save prefix: ", data_name)
                        top, bottom, left, right = self.crop
                        fig, ax = plt.subplots(3, 3, figsize=(15, 15), dpi=100)
                        ax[0, 0].imshow(self.BF_disc_align[i][j][top:bottom, left:right], cmap='inferno')
                        ax[0, 0].set_title("Aligned BF disc")
                        ax[0, 0].axis("off")

                        sum_map = np.sum(self.radial_avg_split[i][j].data, axis=2)
                        ax[0, 1].imshow(sum_map, cmap='inferno')
                        ax[0, 1].set_title("Intensity map")
                        ax[0, 1].axis("off")                 

                        rv = self.radial_var_sum_split[i][j]
                        ax[0, 2].plot(self.x_axis, rv[self.range_ind[0]:self.range_ind[1]], 'k-', label="var_sum")
                        ax[0, 2].set_title("Sum of radial variance/mean profiles")
                        ax[0, 2].legend(loc='upper right')

                        ra = self.radial_avg_sum_split[i][j]
                        ax_twin = ax[0, 2].twinx()
                        ax_twin.plot(self.x_axis, ra[self.range_ind[0]:self.range_ind[1]], 'r:', label="mean_sum")
                        ax_twin.legend(loc='right')

                        if sv_range != None and sv_range != []:
                            var_map = np.sum(self.radial_var_split[i][j].isig[sv_range[0]:sv_range[1]].data, axis=2)
                        else:
                            var_map = np.sum(self.radial_var_split[i][j].isig[self.sv_range[0]:self.sv_range[1]].data, axis=2)
                        ax[1, 0].imshow(var_map, cmap='inferno')
                        ax[1, 0].set_title('Variance map\nscattering vector range %.3f-%.3f (1/Å)'%(self.sv_range[0], self.sv_range[1]))

                        th_map = var_map.copy()
                        if percentile_threshold != None:
                            abs_threshold = np.percentile(var_map, percentile_threshold)
                            th_map[var_map<=abs_threshold] = 0
                            th_map[var_map>abs_threshold] = 1
                        else:
                            th_map[var_map<=self.abs_threshold] = 0
                            th_map[var_map>self.abs_threshold] = 1                    
                        ax[1, 1].imshow(th_map, cmap='gray')
                        ax[1, 1].set_title('High-variance map\nabsolute threshold %.3f'%self.abs_threshold)

                        if also_dp and len(np.nonzero(th_map)[0]) != 0:
                            dataset = hs.load(self.loaded_data_path[i][j][:-18]+'corrected_scaled.hspy')
                            if self.rebin_256:
                                dataset = rebin_scan_to_256(dataset)


                            mean_dp = np.mean(dataset.data[np.where(th_map==1)], axis=0)
                            mean_dps.append(np.sum(dataset.data[np.where(th_map==1)], axis=0))
                            if save:
                                mean_dp_save = hs.signals.Signal2D(mean_dp)
                                mean_dp_save.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[-1].scale
                                mean_dp_save.axes_manager[1].scale = self.radial_var_split[i][j].axes_manager[-1].scale
                                mean_dp_save.save(save_path+'/'+data_name+"_mean_diffraction_pattern_for_threshold_map.hspy", overwrite=True)
                                if also_tiff:
                                    tifffile.imwrite(save_path+'/'+data_name+"_mean_diffraction_pattern_for_threshold_map.tiff", mean_dp_save.data)
                            if log_scale_dp:
                                mean_dp[mean_dp <= 0] = 1.0
                                ax[2, 1].imshow(np.log(mean_dp), cmap='inferno')
                                ax[2, 1].set_title('(log-scale) Mean diffraction pattern\nfor the high-variance map')
                            else:
                                ax[2, 1].imshow(mean_dp, cmap='inferno')
                                ax[2, 1].set_title('Mean diffraction pattern\nfor the high-variance map')


                            max_dp = np.max(dataset.data[np.where(th_map==1)], axis=0)
                            max_dps.append(max_dp)
                            if save:
                                max_dp_save = hs.signals.Signal2D(max_dp)
                                max_dp_save.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[-1].scale
                                max_dp_save.axes_manager[1].scale = self.radial_var_split[i][j].axes_manager[-1].scale
                                max_dp_save.save(save_path+'/'+data_name+"_max_diffraction_pattern_for_threshold_map.hspy", overwrite=True)
                                if also_tiff:
                                    tifffile.imwrite(save_path+'/'+data_name+"_max_diffraction_pattern_for_threshold_map.tif", max_dp_save.data)
                            if log_scale_dp:
                                max_dp[max_dp <= 0] = 1.0
                                ax[1, 2].imshow(np.log(max_dp), cmap='inferno')
                                ax[1, 2].set_title('(log-scale) Maximum diffraction pattern\nfor the thresholding map')
                            else:
                                ax[1, 2].imshow(max_dp, cmap='inferno')
                                ax[1, 2].set_title('Maximum diffraction pattern\nfor the high-variance map')

                            del dataset # release the occupied memory

                        if len(np.nonzero(th_map)[0]) != 0:
                            avg_rv = np.mean(self.radial_var_split[i][j].data[np.where(th_map==1)], axis=0)
                            ax[2, 2].plot(self.x_axis, avg_rv[self.range_ind[0]:self.range_ind[1]], 'k-')
                            ax[2, 2].set_title('Averaged radial variance profile\nfor the high-variance map')

                            avg_ra = np.mean(self.radial_avg_split[i][j].data[np.where(th_map==1)], axis=0)
                            ax22_twin = ax[2, 2].twinx()
                            ax22_twin.plot(self.x_axis, avg_ra[self.range_ind[0]:self.range_ind[1]], 'k-')
                            ax22_twin.set_title('Averaged radial mean profile\nfor the high-variance map')                    
                            if save:
                                avg_rv = hs.signals.Signal1D(avg_rv)
                                avg_rv.axes_manager[0].scale = self.pixel_size_inv_Ang
                                avg_rv.save(save_path+'/'+data_name+"_mean_radial_variance_profile_for_threshold_map.hspy", overwrite=True)
                                avg_ra = hs.signals.Signal1D(avg_ra)
                                avg_ra.axes_manager[0].scale = self.pixel_size_inv_Ang
                                avg_ra.save(save_path+'/'+data_name+"_mean_radial_mean_profile_for_threshold_map.hspy", overwrite=True) 

                        ax[1, 0].axis("off")
                        ax[1, 1].axis("off")
                        ax[1, 2].axis("off")
                        ax[2, 0].axis("off")
                        ax[2, 1].axis("off")

                        fig.suptitle(self.subfolders[i]+" - "+os.path.basename(self.loaded_data_path[i][j])[:15])
                        fig.tight_layout()
                        if _eff_save is not None:
                            os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                            base, ext = os.path.splitext(_eff_save)
                            if not ext:
                                ext = '.png'
                            fig.savefig(f"{base}_summary_{i}_{j}{ext}", bbox_inches='tight')
                            plt.close(fig)
                        else:
                            plt.show()

                        if save:
                            sum_map = hs.signals.Signal2D(sum_map)
                            sum_map.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[0].scale
                            sum_map.axes_manager[1].scale = self.radial_var_split[i][j].axes_manager[1].scale
                            sum_map.save(save_path+'/'+data_name+"_intensity_map.hspy", overwrite=True)
                            rv = hs.signals.Signal1D(rv)
                            rv.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[-1].scale
                            rv.save(save_path+'/'+data_name+"_mean_radial_variance_profile.hspy", overwrite=True)
                            ra = hs.signals.Signal1D(ra)
                            ra.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[-1].scale
                            ra.save(save_path+'/'+data_name+"_mean_radial_mean_profile.hspy", overwrite=True)            
                            var_map = hs.signals.Signal2D(var_map)
                            var_map = hs.signals.Signal2D(var_map)
                            var_map.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[0].scale
                            var_map.axes_manager[1].scale = self.radial_var_split[i][j].axes_manager[1].scale
                            var_map.save(save_path+'/'+data_name+"_variance_map.hspy", overwrite=True)
                            th_map = hs.signals.Signal2D(th_map)
                            th_map.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[0].scale
                            th_map.axes_manager[1].scale = self.radial_var_split[i][j].axes_manager[1].scale
                            th_map.save(save_path+'/'+data_name+"_threshold_map.hspy", overwrite=True)
                            fig.savefig(save_path+'/'+data_name+"_summary.png")
                            if also_tiff:
                                tifffile.imwrite(save_path+'/'+data_name+"_intensity_map.tif", sum_map.data)
                                tifffile.imwrite(save_path+'/'+data_name+"_mean_radial_variance_profile.tif", rv.data)
                                tifffile.imwrite(save_path+'/'+data_name+"_mean_radial_mean_profile.tif", ra.data)
                                tifffile.imwrite(save_path+'/'+data_name+"_variance_map.tif", var_map.data)
                                tifffile.imwrite(save_path+'/'+data_name+"_threshold_map.tif", th_map.data)

                    max_dps = np.asarray(max_dps)
                    mean_dps = np.asarray(mean_dps)
                    fig_dp, ax_dp = plt.subplots(1, 2, figsize=(12, 6), dpi=100)
                    if log_scale_dp:
                        ax_dp[0].imshow(np.log(np.mean(max_dps, axis=0)), cmap="inferno")
                    else:
                        ax_dp[0].imshow(np.sum(max_dps, axis=0), cmap="inferno")
                    ax_dp[0].axis("off")
                    ax_dp[0].set_title("sum of all max diffraction patterns from each data")
                    if log_scale_dp:
                        ax_dp[1].imshow(np.log(np.mean(mean_dps, axis=0)), cmap="inferno")
                    else:
                        ax_dp[1].imshow(np.sum(mean_dps, axis=0), cmap="inferno")
                    ax_dp[1].axis("off")
                    ax_dp[1].set_title("sum of all diffraction patterns")
                    fig_dp.tight_layout()
                    if _eff_save is not None:
                        os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                        base, ext = os.path.splitext(_eff_save)
                        if not ext:
                            ext = '.png'
                        fig_dp.savefig(f"{base}_dp{ext}", bbox_inches='tight')
                        plt.close(fig_dp)
                    else:
                        plt.show()


    def summary_save(self, sv_range=None, percentile_threshold=None, save=False, also_dp=False, log_scale_dp=False, also_tiff=False, save_figure=False, save_dir=None):
        if self.global_save:
            save_figure = True

        if save_figure:
            _eff_save = self._default_figure_save_path+'/summary_save'
        else:
            _eff_save = None

        for i in range(len(self.subfolders)):
            num_img = len(self.radial_var_split[i])
            max_dps = []
            mean_dps = []
            for j in range(num_img):
                # outputs go to save_dir, or this run's folder; never into the raw-data folders
                save_path = save_dir if save_dir is not None else self.run_dir
                print("save directory: ", save_path)
                data_name = os.path.basename(self.loaded_data_path[i][j]).split("_")
                data_name = data_name[0]+'_'+data_name[1]
                print("save prefix: ", data_name)
                top, bottom, left, right = self.crop
                fig, ax = plt.subplots(3, 3, figsize=(15, 15), dpi=100)
                ax[0, 0].imshow(self.BF_disc_align[i][j][top:bottom, left:right], cmap='inferno')
                ax[0, 0].set_title("Aligned BF disc")
                ax[0, 0].axis("off")

                sum_map = np.sum(self.radial_avg_split[i][j].data, axis=2)
                ax[0, 1].imshow(sum_map, cmap='inferno')
                ax[0, 1].set_title("Intensity map")
                ax[0, 1].axis("off")                 
        
                rv = self.radial_var_sum_split[i][j]
                ax[0, 2].plot(self.x_axis, rv[self.range_ind[0]:self.range_ind[1]], 'k-', label="var_sum")
                ax[0, 2].set_title("Sum of radial variance/mean profiles")
                ax[0, 2].legend(loc='upper right')
                
                ra = self.radial_avg_sum_split[i][j]
                ax_twin = ax[0, 2].twinx()
                ax_twin.plot(self.x_axis, ra[self.range_ind[0]:self.range_ind[1]], 'r:', label="mean_sum")
                ax_twin.legend(loc='right')

                if sv_range != None and sv_range != []:
                    var_map = np.sum(self.radial_var_split[i][j].isig[sv_range[0]:sv_range[1]].data, axis=2)
                else:
                    var_map = np.sum(self.radial_var_split[i][j].isig[self.sv_range[0]:self.sv_range[1]].data, axis=2)
                ax[1, 0].imshow(var_map, cmap='inferno')
                ax[1, 0].set_title('Variance map\nscattering vector range %.3f-%.3f (1/Å)'%(self.sv_range[0], self.sv_range[1]))
        
                th_map = var_map.copy()
                if percentile_threshold != None:
                    abs_threshold = np.percentile(var_map, percentile_threshold)
                    th_map[var_map<=abs_threshold] = 0
                    th_map[var_map>abs_threshold] = 1
                else:
                    th_map[var_map<=self.abs_threshold] = 0
                    th_map[var_map>self.abs_threshold] = 1                    
                ax[1, 1].imshow(th_map, cmap='gray')
                ax[1, 1].set_title('High-variance map\nabsolute threshold %.3f'%self.abs_threshold)

                if also_dp and len(np.nonzero(th_map)[0]) != 0:
                    dataset = hs.load(self.loaded_data_path[i][j][:-18]+'corrected_scaled.hspy')
                    if self.rebin_256:
                        dataset = rebin_scan_to_256(dataset)
                        
                    mean_dp = np.mean(dataset.data[np.where(th_map==1)], axis=0)
                    mean_dps.append(np.sum(dataset.data[np.where(th_map==1)], axis=0))
                    if save:
                        mean_dp_save = hs.signals.Signal2D(mean_dp)
                        mean_dp_save.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[-1].scale
                        mean_dp_save.axes_manager[1].scale = self.radial_var_split[i][j].axes_manager[-1].scale
                        mean_dp_save.save(save_path+'/'+data_name+"_mean_diffraction_pattern_for_threshold_map.hspy", overwrite=True)
                        if also_tiff:
                            tifffile.imwrite(save_path+'/'+data_name+"_mean_diffraction_pattern_for_threshold_map.tiff", mean_dp_save.data)
                    if log_scale_dp:
                        mean_dp[mean_dp <= 0] = 1.0
                        ax[2, 1].imshow(np.log(mean_dp), cmap='inferno')
                        ax[2, 1].set_title('(log-scale) Mean diffraction pattern\nfor the high-variance map')
                    else:
                        ax[2, 1].imshow(mean_dp, cmap='inferno')
                        ax[2, 1].set_title('Mean diffraction pattern\nfor the high-variance map')
                        
                        
                    max_dp = np.max(dataset.data[np.where(th_map==1)], axis=0)
                    max_dps.append(max_dp)
                    if save:
                        max_dp_save = hs.signals.Signal2D(max_dp)
                        max_dp_save.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[-1].scale
                        max_dp_save.axes_manager[1].scale = self.radial_var_split[i][j].axes_manager[-1].scale
                        max_dp_save.save(save_path+'/'+data_name+"_max_diffraction_pattern_for_threshold_map.hspy", overwrite=True)
                        if also_tiff:
                            tifffile.imwrite(save_path+'/'+data_name+"_max_diffraction_pattern_for_threshold_map.tif", max_dp_save.data)
                    if log_scale_dp:
                        max_dp[max_dp <= 0] = 1.0
                        ax[1, 2].imshow(np.log(max_dp), cmap='inferno')
                        ax[1, 2].set_title('(log-scale) Maximum diffraction pattern\nfor the thresholding map')
                    else:
                        ax[1, 2].imshow(max_dp, cmap='inferno')
                        ax[1, 2].set_title('Maximum diffraction pattern\nfor the high-variance map')
                        
                    del dataset # release the occupied memory
                    
                if len(np.nonzero(th_map)[0]) != 0:
                    avg_rv = np.mean(self.radial_var_split[i][j].data[np.where(th_map==1)], axis=0)
                    ax[2, 2].plot(self.x_axis, avg_rv[self.range_ind[0]:self.range_ind[1]], 'k-')
                    ax[2, 2].set_title('Averaged radial variance profile\nfor the high-variance map')

                    avg_ra = np.mean(self.radial_avg_split[i][j].data[np.where(th_map==1)], axis=0)
                    ax22_twin = ax[2, 2].twinx()
                    ax22_twin.plot(self.x_axis, avg_ra[self.range_ind[0]:self.range_ind[1]], 'k-')
                    ax22_twin.set_title('Averaged radial mean profile\nfor the high-variance map')                    
                    if save:
                        avg_rv = hs.signals.Signal1D(avg_rv)
                        avg_rv.axes_manager[0].scale = self.pixel_size_inv_Ang
                        avg_rv.save(save_path+'/'+data_name+"_mean_radial_variance_profile_for_threshold_map.hspy", overwrite=True)
                        avg_ra = hs.signals.Signal1D(avg_ra)
                        avg_ra.axes_manager[0].scale = self.pixel_size_inv_Ang
                        avg_ra.save(save_path+'/'+data_name+"_mean_radial_mean_profile_for_threshold_map.hspy", overwrite=True) 
        
                ax[1, 0].axis("off")
                ax[1, 1].axis("off")
                ax[1, 2].axis("off")
                ax[2, 0].axis("off")
                ax[2, 1].axis("off")
         
                fig.suptitle(self.subfolders[i]+" - "+os.path.basename(self.loaded_data_path[i][j])[:15])
                fig.tight_layout()
                if _eff_save is not None:
                    os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                    base, ext = os.path.splitext(_eff_save)
                    if not ext:
                        ext = '.png'
                    fig.savefig(f"{base}_summary_{i}_{j}{ext}", bbox_inches='tight')
                    plt.close(fig)
                else:
                    plt.show()
        
                if save:
                    sum_map = hs.signals.Signal2D(sum_map)
                    sum_map.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[0].scale
                    sum_map.axes_manager[1].scale = self.radial_var_split[i][j].axes_manager[1].scale
                    sum_map.save(save_path+'/'+data_name+"_intensity_map.hspy", overwrite=True)
                    rv = hs.signals.Signal1D(rv)
                    rv.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[-1].scale
                    rv.save(save_path+'/'+data_name+"_mean_radial_variance_profile.hspy", overwrite=True)
                    ra = hs.signals.Signal1D(ra)
                    ra.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[-1].scale
                    ra.save(save_path+'/'+data_name+"_mean_radial_mean_profile.hspy", overwrite=True)            
                    var_map = hs.signals.Signal2D(var_map)
                    var_map = hs.signals.Signal2D(var_map)
                    var_map.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[0].scale
                    var_map.axes_manager[1].scale = self.radial_var_split[i][j].axes_manager[1].scale
                    var_map.save(save_path+'/'+data_name+"_variance_map.hspy", overwrite=True)
                    th_map = hs.signals.Signal2D(th_map)
                    th_map.axes_manager[0].scale = self.radial_var_split[i][j].axes_manager[0].scale
                    th_map.axes_manager[1].scale = self.radial_var_split[i][j].axes_manager[1].scale
                    th_map.save(save_path+'/'+data_name+"_threshold_map.hspy", overwrite=True)
                    fig.savefig(save_path+'/'+data_name+"_summary.png")
                    if also_tiff:
                        tifffile.imwrite(save_path+'/'+data_name+"_intensity_map.tif", sum_map.data)
                        tifffile.imwrite(save_path+'/'+data_name+"_mean_radial_variance_profile.tif", rv.data)
                        tifffile.imwrite(save_path+'/'+data_name+"_mean_radial_mean_profile.tif", ra.data)
                        tifffile.imwrite(save_path+'/'+data_name+"_variance_map.tif", var_map.data)
                        tifffile.imwrite(save_path+'/'+data_name+"_threshold_map.tif", th_map.data)

            max_dps = np.asarray(max_dps)
            mean_dps = np.asarray(mean_dps)
            fig_dp, ax_dp = plt.subplots(1, 2, figsize=(12, 6), dpi=100)
            if log_scale_dp:
                ax_dp[0].imshow(np.log(np.mean(max_dps, axis=0)), cmap="inferno")
            else:
                ax_dp[0].imshow(np.sum(max_dps, axis=0), cmap="inferno")
            ax_dp[0].axis("off")
            ax_dp[0].set_title("sum of all max diffraction patterns from each data")
            if log_scale_dp:
                ax_dp[1].imshow(np.log(np.mean(mean_dps, axis=0)), cmap="inferno")
            else:
                ax_dp[1].imshow(np.sum(mean_dps, axis=0), cmap="inferno")
            ax_dp[1].axis("off")
            ax_dp[1].set_title("sum of all diffraction patterns")
            fig_dp.tight_layout()
            if _eff_save is not None:
                os.makedirs(os.path.dirname(os.path.abspath(_eff_save)), exist_ok=True)
                base, ext = os.path.splitext(_eff_save)
                if not ext:
                    ext = '.png'
                fig_dp.savefig(f"{base}_dp_summary_{i}{ext}", bbox_inches='tight')
                plt.close(fig_dp)
            else:
                plt.show()

    def check_edx_energy(self, lines=None, window_keV=0.15, tolerance_keV=0.03):
        """Compare the EDX energy axis with known lines on summed spectra: each scan's, each subfolder's
        (all its scans) and all loaded scans together. Single EDX maps often hold too few counts to show
        the lines; the summed rows are the check that counts. For each line the strongest channel within
        window_keV of its energy is refined by a parabola; a line counts as found when it stands above the
        window's median by five times its counting noise. A found line further than tolerance_keV from its
        energy gives a warning. Returns a DataFrame, also saved."""
        if not self.simult_edx:
            raise ValueError("EDX data are not loaded. Create radial_profile_analysis with simult_edx=True.")
        lines = lines or {"Br La": 1.4804, "Pb Ma": 2.3423, "I La": 3.9377}
        zero, step = self.edx_energy_axis
        rows = []
        spectra = []   # (sample, scan label, summed spectrum)
        total = None
        for i, sub in enumerate(self.subfolders):
            sub_sum = None
            for j, path in enumerate(self.loaded_edx_path[i]):
                spectrum = np.asarray(self.edx_split[i][j].data, dtype=float).reshape(-1, self.edx_split[i][j].data.shape[-1]).sum(axis=0)
                spectra.append((sub, os.path.basename(path), spectrum))
                sub_sum = spectrum.copy() if sub_sum is None else sub_sum + spectrum
            spectra.append((sub, "all scans of %s" % sub, sub_sum))
            total = sub_sum.copy() if total is None else total + sub_sum
        if len(self.subfolders) > 1:
            spectra.append(("all", "all loaded scans", total))
        for sub, label, spectrum in spectra:
            energy = zero + np.arange(len(spectrum)) * step
            for name, e0 in lines.items():
                row = dict(sample=sub, scan=label, total_counts=float(spectrum.sum()), line=name, expected_keV=e0,
                           found=False, measured_keV=np.nan, shift_keV=np.nan)
                sel = np.where(np.abs(energy - e0) <= window_keV)[0]
                if len(sel) >= 3:
                    k = sel[np.argmax(spectrum[sel])]
                    base = np.median(spectrum[sel])
                    if spectrum[k] - base > 5 * np.sqrt(max(base, 1.0)):
                        measured = energy[k]
                        if 0 < k < len(spectrum) - 1:
                            y0, y1, y2 = spectrum[k - 1], spectrum[k], spectrum[k + 1]
                            denom = y0 - 2 * y1 + y2
                            if denom != 0:
                                measured = energy[k] + 0.5 * (y0 - y2) / denom * step
                        row.update(found=True, measured_keV=float(measured), shift_keV=float(measured - e0))
                rows.append(row)
        table = pd.DataFrame(rows)
        shifted = table[table["found"] & (table["shift_keV"].abs() > tolerance_keV)]
        if len(shifted):
            warnings.warn("EDX lines sit away from the run's energy axis (offset %g keV, %g keV per channel):\n%s"
                          % (zero, step, shifted[["scan", "line", "expected_keV", "measured_keV", "shift_keV"]].to_string(index=False)))
        self.edx_energy_check = table
        table.to_csv(self.run_path("edx_energy_check.csv"), index=False)
        if getattr(self, "run_record", None) is not None:
            self.run_record.resolve(edx_energy_check="edx_energy_check.csv", lines_shifted=int(len(shifted)))
        return table


    @staticmethod
    def _weak_check_text(info):
        """The weak-pattern check of a mask setting as text: 'none' or e.g. 'fit > 0.45'."""
        if not info or info.get("weak_measure") is None:
            return "none"
        return "%s > %g" % (info["weak_measure"], info["weak_limit"])

    def _scan_rows(self, masks_by_lv, rule, weak_by_scan=None, weak_check="none"):
        """Rows of the per-scan table for masks given as [component][subfolder][scan]. Each row names the
        fit (fit_id), the component's main ring, the mask rule and the weak-pattern check."""
        rows = []
        rings = getattr(self, "main_ring_q", None) or [np.nan] * self.num_comp
        for lv in range(self.num_comp):
            k = 0
            for i, sub in enumerate(self.subfolders):
                for j, path in enumerate(self.loaded_data_path[i]):
                    mask = np.asarray(masks_by_lv[lv][i][j]) > 0
                    coeff = np.asarray(self.run_SI.coeffs_reshape[k][:, :, lv], dtype=float)
                    weak = int(np.asarray(weak_by_scan[i][j]).sum()) if weak_by_scan is not None else 0
                    rows.append(dict(fit_id=getattr(self, "fit_id", None), sample=sub, scan=os.path.basename(path)[:15],
                                     component="LV%d" % (lv + 1), main_ring_q=rings[lv],
                                     mask_pixels=int(mask.sum()), scan_pixels=int(mask.size),
                                     fraction=float(mask.sum() / mask.size), mean_coefficient=float(coeff.mean()),
                                     mean_coefficient_in_mask=float(coeff[mask].mean()) if mask.any() else np.nan,
                                     mask_rule=rule, weak_check=weak_check, weak_pixels=weak))
                    k += 1
        return pd.DataFrame(rows)

    @staticmethod
    def _sample_summary(table, n_boot, boot_seed, keys=("sample", "component")):
        """Per group: number of scans, mean fraction, scan-to-scan SD, a t 95% interval of the mean (it widens
        as the number of scans falls; the report uses it) and a bootstrap 95% interval (with 3 scans a
        bootstrap can draw only 10 different resamples, so it comes out too narrow)."""
        rng = np.random.default_rng(boot_seed)
        summary = []
        for key, g in table.groupby(list(keys), sort=False):
            f = g["fraction"].to_numpy()
            boots = rng.choice(f, size=(n_boot, len(f)), replace=True).mean(axis=1)
            row = {c: g[c].iloc[0] for c in ("fit_id",) if c in g.columns}
            row.update(zip(keys, key if isinstance(key, tuple) else (key,)))
            if "main_ring_q" in g.columns:
                row["main_ring_q"] = g["main_ring_q"].iloc[0]
            t_low, t_high = t_interval(f)
            row.update(scans=len(f), mean_fraction=float(f.mean()),
                       sd_between_scans=float(f.std(ddof=1)) if len(f) > 1 else np.nan,
                       t95_low=t_low, t95_high=t_high,
                       ci95_low=float(np.percentile(boots, 2.5)), ci95_high=float(np.percentile(boots, 97.5)))
            summary.append(row)
        return pd.DataFrame(summary)

    def per_scan_table(self, n_boot=2000, boot_seed=0, save=True):
        """One row per scan and component from the current masks (the rule NMF_comparison used): the fit ID,
        the component and its main ring, mask pixels, scan pixels, fraction of the scan, mean coefficient over
        the scan and inside the mask, the mask rule, the weak-pattern check and the scan's weak-pattern pixels.
        Per sample (subfolder) and component: the mean fraction over its scans, the scan-to-scan SD, a t 95%
        interval of the mean (used by the report) and a bootstrap 95% interval (scans resampled with
        replacement, seed boot_seed). Saved as CSV in the run folder."""
        if not hasattr(self, "thresh_coeff_split"):
            raise ValueError("No masks yet: run NMF_comparison first.")
        rule = getattr(self, "mask_rule", "percentile")
        info = getattr(self, "mask_settings", None) or {"rule": "percentile",
                                                        "percentile_threshold": getattr(self, "percentile_threshold", np.nan)}
        table = self._scan_rows(self.thresh_coeff_split, rule, getattr(self, "weak_split", None), self._weak_check_text(info))
        summary = self._sample_summary(table, n_boot, boot_seed)
        self.scan_table, self.scan_summary = table, summary
        self.scan_table_settings = {"mask_rule": describe_rule(info), "n_boot": n_boot, "boot_seed": boot_seed,
                                    "fit_id": getattr(self, "fit_id", None)}
        if save:
            table.to_csv(self.run_path("per_scan_table.csv"), index=False)
            summary.to_csv(self.run_path("per_sample_summary.csv"), index=False)
            if getattr(self, "run_record", None) is not None:
                self.run_record.resolve(files=["per_scan_table.csv", "per_sample_summary.csv"], **self.scan_table_settings)
        return table, summary


    def mask_rule_comparison(self, rules=MASK_RULES, percentile_threshold=90, share_threshold=0.3, weak_measure=None,
                             weak_limit=None, n_boot=2000, boot_seed=0, save=True):
        """The per-scan table under each mask rule, side by side, from the current NMF fit. The masks in
        use (from NMF_comparison) are not changed. The weak-pattern check (weak_measure, weak_limit)
        applies to every rule.
        Saved as mask_rule_comparison.csv (one row per rule, scan and component) and
        mask_rule_summary.csv (per rule, sample and component: mean, scan-to-scan SD, t and bootstrap 95%
        intervals) in the run folder; every row carries the fit ID. Returns (table, summary)."""
        tables, settings = [], {}
        for rule in rules:
            masks, weak, info = self._component_masks(rule, percentile_threshold, share_threshold, weak_measure, weak_limit)
            by_lv = [self._split_by_scan([m[..., lv] for m in masks]) for lv in range(self.num_comp)]
            tables.append(self._scan_rows(by_lv, rule, self._split_by_scan(weak), self._weak_check_text(info)))
            settings[rule] = info["description"]
        table = pd.concat(tables, ignore_index=True)
        summary = self._sample_summary(table, n_boot, boot_seed, keys=("mask_rule", "sample", "component"))
        self.rule_table, self.rule_summary, self.rule_settings = table, summary, settings
        if save:
            table.to_csv(self.run_path("mask_rule_comparison.csv"), index=False)
            summary.to_csv(self.run_path("mask_rule_summary.csv"), index=False)
            if getattr(self, "run_record", None) is not None and getattr(self, "_record_depth", 1) <= 1:
                self.run_record.resolve(files=["mask_rule_comparison.csv", "mask_rule_summary.csv"], rules=settings)
        return table, summary


    def sample_contrasts(self, reference=None, all_rules=False, level=0.95, save=True):
        """Differences between samples within this fit (see sendepsic.compare.sample_contrasts): per component
        and pair of samples (or each sample against reference), the difference of their mean fractions, its
        Welch t interval from the two samples' scan-to-scan spreads, the scan counts and whether the interval
        excludes zero.
        all_rules=False: from the per-scan table (the rule in use; run per_scan_table first), saved as
        sample_contrasts.csv. all_rules=True: from mask_rule_comparison's table (every rule), saved as
        sample_contrasts_all_rules.csv. Nothing corrects for testing many pairs; the report says how many
        pairs were tested. Returns the table."""
        source = getattr(self, "rule_table" if all_rules else "scan_table", None)
        if source is None:
            raise ValueError("Run %s first." % ("mask_rule_comparison" if all_rules else "per_scan_table"))
        made_by = set(source["fit_id"].dropna()) if "fit_id" in source.columns else set()
        if made_by and made_by != {getattr(self, "fit_id", None)}:
            raise ValueError("The %s is from fit %s, but the current fit is %s: run %s again." % (
                "mask-rule table" if all_rules else "per-scan table", "/".join(sorted(made_by)), getattr(self, "fit_id", None),
                "mask_rule_comparison" if all_rules else "per_scan_table"))
        table = _sample_contrasts(source, reference=reference, level=level)
        name = "sample_contrasts_all_rules.csv" if all_rules else "sample_contrasts.csv"
        if all_rules:
            self.rule_contrasts = table
        else:
            self.contrasts = table
        self.contrast_settings = {"reference": reference, "level": level}
        if save:
            table.to_csv(self.run_path(name), index=False)
            if getattr(self, "run_record", None) is not None and getattr(self, "_record_depth", 1) <= 1:
                found = int((table["excludes_zero"] == True).sum()) if len(table) else 0
                self.run_record.resolve(files=[name], pairs_tested=int(len(table)), intervals_excluding_zero=found,
                                        fit_id=getattr(self, "fit_id", None))
        return table

    def _count_check(self):
        """The declared component count beside the counts component_sweep suggests at its suggest threshold
        (None until both a fit and a sweep exist). same_input: whether the sweep ran on the same NMF input as
        the fit. differs: the declared count is not among the counts suggested (one per seed)."""
        plateau = getattr(self, "component_plateau", None)
        if plateau is None or not hasattr(self, "num_comp") or not hasattr(self, "input_id"):
            return None
        t = getattr(self, "count_suggest_threshold", 0.05)
        row = plateau[np.isclose(plateau["threshold"].astype(float), t)]
        suggested = sorted({int(v) for c, v in row.iloc[0].items() if str(c).startswith("seed")}) if len(row) else []
        return {"declared": int(self.num_comp), "suggest_threshold": float(t), "suggested": suggested,
                "same_input": bool(getattr(self, "component_sweep_input_id", None) == self.input_id),
                "differs": bool(suggested) and int(self.num_comp) not in suggested}

    def component_sweep(self, num_comp_list=tuple(range(2, 15)), seeds=(0, 1, 2), plateau_thresholds=(0.005, 0.01, 0.02, 0.05),
                        save=True, suggest_threshold=0.05, **nmf_kwargs):
        """NMF reconstruction error for each component count and seed; each fit starts afresh from its seed.
        The plateau rule: the count N after which one more component lowers the error by less than a
        threshold fraction of it; listed for each threshold and seed. The NMF fit in use before the sweep
        is restored afterwards. Saved (sweep and plateau table, and a figure) in the run folder.
        The count stays the user's setting (NMF_decompose's num_comp): the sweep only suggests one. The
        run record and the report put the declared count beside the counts suggested at suggest_threshold
        (5% by default) and say when they differ, when the sweep ran on the same NMF input as the fit."""
        if suggest_threshold not in plateau_thresholds:
            plateau_thresholds = tuple(plateau_thresholds) + (suggest_threshold,)
        kept = {k: getattr(self, k) for k in ("run_SI", "num_comp", "nmf_seed", "NMF_profile_type", "nmf_params", "fit_id",
                                              "input_id", "fit_settings", "main_ring_q", "component_names",
                                              "nmf_reconstruction_err") if hasattr(self, k)}
        nmf_kwargs.setdefault("verbose", False)
        rows = []
        try:
            for seed in seeds:
                for n in num_comp_list:
                    self.NMF_decompose(n, seed=seed, **nmf_kwargs)
                    rows.append(dict(seed=seed, num_comp=int(n), error=float(self.run_SI.DR.reconstruction_err_),
                                     input_id=self.input_id))
        finally:
            for k, v in kept.items():
                setattr(self, k, v)
        sweep = pd.DataFrame(rows)
        sweep["relative_drop_from_previous"] = sweep.groupby("seed")["error"].transform(lambda e: (e.shift(1) - e) / e.shift(1))
        plateau = []
        for t in plateau_thresholds:
            row = {"threshold": t}
            for seed, g in sweep.groupby("seed"):
                g = g.sort_values("num_comp")
                drops = g["relative_drop_from_previous"].to_numpy()
                counts = g["num_comp"].to_numpy()
                n_plateau = counts[-1]
                for k in range(len(counts) - 1):
                    if drops[k + 1] < t:
                        n_plateau = counts[k]
                        break
                row["seed %s" % seed] = int(n_plateau)
            plateau.append(row)
        plateau = pd.DataFrame(plateau)
        self.component_sweep_table, self.component_plateau = sweep, plateau
        inputs = sorted(set(sweep["input_id"]))
        self.component_sweep_input_id = inputs[0] if len(inputs) == 1 else None
        self.count_suggest_threshold = suggest_threshold
        if save:
            sweep.to_csv(self.run_path("component_sweep.csv"), index=False)
            plateau.to_csv(self.run_path("component_plateau.csv"), index=False)
            fig, ax = plt.subplots(figsize=(6, 4))
            for seed, g in sweep.groupby("seed"):
                ax.plot(g["num_comp"], g["error"], marker="o", label="seed %s" % seed)
            ax.set_xlabel("Number of components"); ax.set_ylabel("Reconstruction error"); ax.legend()
            fig.tight_layout(); fig.savefig(self.run_path("component_sweep.png"), dpi=100); plt.close(fig)
            if getattr(self, "run_record", None) is not None:
                self.run_record.resolve(files=["component_sweep.csv", "component_plateau.csv", "component_sweep.png"],
                                        plateau=plateau.to_dict(orient="records"), input_id=self.component_sweep_input_id,
                                        component_count=self._count_check())
        return sweep, plateau


    def _au_report_lines(self):
        """Report lines on the Au cross-grating reference: per subfolder, which Au scans the files match and how
        closely, and the spread between the session's Au scans."""
        matches = getattr(self, "au_matches", None)
        if matches is None or all(m is None for sub in matches for m in sub):
            return ["- **Au Reference**: none given; the files' q steps are used as they are"]
        lines = [f"- **Au Reference** (tolerance {100 * self.au_tolerance:.2g}%, "
                 f"{'files outside it corrected' if self.au_correct else 'files outside it only named'}):"]
        for i, sub in enumerate(self.subfolders):
            sub_matches = matches[i]
            if all(m is None for m in sub_matches):
                lines.append(f"  - `{sub}`: no Au reference")
                continue
            names = sorted({os.path.basename(m["au_reference"]) for m in sub_matches})
            worst = max(abs(m["au_difference"]) for m in sub_matches)
            n_off = sum(m["outside_tolerance"] for m in sub_matches)
            spread = "; ".join(f"{length}: {'%.2f%%' % (100 * v['spread']) if v['spread'] is not None else 'one scan'} "
                               f"between {v['scans']} Au scan(s)" for length, v in self.au_spreads.get(sub, {}).items())
            lines.append(f"  - `{sub}`: {len(sub_matches)} file(s) match {', '.join(names)}; largest difference "
                         f"{100 * worst:.3f}%; {n_off} outside the tolerance. Spread of the session's Au scans: {spread}")
        return lines

    def summary_report(self):
        """Generates a comprehensive Markdown report summarizing the data processing and analysis results."""
        report = []
        report.append("# Radial Profile Analysis Summary Report\n")
        
        report.append("## 1. General Configuration")
        report.append(f"- **Base Directory**: `{self.base_dir}`")
        report.append(f"- **Subfolders**: {self.subfolders}")
        report.append(f"- **Profile Length**: {self.profile_length}")
        report.append(f"- **Number of Files to Load (per Subfolder)**: {self.num_load}")
        if getattr(self, "run_dir", None):
            report.append(f"- **Run Folder** (outputs and run_record.json): `{self.run_dir}`")
        if getattr(self, "selection_seed", None) is not None:
            report.append(f"- **Scan Selection Seed**: `{self.selection_seed}`")
        if getattr(self, "nmf_seed", None) is not None:
            report.append(f"- **NMF Seed**: `{self.nmf_seed}`")
        report.append(f"- **Rebin 256**: {self.rebin_256}")
        report.append(f"- **Simultaneous EDX**: {self.simult_edx}")
        report.append(f"- **Zernike Moments**: {self.zernike}")
        if self.include_key:
            report.append(f"- **Include Keys**: {self.include_key}")
        if self.exclude_key:
            report.append(f"- **Exclude Keys**: {self.exclude_key}")
        report.append("")
        
        report.append("## 2. Loaded Datasets")
        for i, sub in enumerate(self.subfolders):
            report.append(f"### Subfolder: `{sub}`")
            for j, fpath in enumerate(self.loaded_data_path[i]):
                edx_info = ""
                if self.simult_edx:
                    edx_info = f" (EDX: `{os.path.basename(self.loaded_edx_path[i][j])}`)"
                step_info = ""
                if hasattr(self, 'pixel_size_split') and hasattr(self, 'scan_step_split'):
                    step_info = f" (q step {self.pixel_size_split[i][j]:.7g} 1/Å, scan step {_format_scan_step(self.scan_step_split[i][j])})"
                report.append(f"- Sample {j+1}: `{os.path.basename(fpath)}`{step_info}{edx_info}")
        report.append("")
        
        if hasattr(self, 'crop') and self.crop:
            report.append("## 3. Preprocessing")
            report.append(f"- **Center Beam Alignment Crop**: `top:bottom, left:right = {self.crop}`")
            report.append("")
            
        if hasattr(self, 'from_unit'):
            report.append("## 4. Reciprocal Space Settings")
            report.append(f"- **Scattering Vector Range**: `[{self.from_unit:.4f}, {self.to_unit:.4f}] 1/Å` (Indices: `[{self.from_ind}, {self.to_ind}]`)")
            report.append(f"- **Reciprocal Pixel Size**: `{self.pixel_size_inv_Ang:.6f} 1/Å`")
            report.extend(self._au_report_lines())
            if getattr(self, 'q_resampled', False):
                report.append(f"- **Common q-Grid**: the files' steps differ (or a step was declared), so every profile was resampled onto `{self.q_grid_step:.7g} 1/Å` per channel, `{self.profile_length}` channels, keeping each profile's integral over q")
            if getattr(self, 'peak_all', None) is not None:
                windows = ", ".join([f"{p-self.peak_half_width:.4f}~{p+self.peak_half_width:.4f}" for p in self.peak_all])
                report.append(f"- **High-Variance Windows (1/Å, found on all subfolders together, {self.peak_profile_type} profiles)**: {windows if windows else 'none found'}")
            if hasattr(self, 'str_path') and self.str_path:
                report.append("- **CIF Files Loaded**:")
                for adr in self.str_path:
                    report.append(f"  - `{os.path.basename(adr)}`")
                if hasattr(self, 'peak_sf') and self.peak_sf:
                    report.append("- **Simulated Phase Peak Positions (1/Å)**:")
                    for key, peaks in self.peak_sf.items():
                        peaks_str = ", ".join([f"{p:.3f}" for p in peaks])
                        report.append(f"  - `{key}`: [{peaks_str}]")
            report.append("")
            
        if hasattr(self, 'num_comp'):
            report.append("## 5. NMF Decomposition & Area Ratios")
            if getattr(self, "fit_id", None):
                report.append(f"- **Fit**: `{self.fit_id}` (NMF input `{self.input_id}`), one joint fit of "
                              f"{', '.join(self.subfolders)}; every table made from it carries this ID, and tables "
                              "from different fits do not compare (sendepsic.compare.combine_runs refuses to join them)")
            report.append(f"- **Number of Components**: {self.num_comp} (declared)")
            if getattr(self, "component_names", None):
                report.append(f"- **Components** (named by their loading vector's strongest peak): "
                              f"{'; '.join(self.component_names)}")
            report.append(f"- **Profile Type Decomposed**: `{self.NMF_profile_type}`")
            if hasattr(self, 'nmf_reconstruction_err') and self.nmf_reconstruction_err is not None:
                report.append(f"- **Reconstruction Error**: {self.nmf_reconstruction_err:.6f}")
            if hasattr(self, 'nmf_params'):
                params_str = ", ".join([f"{k}={v}" for k, v in self.nmf_params.items()])
                report.append(f"- **Decomposition Parameters**: {params_str}")
            if getattr(self, 'mask_settings', None):
                report.append(f"- **Mask Rule**: {self.mask_settings['description']}")
            elif getattr(self, 'percentile_threshold', None) is not None:
                report.append(f"- **Coefficient Percentile Threshold**: {self.percentile_threshold}%")
            report.append("")
            
            # Compute and show the area occupancy table
            if hasattr(self, 'thresh_coeff_split') and self.thresh_coeff_split:
                report.append("### Phase Area Occupancy Ratios")
                if getattr(self, "mask_rule", "percentile") == "share":
                    report.append("Each mask holds the pixels where the component's share of the signal reaches "
                                  f"{self.mask_settings['share_threshold']:g}: the area where it is present. A pixel can "
                                  "count for several components, so a row can add up to more than 100%.")
                elif getattr(self, "mask_rule", "percentile") == "assign":
                    report.append("Each pixel is given to the component with the largest share of its signal: the area "
                                  "where it dominates. A row adds up to 100% less the weak-pattern pixels.")
                if getattr(self, "percentile_threshold", None) is not None:
                    report.append(f"Each mask is the top {100 - self.percentile_threshold:g}% of its component's coefficients, pooled over "
                                  f"every loaded file, so each column averages {100 - self.percentile_threshold:g}% over the files by "
                                  "construction: the columns show how a component spreads between files, not how much of the "
                                  "sample it covers.")
                headers = ["Subfolder", "Sample Filename"]
                for lv in range(self.num_comp):
                    headers.append(f"{self._component_label(lv)} Area % (px)")
                
                rows = []
                for i, sub in enumerate(self.subfolders):
                    num_img = len(self.radial_var_split[i])
                    for j in range(num_img):
                        file_name = os.path.basename(self.loaded_data_path[i][j])
                        row = [sub, file_name]
                        for lv in range(self.num_comp):
                            binary_map = self.thresh_coeff_split[lv][i][j]
                            total_pixels = binary_map.size
                            active_pixels = np.sum(binary_map)
                            pct = (active_pixels / total_pixels) * 100
                            row.append(f"{pct:.2f}% ({active_pixels}/{total_pixels})")
                        rows.append(row)
                
                table_lines = []
                table_lines.append("| " + " | ".join(headers) + " |")
                table_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
                for row in rows:
                    table_lines.append("| " + " | ".join(map(str, row)) + " |")
                report.append("\n".join(table_lines))
                report.append("")

        if getattr(self, 'clustering_params', None) and getattr(self, 'areas_made', True):
            report.append("## 6. Spatial Clustering of Grain Areas")
            report.append(f"- **Algorithm**: `{self.clustering_params.get('algorithm')}`")
            report.append(f"- **Parameters**: `eps={self.clustering_params.get('eps')}`, `min_sample={self.clustering_params.get('min_sample')}`")
            report.append(f"- **Thresholding Map**: `{self.clustering_params.get('threshold_map')}`")
            report.append(f"- **Selected Dataset**: `{os.path.basename(self.selected_data_path)}`")
            if getattr(self, 'cluster_settings_per_scan', None):
                report.append("- **Clustering Settings per Scan** (in scan pixels):")
                for entry in self.cluster_settings_per_scan:
                    report.append(f"  - `{entry['file']}`: eps={entry['eps']}, min_sample={entry['min_sample']}, scan step {entry['scan_step']}")
            if hasattr(self, 'clustered_lv') and self.clustered_lv:
                report.append("- **Clusters Found by Loading Vector**:")
                for lv, clustered_map in enumerate(self.clustered_lv):
                    num_clusters = int(np.max(clustered_map))
                    report.append(f"  - **LV{lv+1}**: {num_clusters} cluster(s) detected")
            report.append("")

        if getattr(self, 'scan_summary', None) is not None:
            report.append("## Per-Sample Fractions with Scan-to-Scan Spread")
            report.append(f"Mask rule: {self.scan_table_settings['mask_rule']}. Mean over each sample's scans, the SD between scans, "
                          "and a t 95% interval of the mean, which widens as the number of scans falls (a bootstrap interval "
                          "is in per_sample_summary.csv; with 3 scans it can draw only 10 different resamples and comes out "
                          "too narrow). One row per scan: per_scan_table.csv in the run folder.")
            headers = ["Sample", "Component", "Scans", "Mean Fraction", "SD Between Scans", "95% Interval (t)"]
            lines_ = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
            for _, r in self.scan_summary.iterrows():
                sd = "-" if not np.isfinite(r["sd_between_scans"]) else f"{100 * r['sd_between_scans']:.1f}%"
                ci = "-" if not np.isfinite(r["t95_low"]) else f"{100 * r['t95_low']:.1f}–{100 * r['t95_high']:.1f}%"
                lv = int(str(r['component'])[2:]) - 1
                lines_.append(f"| {r['sample']} | {self._component_label(lv)} | {int(r['scans'])} | {100 * r['mean_fraction']:.1f}% | "
                              f"{sd} | {ci} |")
            report.append("\n".join(lines_))
            report.append("")

        if getattr(self, 'contrasts', None) is not None and len(self.contrasts):
            c = self.contrasts
            level = self.contrast_settings.get("level", 0.95)
            ref = self.contrast_settings.get("reference")
            found = c[c["excludes_zero"] == True]
            no_interval = int(c["excludes_zero"].isna().sum())
            report.append("## Differences Between Samples")
            report.append(f"Within fit `{getattr(self, 'fit_id', '')}`: for each component, "
                          + (f"each sample against `{ref}`" if ref is not None else "each pair of samples")
                          + f" (difference of mean fractions, first minus second), with a Welch t {100 * level:g}% interval "
                          f"from the two samples' scan-to-scan spreads. {len(c)} differences tested; {len(found)} have an "
                          f"interval that excludes zero" + (f"; {no_interval} have too few scans for an interval" if no_interval else "")
                          + f". Nothing corrects for testing many pairs: about 1 in 20 differences that are not real still "
                          "exclude zero. Every difference: sample_contrasts.csv in the run folder.")
            if len(found):
                headers = ["Component", "Samples", "Scans", "Difference", f"{100 * level:g}% Interval"]
                lines_ = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
                for _, r in found.iterrows():
                    lv = int(str(r['component'])[2:]) - 1
                    lines_.append(f"| {self._component_label(lv)} | {r['sample_a']} − {r['sample_b']} | "
                                  f"{int(r['scans_a'])}, {int(r['scans_b'])} | {100 * r['difference']:+.1f} points | "
                                  f"{100 * r['ci_low']:+.1f} to {100 * r['ci_high']:+.1f} |")
                report.append("\n".join(lines_))
            report.append("")

        if getattr(self, 'component_plateau', None) is not None:
            report.append("## Component Count: Plateau Rule")
            report.append("The count after which one more component lowers the reconstruction error by less than the threshold "
                          "fraction, per seed (component_sweep.csv has every error). The count used is the declared one; the "
                          "sweep only suggests.")
            check = self._count_check()
            if check is not None:
                suggested = ", ".join(str(n) for n in check["suggested"]) or "none"
                text = (f"Declared count {check['declared']}; the sweep suggests {suggested} at "
                        f"{100 * check['suggest_threshold']:g}%")
                if not check["same_input"]:
                    text += " (the sweep ran on a different NMF input from the fit, so the two do not compare)"
                elif check["differs"]:
                    text += ": **they differ**"
                else:
                    text += ": they agree"
                report.append(text + ".")
            cols = list(self.component_plateau.columns)
            lines_ = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
            for r in self.component_plateau.to_dict(orient="records"):
                lines_.append("| " + " | ".join(("%g" % r[c]) if c == "threshold" else str(int(r[c])) for c in cols) + " |")
            report.append("\n".join(lines_))
            report.append("")

        if getattr(self, 'mask_num_pixel', None):
            over_mask, made = getattr(self, "average_over", "areas") == "mask", getattr(self, "areas_made", True)
            in_mask = getattr(self, "component_num_pixel", None) or {}
            in_areas = getattr(self, "area_num_pixel", None) or self.num_pixel      # states saved before January 2027
            in_both = getattr(self, "area_in_mask", None) or self.mask_num_pixel
            added = getattr(self, "area_not_in_mask", None) or {k: in_areas[k] - in_both[k] for k in in_areas}
            report.append("## 7. Averaged Pixels and Areas")
            report.append("Profiles and EDX are averaged over " + ("every pixel of each component's mask, once; no clustering and no "
                          "outline." if over_mask else "the pixels inside the areas' outlines, so they depend on what the clustering keeps."))
            if made:
                report.append("The areas group mask pixels that lie close together (DBSCAN) and fill each group's outline. " + (
                              "They are used only for the patterns saved per area. " if over_mask else "")
                              + "\"Left Out\" is the share of the mask pixels in no area (isolated, in a small grain, or in an area "
                              "that is too large); \"Not in Mask\" the share of the area pixels that the outlines added.")
            headers = ["Subfolder", "LV", "Mask Pixels"] + (["Areas", "Area Pixels", "Left Out", "Not in Mask"] if made else [])
            rows, share = [], lambda part, whole: "%.0f%%" % (100 * part / whole) if whole else "-"
            for i, sub in enumerate(self.subfolders):
                for lv in range(self.num_comp):
                    key = 'sub_index_%d_LV%d'%(i+1, lv+1)
                    whole, kept, area, extra = (int(d.get(key, 0)) for d in (in_mask, in_both, in_areas, added))
                    rows.append([sub, f"LV{lv+1}", str(whole) if in_mask else "-"] + (
                        [str(self.num_areas.get(key, 0)), str(area), share(whole - kept, whole), share(extra, kept + extra)] if made else []))
            table_lines = []
            table_lines.append("| " + " | ".join(headers) + " |")
            table_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
            for row in rows:
                table_lines.append("| " + " | ".join(row) + " |")
            report.append("\n".join(table_lines))
            report.append("")

        return "\n".join(report)

    def __getstate__(self):
        state = self.__dict__.copy()
        blacklist = [
            'data_3d', 'radial_var_sum_split',
            'radial_avg_split', 'radial_avg_sum_split', 'edx_split',
            'edx_raw', 'BF_disc_align', 'run_SI', 'zernike_split',
            'zernike_sum_split', 'zernike', 'virtual_lv'
        ]
        for key in blacklist:
            if key in state:
                state[key] = None
        
        if 'radial_var_split' in state and state['radial_var_split'] is not None:
            try:
                state['radial_var_split'] = [[None for _ in sublist] for sublist in state['radial_var_split']]
            except Exception:
                state['radial_var_split'] = None
                
        return state

    def save_state(self, filepath):
        """Pickles the object state to a file for downstream cross-analysis. The area patterns stay in area_patterns.h5
        in the run folder; the state holds only where they are."""
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        print(f"Object state successfully saved to {filepath}")
            


# Steps whose settings go into the run record (calls made inside another recorded step are not
# recorded again).
for _name in ("basic_setup", "center_beam_alignment_check", "NMF_decompose", "NMF_comparison", "effective_small_area",
              "small_area_investigation", "single_phase_investigation", "scattering_range_of_interest", "variance_map",
              "high_variance_map", "Xcorrel", "NMF_summary_save", "NMF_summary_save_specific", "summary_save",
              "summary_save_specific", "sum_edx", "check_edx_energy", "per_scan_table", "component_sweep",
              "mask_rule_comparison", "sample_contrasts"):
    if hasattr(radial_profile_analysis, _name):
        setattr(radial_profile_analysis, _name, recorded(getattr(radial_profile_analysis, _name)))
