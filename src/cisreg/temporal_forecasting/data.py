"""Public Multiome validation and raw-count donor-day aggregation."""

import hashlib
import json
import re
from contextlib import ExitStack

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem, sparse_dataset
from scipy import sparse

NAME = re.compile(r"GSE305370_multiome_donor_(\d+)_day_(\d+)_processed\.h5mu$")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def matrix(node):
    return sparse_dataset(node) if isinstance(node, h5py.Group) else node


def count_source(group):
    """Use explicit count paths first, then independently validate every value."""
    locations = ("layers/counts", "layers/raw_counts", "layers/raw", "raw/X", "X")
    for key in locations:
        if key not in group or not isinstance(group[key], (h5py.Group, h5py.Dataset)):
            continue
        node = group[key]
        if isinstance(node, h5py.Group) and "data" not in node:
            continue
        v = node["data"] if isinstance(node, h5py.Group) else node
        if not v.size:
            continue
        probe = v[: min(v.shape[0], 50000)] if v.ndim == 1 else v[: min(16, v.shape[0])]
        if (
            np.isfinite(probe).all()
            and (probe >= 0).all()
            and np.equal(probe, np.floor(probe)).all()
        ):
            var = "raw/var" if key == "raw/X" else "var"
            return key, matrix(node), read_elem(group[var])
    raise ValueError(
        f"No raw-count candidate in {group.name}; available layers: {list(group.keys())}"
    )


def modality(group):
    for name in ("rna", "gex", "RNA", "GEX"):
        if name in group:
            rna = group[name]
            break
    else:
        raise ValueError("RNA modality unavailable")
    for name in ("atac", "ATAC"):
        if name in group:
            return rna, group[name]
    raise ValueError("ATAC modality unavailable")


def align(rna_ids, atac_ids):
    rna_ids, atac_ids = pd.Index(rna_ids), pd.Index(atac_ids)
    if not rna_ids.is_unique or not atac_ids.is_unique:
        raise ValueError("Duplicated paired barcodes")
    common = rna_ids[rna_ids.isin(atac_ids)]
    if common.empty:
        raise ValueError("No exact-barcode paired cells")
    return rna_ids.get_indexer(common), atac_ids.get_indexer(common)


def feature_names(var, modality_name):
    candidates = (
        ("gene_symbols", "gene_name", "feature_name", "symbol")
        if modality_name == "rna"
        else ("peak", "feature_id")
    )
    index = var.index.to_numpy(dtype=str)
    for key in candidates:
        if key in var and var[key].notna().all() and var[key].is_unique:
            values = var[key].to_numpy(dtype=str)
            if modality_name == "rna" or np.char.startswith(values, "chr").mean() > 0.5:
                return values
    if not var.index.is_unique:
        if modality_name == "rna" and var["gene_ids"].is_unique:
            duplicate = var.index.duplicated(keep=False)
            index = np.where(duplicate, var["gene_ids"].to_numpy(dtype=str), index)
        else:
            raise ValueError("Feature keys are not unique")
    return index


def matching_column(frame, candidates):
    names = {str(k).lower(): k for k in frame}
    return next((names[k] for k in candidates if k in names), None)


def verify_fields(frame, donor, day):
    for keys, expected in [
        (("donor", "donor_id", "donorid"), donor),
        (("day", "timepoint", "time_point", "sampling_day"), day),
    ]:
        key = matching_column(frame, keys)
        if key is None:
            continue
        numbers = frame[key].dropna().astype(str).str.extract(r"(\d+)(?:\.0)?$")[0].dropna()
        if len(numbers) and set(numbers.astype(int)) != {int(expected)}:
            raise ValueError(f"{key} disagrees with source filename")


def accumulate(raw, indices, masks):
    """Validate entire selected raw matrix, then aggregate in bounded row chunks."""
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate matrix rows in pseudobulk")
    names = list(masks)
    sums = np.zeros((len(names), raw.shape[1]), dtype=np.int64)
    detections = np.zeros_like(sums)
    depths = np.empty(len(indices), dtype=np.int64)
    nonzeros = np.empty_like(depths)
    maximum = 0
    order = np.argsort(indices)
    for start in range(0, len(indices), 2048):
        chunk = order[start : start + 2048]
        positions = indices[chunk]
        first, last = int(positions[0]), int(positions[-1])
        sub = sparse.csr_matrix(raw[first : last + 1])[positions - first]
        sub.eliminate_zeros()
        data = sub.data
        if (
            not np.isfinite(data).all()
            or (data < 0).any()
            or not np.equal(data, np.floor(data)).all()
        ):
            raise ValueError("Transformed or invalid values found in purported raw count matrix")
        maximum = max(maximum, int(data.max(initial=0)))
        depths[chunk] = np.ravel(sub.sum(axis=1, dtype=np.int64))
        nonzeros[chunk] = sub.getnnz(axis=1)
        for j, mask in enumerate(masks.values()):
            block = sub[mask[chunk]]
            sums[j] += np.ravel(block.sum(axis=0, dtype=np.int64))
            detections[j] += np.bincount(block.indices, minlength=raw.shape[1])
    return sums, detections, depths, nonzeros, maximum


def barcode_positions(processed, native):
    """One library may have a renumbered GEM suffix after dataset concatenation."""
    if processed.isin(native).all() and native.is_unique:
        return native.get_indexer(processed), "exact"

    def clean(ids):
        return ids.str.extract(r"^([ACGT]{16})-\d+$", expand=False)

    p, n = pd.Index(clean(processed)), pd.Index(clean(native))
    if not p.is_unique or not n.is_unique or p.hasnans or n.hasnans or not p.isin(n).all():
        raise ValueError("Cannot establish one-to-one native barcode alignment within a library")
    return n.get_indexer(p), "within_library_barcode_sequence"


def geo_catalog(metadata):
    native = {}
    for accession, entry in metadata.items():
        title = entry.get("title", "")
        match = re.search(r"Multiome GEX\s+library .* donor (\d+) at Day (\d+)", title)
        if not match:
            continue
        donor, day = match.groups()
        (url,) = (
            x.strip().replace("ftp://", "https://")
            for x in entry["supplementary"]
            if x.strip().endswith("_filtered_feature_bc_matrix.h5")
        )
        library = re.search(r"(SRTP\d+)_filtered", url)[1]
        record = {
            "gsm": accession,
            "donor": donor,
            "day": int(day),
            "url": url,
            "library": library,
            "title": title.strip(),
        }
        if (donor, int(day)) in native:
            raise ValueError("Multiple native libraries for one donor-day need explicit handling")
        native[donor, int(day)] = record
    return native


def summarize(path, native_path, native_record, out, cfg):
    match = NAME.fullmatch(path.name)
    if match is None:
        raise ValueError(f"Unexpected temporal filename {path.name}")
    donor, day_text = match.groups()
    day = int(day_text)
    key = f"{donor}_{day}"
    destination = out / f"{key}.npz"
    audit_file = out / f"{key}.json"
    if destination.exists() and audit_file.exists():
        return json.loads(audit_file.read_text())
    with ExitStack() as stack:
        h = stack.enter_context(h5py.File(path))
        rg, ag = modality(h["mod"])
        r_obs, a_obs = read_elem(rg["obs"]), read_elem(ag["obs"])
        verify_fields(r_obs, donor, day)
        verify_fields(a_obs, donor, day)
        ir, ia = align(r_obs.index, a_obs.index)
        paired_ids = r_obs.index[ir]
        if "obs" in h:
            global_obs = read_elem(h["obs"])
            verify_fields(global_obs, donor, day)
            if not paired_ids.isin(global_obs.index).all():
                raise ValueError("Modality barcodes absent from MuData observation index")
        else:
            global_obs = pd.DataFrame(index=paired_ids)
        if set(r_obs["library"].astype(str)) != {native_record["library"]}:
            raise ValueError("GEO sample library disagrees with processed library metadata")
        native = stack.enter_context(h5py.File(native_path))
        native_rna, native_atac = modality(native["mod"])
        rnobs = read_elem(native_rna["obs"])
        anobs = read_elem(native_atac["obs"])
        rpos, r_alignment = barcode_positions(paired_ids, rnobs.index)
        apos, a_alignment = barcode_positions(paired_ids, anobs.index)
        if not np.array_equal(rnobs.index[rpos], anobs.index[apos]):
            raise ValueError("Native RNA/ATAC barcodes disagree")
        rk, raw_rna, rv = count_source(native_rna)
        ak, raw_atac, av = count_source(native_atac)
        if raw_rna.shape != (len(rnobs), len(rv)) or raw_atac.shape != (len(anobs), len(av)):
            raise ValueError("Raw count shape disagrees with barcode/feature metadata")
        for var in (rv, av):
            if set(var["genome"].dropna().astype(str)) != {"GRCh38"}:
                raise ValueError("Native feature assembly is not GRCh38")
        fragments = a_obs.iloc[ia]["total_fragment_counts"].to_numpy(dtype=float)
        if not np.isfinite(fragments).all() or (fragments <= 0).any():
            raise ValueError("ATAC fragment depth is invalid")
        label_names = (
            "cell_type",
            "celltype",
            "cell_type_annotation",
            "celltype_annotation",
            "celltype_final",
            "cell_type_final",
            "cell_type_annotations",
            "cell_types",
            "celltype_annotation_refined",
            "celltype_major",
        )
        labels = None
        annotation = None
        for frame, origin in ((r_obs, "rna"), (global_obs, "mudata")):
            label_col = matching_column(frame, label_names)
            if label_col is not None:
                labels = frame.loc[paired_ids, label_col].astype("string").fillna("unassigned")
                annotation = f"{origin}:{label_col}"
                break
        masks = {"all": np.ones(len(ir), dtype=bool)}
        if labels is not None:
            for label in sorted(labels.unique()):
                masks[f"state:{label}"] = labels.eq(label).to_numpy(dtype=bool)
        for seed in cfg["equal_cell_seeds"]:
            if len(ir) >= cfg["equal_cells"]:
                rng = np.random.default_rng([seed, int(donor), day])
                mask = np.zeros(len(ir), dtype=bool)
                mask[rng.choice(len(ir), size=cfg["equal_cells"], replace=False)] = True
                masks[f"equal:{seed}"] = mask
        rr, rd, rdepth, rn, rmax = accumulate(raw_rna, rpos, masks)
        aa, ad, adepth, an, amax = accumulate(raw_atac, apos, masks)
        if min(rmax, amax) <= 1:
            raise ValueError("A native matrix is binary; raw counts are required")
        if np.any(rdepth == 0) or np.any(adepth == 0):
            raise ValueError("Zero-depth paired cells must be resolved before aggregation")
        names = list(masks)
        counts = np.array([m.sum() for m in masks.values()])
        rs = feature_names(rv, "rna")
        aps = feature_names(av, "atac")
        batches = {}
        for frame, origin in ((r_obs, "rna"), (a_obs, "atac"), (global_obs, "mudata")):
            for name in frame:
                if re.search("batch|replicate|library|plate", str(name), re.I):
                    batches[f"{origin}:{name}"] = (
                        frame.loc[paired_ids, name].astype("string").dropna().unique().tolist()[:50]
                    )
        summary = dict(
            donor=donor,
            day=day,
            file=path.name,
            bytes=path.stat().st_size,
            sha256=digest(path),
            rna_layer=f"{native_rna.name}/{rk}",
            atac_layer=f"{native_atac.name}/{ak}",
            genome="GRCh38",
            source_native=native_record
            | {
                "file": native_path.name,
                "sha256": digest(native_path),
                "bytes": native_path.stat().st_size,
            },
            native_rna_cells=len(rnobs),
            native_atac_cells=len(anobs),
            rna_native_alignment=r_alignment,
            atac_native_alignment=a_alignment,
            processed_atac_layers=list(ag["layers"]) if "layers" in ag else [],
            flagged_rna_doublets=int(r_obs.iloc[ir]["predicted_doublets"].sum()),
            fragment_depth_quantiles=np.quantile(fragments, [0.1, 0.5, 0.9]).tolist(),
            paired_cells=len(ir),
            rna_cells=len(r_obs),
            atac_cells=len(a_obs),
            rna_features=len(rv),
            atac_features=len(av),
            rna_max_count=rmax,
            atac_max_count=amax,
            rna_depth_quantiles=np.quantile(rdepth, [0.1, 0.5, 0.9]).tolist(),
            atac_depth_quantiles=np.quantile(adepth, [0.1, 0.5, 0.9]).tolist(),
            rna_sparsity=1 - float(rn.mean()) / len(rv),
            atac_sparsity=1 - float(an.mean()) / len(av),
            annotation=annotation,
            groups=dict(zip(names, counts.tolist(), strict=True)),
            batch_fields=batches,
            rna_obs_columns=list(r_obs.columns),
            atac_obs_columns=list(a_obs.columns),
            root_obs_columns=list(global_obs.columns),
            initial_gene_names=rs[:5].tolist(),
            initial_peak_ids=aps[:5].tolist(),
        )
        temporary = destination.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                rna_ids=rs,
                atac_ids=aps,
                rna_source_ids=rv["gene_ids"].astype(str).to_numpy(dtype=str),
                fragments=np.array([fragments[m].sum() for m in masks.values()]),
                groups=np.asarray(names),
                group_n=counts,
                rna=rr,
                atac=aa,
                rna_detected=rd,
                atac_detected=ad,
            )
        temporary.replace(destination)
        write_json(audit_file, summary)
        return summary


def prepare(root, cfg, *, partial=False):
    data = root / "data/interim/temporal_forecasting"
    output = root / "results/temporal_forecasting"
    cache = data / "pseudobulk"
    cache.mkdir(exist_ok=True, parents=True)
    raw = sorted(data.glob("*.h5mu"))
    if not raw:
        raise ValueError("Download the public donor-day Multiome files first")
    catalog = geo_catalog(json.loads((output / "geo_sample_metadata.json").read_text()))
    audit = []
    for file in raw:
        donor, day = NAME.fullmatch(file.name).groups()
        native = catalog[donor, int(day)]
        native_file = data / native["url"].rsplit("/", 1)[-1]
        record = summarize(file, native_file, native, cache, cfg)
        record["url"] = (
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE305nnn/GSE305370/suppl/" + file.name
        )
        audit.append(record)
        print(
            f"{record['donor']} day {record['day']}: {record['paired_cells']} paired cells",
            flush=True,
        )
    observed = {(x["donor"], x["day"]) for x in audit}
    required = {(d, t) for d in cfg["donors"] for t in {a for p in cfg["primary"] for a in p}}
    missing = sorted(required - observed)
    unavailable = []
    for key in sorted(set(catalog) - observed):
        native = catalog[key]
        path = data / native["url"].rsplit("/", 1)[-1]
        check = native.copy()
        if path.exists():
            with h5py.File(path) as h:
                rg, ag = modality(h["mod"])
                ri, ai = align(read_elem(rg["obs"]).index, read_elem(ag["obs"]).index)
                check.update(
                    native_paired_cells=len(ri),
                    bytes=path.stat().st_size,
                    sha256=digest(path),
                    file=path.name,
                )
        check["reason"] = "No matching author-QC processed file with paired quality metrics"
        unavailable.append(check)
    write_json(
        output / "download_qc.json",
        dict(files=audit, missing_primary=missing, unqualified=unavailable),
    )
    if missing and not partial:
        raise ValueError(f"Incomplete primary donor-days: {missing}")
    return audit


def profile_names(cache):
    """Union file-local indexes; explicit masks distinguish filtered features from zero counts."""
    features = {"rna": set(), "atac": set()}
    for path in cache:
        with np.load(path, allow_pickle=False) as f:
            for mod in features:
                features[mod].update(f[f"{mod}_ids"].tolist())
    return {mod: pd.Index(sorted(ids)) for mod, ids in features.items()}


def normalized(signal, total, factor):
    return np.log1p(factor * signal / np.maximum(total, 1))
