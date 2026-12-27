import matplotlib
matplotlib.use("Agg")
from google.colab import drive

def audit_clinical_metadata():

    import zipfile
    import pandas as pd
    from pathlib import Path
    from google.colab import drive
    from IPython.display import display

    DRIVE = Path("/content/drive/MyDrive")
    ZIP = DRIVE / "Datasets/DLBCL-Morph/DLBCL-Morph.zip"

    if not ZIP.is_file():
        print("Original path unavailable. Searching Google Drive...")

        matches = [
            p for p in DRIVE.rglob("*.zip")
            if "dlbcl" in p.name.lower()
        ]

        if len(matches) != 1:
            print("Matching files:", matches)
            raise RuntimeError(
                "Dataset not uniquely located. Verify Drive account and file path."
            )

        ZIP = matches[0]

    print("Dataset located:", ZIP)
    print(f"Dataset size: {ZIP.stat().st_size / 1e9:.3f} GB")

    OUT = ZIP.parent / "Reproduction_Dataset_Audit"
    OUT.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(ZIP, "r") as z:

        files = [
            f for f in z.namelist()
            if f.lower().endswith(".csv")
            and any(k in f.lower() for k in
                    ["clinical", "survival", "followup"])
        ]

        print("\nClinical files:", files)

        if not files:
            print("Available CSV files:")
            print([f for f in z.namelist() if f.lower().endswith(".csv")])
            raise RuntimeError("Clinical metadata not identified.")

        for i, file in enumerate(files):

            with z.open(file) as f:
                df = pd.read_csv(f, sep=None, engine="python")

            df.columns = df.columns.str.strip().str.upper()

            print("\nFile:", file)
            print("Total records:", len(df))
            print("Columns:", df.columns.tolist())

            audit = pd.DataFrame({
                "Column": df.columns,
                "Available": df.notna().sum().values,
                "Missing": df.isna().sum().values,
                "Unique": df.nunique().values
            })

            display(audit)

            if {"OS", "FUS"}.issubset(df.columns):

                duration = pd.to_numeric(df["OS"], errors="coerce")
                valid = duration.notna() & duration.ge(0) & df["FUS"].notna()

                print("\nSURVIVAL LABELS FOUND")
                print("Complete survival records:", int(valid.sum()))

                print("\nSurvival duration statistics:")
                print(duration.describe())

                print("\nFollow-up status distribution:")
                print(df["FUS"].value_counts(dropna=False))

                df.loc[valid].to_csv(
                    OUT / f"Survival_Records_{i}.csv", index=False
                )

            df.to_csv(OUT / f"Clinical_Metadata_{i}.csv", index=False)
            audit.to_csv(OUT / f"Label_Audit_{i}.csv", index=False)

    print("\n" + "=" * 60)
    print("DATASET AUDIT COMPLETED")
    print("Results saved to:", OUT)

def audit_modalities():

    import zipfile
    import numpy as np
    import pandas as pd

    from pathlib import Path, PurePosixPath
    from collections import defaultdict, Counter
    from google.colab import drive
    from IPython.display import display
    from tqdm.auto import tqdm

    ROOT = Path("/content/drive/MyDrive/Datasets/DLBCL-Morph")
    ZIP = ROOT / "DLBCL-Morph.zip"
    OUT = ROOT / "Reproduction_Dataset_Audit/Modality_Audit"

    assert ZIP.is_file(), f"Dataset not found: {ZIP}"
    OUT.mkdir(parents=True, exist_ok=True)

    STAINS = ["HE", "CD10", "BCL6", "MUM1", "BCL2", "MYC"]

    def normalize_id(x):
        return str(x).strip().removesuffix(".0")

    images = defaultdict(Counter)
    masks = Counter()
    he_patches, mask_patches = set(), set()
    mask_examples = []

    with zipfile.ZipFile(ZIP) as z:

        names = z.namelist()

        clinical = next(
            n for n in names
            if n.lower().endswith("/clinical_data_cleaned.csv")
        )

        df = pd.read_csv(z.open(clinical), dtype=str)
        df.columns = df.columns.str.strip().str.upper()
        df["PATIENT_ID"] = df["PATIENT_ID"].map(normalize_id)

        assert df["PATIENT_ID"].is_unique, "Duplicate patient IDs found."

        print("Clinical patients:", len(df))

        for name in tqdm(names, desc="Auditing archive"):

            p = PurePosixPath(name)
            parts = p.parts
            folders = [x.lower() for x in parts]

            if "patches" in folders and p.suffix.lower() == ".png":
                i = folders.index("patches")

                if len(parts) == i + 4:
                    stain = parts[i + 1].upper().replace("&", "")
                    pid = normalize_id(parts[i + 2])

                    images[pid][stain] += 1

                    if stain == "HE":
                        he_patches.add((pid, p.stem))

            elif "cells" in folders and p.suffix.lower() == ".npy":
                i = folders.index("cells")

                if len(parts) == i + 4:
                    pid = normalize_id(parts[i + 1])
                    patch = parts[i + 2]

                    masks[pid] += 1
                    mask_patches.add((pid, patch))

                    if len(mask_examples) < 3:
                        mask_examples.append(name)

        morphology = [
            n for n in names
            if n.lower().endswith("cell_shapes.csv")
        ]

        print("\nMorphology feature files:", morphology)

        for file in morphology:
            sample = pd.read_csv(z.open(file), nrows=5)
            print("Morphological features:", sample.columns.tolist())
            sample.to_csv(OUT / "Morphology_Feature_Sample.csv", index=False)

        for name in mask_examples:
            with z.open(name) as f:
                arr = np.load(f, allow_pickle=False)
            print("Mask sample:", arr.shape, "Values:", np.unique(arr))

    for stain in STAINS:
        df[f"{stain}_Images"] = df["PATIENT_ID"].map(
            lambda p: images[p][stain]
        )
        df[f"{stain}_Available"] = df[f"{stain}_Images"].gt(0)

    df["Nuclei_Masks"] = df["PATIENT_ID"].map(masks).fillna(0).astype(int)

    matched = he_patches & mask_patches
    matched_counts = Counter(pid for pid, patch in matched)

    df["Matched_HE_Mask_Patches"] = (
        df["PATIENT_ID"].map(matched_counts).fillna(0).astype(int)
    )

    availability = [f"{s}_Available" for s in STAINS]

    df["Total_Image_Modalities"] = df[availability].sum(axis=1)

    df["Modality_Combination"] = df[availability].apply(
        lambda row: "+".join(
            s for s in STAINS if row[f"{s}_Available"]
        ) or "None",
        axis=1
    )

    df["OS"] = pd.to_numeric(df["OS"], errors="coerce")
    df["PFS"] = pd.to_numeric(df["PFS"], errors="coerce")
    df["EVENT"] = pd.to_numeric(df["FOLLOW-UP STATUS"], errors="coerce")
    df["AGE"] = pd.to_numeric(df["AGE"], errors="coerce")

    df["Valid_Survival"] = (
        np.isfinite(df["OS"]) &
        df["OS"].ge(0) &
        df["EVENT"].isin([0, 1])
    )

    df["Age_Group"] = np.select(
        [df["AGE"].lt(60), df["AGE"].ge(60)],
        ["Below_60", "60_and_Above"],
        default="Unknown"
    )

    df["Eligible"] = (
        df["Valid_Survival"] &
        df["Total_Image_Modalities"].gt(0)
    )

    eligible = df[df["Eligible"]].copy()

    summary = []

    for stain in STAINS:
        sub = eligible[eligible[f"{stain}_Available"]]

        summary.append({
            "Modality": stain,
            "Patients": len(sub),
            "Images": sub[f"{stain}_Images"].sum(),
            "Deaths": sub["EVENT"].eq(1).sum(),
            "Censored": sub["EVENT"].eq(0).sum(),
            "Age_Below_60": sub["AGE"].lt(60).sum(),
            "Age_60_Plus": sub["AGE"].ge(60).sum()
        })

    summary = pd.DataFrame(summary)

    distribution = df["Total_Image_Modalities"].value_counts().sort_index()

    combinations = df["Modality_Combination"].value_counts()

    fairness = pd.crosstab(eligible["Age_Group"], eligible["EVENT"])

    survival_stats = eligible[["OS", "PFS"]].describe()

    print("\n" + "=" * 65)
    print("MODALITY-SPECIFIC TRAINING AVAILABILITY")
    display(summary)

    print("\nNUMBER OF IMAGE MODALITIES PER PATIENT")
    display(distribution.to_frame("Patients"))

    print("\nNATURAL MODALITY COMBINATIONS")
    display(combinations.to_frame("Patients"))

    print("\nAGE × SURVIVAL EVENT DISTRIBUTION")
    display(fairness)

    print("\nSURVIVAL DURATION STATISTICS")
    display(survival_stats)

    print("\nMORPHOLOGY VERIFICATION")
    print("Total nucleus masks:", sum(masks.values()))
    print("Patients with masks:", len(masks))
    print("H&E image patches:", len(he_patches))
    print("Patches with nucleus masks:", len(mask_patches))
    print("Matched H&E-mask patches:", len(matched))
    print("Unmatched mask patches:", len(mask_patches - he_patches))

    print("\nFINAL COHORT")
    print("Clinical patients:", len(df))
    print("Valid survival records:", df["Valid_Survival"].sum())
    print("Eligible imaging-survival patients:", len(eligible))
    print("Patients with >=2 modalities:",
          eligible["Total_Image_Modalities"].ge(2).sum())
    print("Patients with all six modalities:",
          eligible["Total_Image_Modalities"].eq(6).sum())
    print("Patients with matched morphology masks:",
          eligible["Matched_HE_Mask_Patches"].gt(0).sum())

    print("Detected stains:", sorted({
        stain for counts in images.values() for stain in counts
    }))

    print("Image patient IDs absent from clinical metadata:",
          len(set(images) - set(df["PATIENT_ID"])))

    df.to_csv(OUT / "Complete_Patient_Manifest.csv", index=False)
    eligible.to_csv(OUT / "Eligible_Patient_Manifest.csv", index=False)
    summary.to_csv(OUT / "Modality_Summary.csv", index=False)
    distribution.to_csv(OUT / "Modality_Distribution.csv")
    combinations.to_csv(OUT / "Modality_Combinations.csv")
    fairness.to_csv(OUT / "Age_Event_Distribution.csv")
    survival_stats.to_csv(OUT / "Survival_Statistics.csv")

    print("\n" + "=" * 65)
    print("COMPLETE DATASET AUDIT SUCCESSFUL")
    print("Reports saved to:", OUT)

def visualize_reserved_patients():

    import zipfile
    import random
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    from PIL import Image
    from pathlib import Path
    from collections import defaultdict
    from google.colab import drive
    from tqdm.auto import tqdm

    ROOT = Path("/content/drive/MyDrive/Datasets/DLBCL-Morph")
    ZIP = ROOT / "DLBCL-Morph.zip"
    OUT = ROOT / "Reproduction_Dataset_Visualization"
    OUT.mkdir(parents=True, exist_ok=True)

    random.seed(42)

    STAINS = ["HE", "CD10", "BCL6", "MUM1", "BCL2", "MYC"]

    df = pd.read_csv(
        ROOT / "Reproduction_Dataset_Audit/Modality_Audit/Eligible_Patient_Manifest.csv",
        dtype={"PATIENT_ID": str}
    )

    selected = df[df["Total_Image_Modalities"] == 6].sample(
        n=3, random_state=42
    )

    patients = selected["PATIENT_ID"].tolist()
    metadata = selected.set_index("PATIENT_ID")

    images = defaultdict(list)
    records = []

    with zipfile.ZipFile(ZIP, "r") as z:

        names = z.namelist()

        for name in tqdm(names, desc="Locating pathology images"):

            parts = name.split("/")

            if len(parts) >= 5 and parts[-1].lower().endswith(".png"):
                folder, stain, pid = parts[-4:-1]
                stain = stain.upper().replace("&", "")

                if folder.lower() == "patches":
                    if pid in patients and stain in STAINS:
                        images[(pid, stain)].append(name)

        def load_image(path):
            with z.open(path) as f:
                return np.array(Image.open(f).convert("RGB"))

        fig, axes = plt.subplots(3, 6, figsize=(19, 11))

        he_examples = []

        for i, pid in enumerate(patients):

            row = metadata.loc[pid]

            event = "Deceased" if row["EVENT"] == 1 else "Censored"

            for j, stain in enumerate(STAINS):

                ax = axes[i, j]
                ax.axis("off")

                paths = images[(pid, stain)]

                if not paths:
                    ax.set_title("Unavailable")
                    continue

                path = random.choice(paths)
                img = load_image(path)

                label = row.get(f"{stain} IHC", np.nan)
                stain_name = "H&E" if stain == "HE" else stain

                ax.imshow(img)
                ax.set_title(
                    stain_name if stain == "HE"
                    else f"{stain_name} | IHC: {label}",
                    fontsize=11, fontweight="bold"
                )

                if j == 0:
                    ax.text(
                        -0.08, 0.5,
                        f"Patient: {pid}\n"
                        f"Age: {row['AGE']:.0f}\n"
                        f"OS: {row['OS']:.2f} years\n"
                        f"{event}",
                        transform=ax.transAxes,
                        ha="right", va="center", fontsize=10
                    )

                    he_examples.append((pid, Path(path).stem, path))

                records.append({
                    "Patient_ID": pid,
                    "Modality": stain,
                    "Image_Path": path,
                    "IHC_Label": label,
                    "Age": row["AGE"],
                    "OS_Years": row["OS"],
                    "Event": row["EVENT"]
                })

        plt.tight_layout()
        plt.savefig(
            OUT / "Multi_Stain_Visualization.png",
            dpi=600, bbox_inches="tight", facecolor="white"
        )
        plt.show()

        targets = {(pid, patch) for pid, patch, _ in he_examples}
        nucleus_masks = defaultdict(list)

        for name in tqdm(names, desc="Locating nucleus masks"):

            parts = name.split("/")

            if len(parts) >= 5 and name.lower().endswith(".npy"):
                folder, pid, patch = parts[-4:-1]

                if folder.lower() == "cells" and (pid, patch) in targets:
                    nucleus_masks[(pid, patch)].append(name)

        fig, axes = plt.subplots(len(he_examples), 4,
                                 figsize=(12, 9), squeeze=False)

        for i, (pid, patch, path) in enumerate(he_examples):

            axes[i, 0].imshow(load_image(path))
            axes[i, 0].set_title(f"H&E | Patient {pid}")
            axes[i, 0].axis("off")

            masks = nucleus_masks[(pid, patch)]

            for j in range(3):

                ax = axes[i, j + 1]
                ax.axis("off")

                if j < len(masks):

                    with z.open(masks[j]) as f:
                        mask = np.load(f, allow_pickle=False)

                    ax.imshow(mask, cmap="gray", interpolation="nearest")
                    ax.set_title(
                        f"Nucleus {j+1}\n"
                        f"{mask.shape[0]} × {mask.shape[1]}"
                    )
                else:
                    ax.set_title("Mask unavailable")

        plt.tight_layout()
        plt.savefig(
            OUT / "Morphology_Mask_Visualization.png",
            dpi=600, bbox_inches="tight", facecolor="white"
        )
        plt.show()

    pd.DataFrame(records).to_csv(
        OUT / "Visualized_Image_Labels.csv", index=False
    )

    print("\n" + "=" * 60)
    print("DATASET VISUALIZATION COMPLETED")
    print("Patients visualized:", len(patients))
    print("Images visualized:", len(records))
    print("Results saved to:", OUT)

def split_and_preprocess():

    import io
    import json
    import zipfile
    import pandas as pd

    from PIL import Image
    from pathlib import Path
    from collections import Counter
    from sklearn.model_selection import train_test_split
    from google.colab import drive
    from IPython.display import display
    from tqdm.auto import tqdm

    ROOT = Path("/content/drive/MyDrive/Datasets/DLBCL-Morph")
    ZIP = ROOT / "DLBCL-Morph.zip"
    OUT = ROOT / "Reproduction_Preprocessed_Dataset"
    OUT.mkdir(parents=True, exist_ok=True)

    SEED = 42
    STAINS = ["HE", "CD10", "BCL6", "MUM1", "BCL2", "MYC"]

    assert ZIP.is_file(), "Dataset ZIP not found."

    df = pd.read_csv(
        ROOT / "Reproduction_Dataset_Audit/Modality_Audit/Eligible_Patient_Manifest.csv",
        dtype={"PATIENT_ID": str}
    )

    assert df["PATIENT_ID"].is_unique
    assert len(df) == 195

    df["Stratum"] = df["Age_Group"] + "_" + df["EVENT"].astype(str)

    visualized = pd.read_csv(
        ROOT / "Reproduction_Dataset_Visualization/Visualized_Image_Labels.csv",
        dtype={"Patient_ID": str}
    )

    reserved = df[df["PATIENT_ID"].isin(visualized["Patient_ID"])]
    remaining = df[~df["PATIENT_ID"].isin(reserved["PATIENT_ID"])]

    train, temp = train_test_split(
        remaining, test_size=58,
        stratify=remaining["Stratum"], random_state=SEED
    )

    val, test = train_test_split(
        temp, test_size=29,
        stratify=temp["Stratum"], random_state=SEED
    )

    train = pd.concat([train, reserved], ignore_index=True)

    splits = pd.concat([
        train.assign(Split="Train"),
        val.assign(Split="Validation"),
        test.assign(Split="Test")
    ], ignore_index=True)

    assert splits["PATIENT_ID"].is_unique
    assert len(splits) == len(df)

    splits.to_csv(OUT / "Patient_Splits.csv", index=False)

    metadata = splits.set_index("PATIENT_ID").to_dict("index")

    print("\nPATIENT-LEVEL SPLITS")
    display(pd.crosstab(splits["Split"], splits["Stratum"]))

    print("\nMODALITY AVAILABILITY PER SPLIT")
    display(
        splits.groupby("Split")[
            [f"{s}_Available" for s in STAINS]
        ].sum()
    )

    image_index = []
    mask_counts = Counter()
    mask_prefix = {}

    with zipfile.ZipFile(ZIP, "r") as source:

        for name in tqdm(source.namelist(), desc="Indexing dataset"):

            parts = name.split("/")

            if len(parts) != 5:
                continue

            if parts[1].lower() == "patches" and name.lower().endswith(".png"):

                stain = parts[2].upper().replace("&", "")
                pid = parts[3]

                if pid in metadata and stain in STAINS:
                    image_index.append((name, pid, stain))

            elif parts[1].lower() == "cells" and name.lower().endswith(".npy"):

                pid, patch = parts[2], parts[3]

                mask_counts[(pid, patch)] += 1
                mask_prefix[(pid, patch)] = "/".join(parts[:-1]) + "/"

        records = []

        for split in ["Train", "Validation", "Test"]:

            selected = [
                item for item in image_index
                if metadata[item[1]]["Split"] == split
            ]

            output_zip = OUT / f"{split}_Images.zip"
            temporary = OUT / f"{split}_Images.tmp"

            with zipfile.ZipFile(
                temporary, "w",
                compression=zipfile.ZIP_STORED,
                allowZip64=True
            ) as target:

                for name, pid, stain in tqdm(
                    selected, desc=f"Preprocessing {split}"
                ):

                    raw = source.read(name)

                    with Image.open(io.BytesIO(raw)) as img:

                        img.load()
                        width, height = img.size

                        if img.mode != "RGB":
                            buffer = io.BytesIO()
                            img.convert("RGB").save(buffer, format="PNG")
                            raw = buffer.getvalue()

                    target.writestr(name, raw)

                    patch = Path(name).stem
                    key = (pid, patch)
                    row = metadata[pid]

                    records.append({
                        "Patient_ID": pid,
                        "Split": split,
                        "Modality": stain,
                        "Image_Archive": output_zip.name,
                        "Image_Path": name,
                        "Width": width,
                        "Height": height,
                        "Age": row["AGE"],
                        "Age_Group": row["Age_Group"],
                        "OS": row["OS"],
                        "Event": row["EVENT"],
                        "Mask_Count": mask_counts[key] if stain == "HE" else 0,
                        "Original_Mask_Prefix": (
                            mask_prefix.get(key, "") if stain == "HE" else ""
                        )
                    })

            temporary.replace(output_zip)

    manifest = pd.DataFrame(records)

    assert len(manifest) == len(image_index)

    manifest.to_csv(OUT / "Image_Manifest.csv", index=False)

    segmentation = manifest[
        (manifest["Modality"] == "HE") &
        (manifest["Mask_Count"] > 0)
    ]

    segmentation.to_csv(
        OUT / "Segmentation_Manifest.csv", index=False
    )

    summary = pd.crosstab(manifest["Modality"], manifest["Split"])
    summary.to_csv(OUT / "Image_Split_Summary.csv")

    config = {
        "seed": SEED,
        "color_mode": "RGB",
        "resize": False,
        "augmentation": False,
        "stain_normalization": False,
        "pixel_scaling_during_training": "divide_by_255",
        "masks_modified": False,
        "original_mask_archive": str(ZIP),
        "synthetic_missing_modalities": False
    }

    with open(OUT / "Preprocessing_Config.json", "w") as f:
        json.dump(config, f, indent=4)

    print("\nIMAGE DISTRIBUTION")
    display(summary)

    print("\nSEGMENTATION PATCH DISTRIBUTION")
    display(segmentation["Split"].value_counts())

    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 60)
    print("Total patients:", len(splits))
    print("Total processed images:", len(manifest))
    print("Segmentation-ready indexed patches:", len(segmentation))
    print("Patient overlap: 0")
    print("Ground-truth masks modified: No")
    print("Artificial missing modalities: No")
    print("Results saved to:", OUT)

def visualize_preprocessing():

    import io
    import zipfile
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    from PIL import Image
    from pathlib import Path
    from contextlib import ExitStack
    from google.colab import drive

    ROOT = Path("/content/drive/MyDrive/Datasets/DLBCL-Morph")
    PRE = ROOT / "Reproduction_Preprocessed_Dataset"
    OUT = PRE / "Visualization"
    OUT.mkdir(parents=True, exist_ok=True)

    STAINS = ["HE", "CD10", "BCL6", "MUM1", "BCL2", "MYC"]
    SPLITS = ["Train", "Validation", "Test"]
    COLORS = ["#547AA5", "#65A89A", "#D9A05B"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False
    })

    manifest = pd.read_csv(
        PRE / "Image_Manifest.csv",
        dtype={"Patient_ID": str}
    )

    patients = pd.read_csv(
        PRE / "Patient_Splits.csv",
        dtype={"PATIENT_ID": str}
    )

    def save_figure(fig, name):
        fig.tight_layout()
        fig.savefig(
            OUT / name, dpi=600,
            bbox_inches="tight", facecolor="white"
        )
        plt.show()
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for ax, data, title in [
        (axes[0], patients, "Patient-Level Distribution"),
        (axes[1], manifest, "Image-Level Distribution")
    ]:
        counts = data["Split"].value_counts().reindex(SPLITS)
        bars = ax.bar(SPLITS, counts, color=COLORS, width=0.6)

        ax.bar_label(
            bars,
            labels=[
                f"{n:,}\n({n/counts.sum():.2%})" for n in counts
            ],
            padding=5
        )

        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Number of samples")
        ax.set_ylim(0, counts.max() * 1.25)
        ax.grid(axis="y", alpha=0.15)

    save_figure(fig, "01_Dataset_Split_Distribution.png")

    summary = pd.crosstab(
        manifest["Modality"], manifest["Split"]
    ).reindex(index=STAINS, columns=SPLITS)

    summary.index = ["H&E", "CD10", "BCL6", "MUM1", "BCL2", "MYC"]

    ax = summary.plot(
        kind="bar", figsize=(12, 5),
        color=COLORS, width=0.75
    )

    ax.set_xlabel("Staining modality")
    ax.set_ylabel("Number of images")
    ax.set_title("Modality-Wise Dataset Distribution")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.15)

    for container in ax.containers:
        ax.bar_label(container, fontsize=8, padding=3)

    ax.set_ylim(0, summary.to_numpy().max() * 1.2)

    save_figure(ax.figure, "02_Modality_Split_Distribution.png")

    with ExitStack() as stack:

        original = stack.enter_context(
            zipfile.ZipFile(ROOT / "DLBCL-Morph.zip")
        )

        archives = {
            s: stack.enter_context(
                zipfile.ZipFile(PRE / f"{s}_Images.zip")
            )
            for s in SPLITS
        }

        def read_image(archive, path):
            with Image.open(io.BytesIO(archive.read(path))) as im:
                return np.array(im.convert("RGB"))

        fig, axes = plt.subplots(3, 6, figsize=(16, 8))

        for i, split in enumerate(SPLITS):
            for j, stain in enumerate(STAINS):

                row = manifest[
                    (manifest["Split"] == split) &
                    (manifest["Modality"] == stain)
                ].sample(1, random_state=42).iloc[0]

                img = read_image(
                    archives[split], row["Image_Path"]
                )

                ax = axes[i, j]
                ax.imshow(img)
                ax.axis("off")

                if i == 0:
                    ax.set_title(
                        "H&E" if stain == "HE" else stain,
                        fontweight="bold"
                    )

                if j == 0:
                    ax.text(
                        -0.12, 0.5, split,
                        transform=ax.transAxes,
                        rotation=90, va="center",
                        ha="center", fontweight="bold"
                    )

        save_figure(fig, "03_Split_Image_Visualization.png")

        fig, axes = plt.subplots(2, 6, figsize=(16, 6))
        verification = []

        for j, stain in enumerate(STAINS):

            row = manifest[
                (manifest["Split"] == "Train") &
                (manifest["Modality"] == stain)
            ].sample(1, random_state=42).iloc[0]

            path = row["Image_Path"]

            before = read_image(original, path)
            after = read_image(archives["Train"], path)

            assert before.shape == after.shape, \
                "Image dimensions changed."

            difference = np.abs(
                before.astype(np.float32) -
                after.astype(np.float32)
            )

            verification.append({
                "Modality": stain,
                "Patient_ID": row["Patient_ID"],
                "Image_Path": path,
                "Original_Shape": str(before.shape),
                "Processed_Shape": str(after.shape),
                "Mean_Absolute_Difference": difference.mean(),
                "Maximum_Difference": difference.max(),
                "Pixel_Identical": np.array_equal(before, after)
            })

            for i, img in enumerate([before, after]):
                axes[i, j].imshow(img)
                axes[i, j].axis("off")

            axes[0, j].set_title(
                "H&E" if stain == "HE" else stain,
                fontweight="bold"
            )

        for i, label in enumerate([
            "Before Preprocessing",
            "After Preprocessing"
        ]):
            axes[i, 0].text(
                -0.12, 0.5, label,
                transform=axes[i, 0].transAxes,
                rotation=90, va="center",
                ha="center", fontweight="bold"
            )

        save_figure(fig, "04_Before_After_Preprocessing.png")

    report = pd.DataFrame(verification)
    report.to_csv(
        OUT / "Pixel_Preservation_Verification.csv", index=False
    )

    print("\nPIXEL PRESERVATION VERIFICATION")
    print(report.drop(columns=["Image_Path"]).to_string(index=False))

    print("\n" + "=" * 60)
    print("VISUALIZATION COMPLETED SUCCESSFULLY")
    print("Patients:", len(patients))
    print("Images:", len(manifest))
    print("Sampled images pixel-identical:",
          report["Pixel_Identical"].all())
    print("Results saved to:", OUT)

def verify_dataset():

    import io
    import json
    import zipfile
    import numpy as np
    import pandas as pd

    from PIL import Image
    from pathlib import Path
    from collections import Counter
    from google.colab import drive
    from tqdm.auto import tqdm

    ROOT = Path("/content/drive/MyDrive/Datasets/DLBCL-Morph")
    PRE = ROOT / "Reproduction_Preprocessed_Dataset"
    VIS = PRE / "Visualization"
    ZIP = ROOT / "DLBCL-Morph.zip"

    SPLITS = ["Train", "Validation", "Test"]
    FULL_CRC_CHECK = False

    required = [
        ZIP,
        PRE / "Train_Images.zip",
        PRE / "Validation_Images.zip",
        PRE / "Test_Images.zip",
        PRE / "Patient_Splits.csv",
        PRE / "Image_Manifest.csv",
        PRE / "Segmentation_Manifest.csv",
        PRE / "Image_Split_Summary.csv",
        PRE / "Preprocessing_Config.json",
        VIS / "01_Dataset_Split_Distribution.png",
        VIS / "02_Modality_Split_Distribution.png",
        VIS / "03_Split_Image_Visualization.png",
        VIS / "04_Before_After_Preprocessing.png",
        VIS / "Pixel_Preservation_Verification.csv"
    ]

    print("\nSAVED FILE VERIFICATION")

    for path in required:
        assert path.is_file(), f"Missing file: {path}"
        assert path.stat().st_size > 0, f"Empty file: {path}"
        print(f"[OK] {path.name:<42} "
              f"{path.stat().st_size / 1024**2:,.2f} MB")

    patients = pd.read_csv(
        PRE / "Patient_Splits.csv", dtype={"PATIENT_ID": str}
    )

    images = pd.read_csv(
        PRE / "Image_Manifest.csv", dtype={"Patient_ID": str}
    )

    seg = pd.read_csv(
        PRE / "Segmentation_Manifest.csv", dtype={"Patient_ID": str}
    )

    assert len(patients) == 195
    assert len(images) == 152194
    assert len(seg) == 29960
    assert patients["PATIENT_ID"].is_unique
    assert images["Image_Path"].is_unique

    mapping = patients.set_index("PATIENT_ID")["Split"]

    for df in [images, seg]:
        assert df["Patient_ID"].map(mapping).eq(df["Split"]).all()

    assert set(seg["Image_Path"]).issubset(images["Image_Path"])

    groups = {
        s: set(patients.loc[patients["Split"] == s, "PATIENT_ID"])
        for s in SPLITS
    }

    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            assert not groups[a].intersection(groups[b])

    print("\n[OK] Zero patient-level overlap")

    assert np.isfinite(patients["OS"]).all()
    assert patients["OS"].ge(0).all()
    assert patients["EVENT"].isin([0, 1]).all()
    assert np.isfinite(patients["AGE"]).all()

    print("[OK] Survival duration, event and age labels")

    archive_report = []

    for split in tqdm(SPLITS, desc="Verifying image archives"):

        path = PRE / f"{split}_Images.zip"
        subset = images[images["Split"] == split]

        with zipfile.ZipFile(path) as z:

            entries = [n for n in z.namelist() if not n.endswith("/")]

            assert len(entries) == len(subset)
            assert set(entries) == set(subset["Image_Path"])

            for stain, group in subset.groupby("Modality"):

                sample = group.sample(
                    min(3, len(group)), random_state=42
                )

                for _, row in sample.iterrows():

                    with Image.open(io.BytesIO(
                        z.read(row["Image_Path"])
                    )) as img:

                        img.load()
                        assert img.mode == "RGB"
                        assert img.size == (row["Width"], row["Height"])

            if FULL_CRC_CHECK:
                assert z.testzip() is None, f"Corrupted ZIP: {path}"

        archive_report.append({
            "Split": split,
            "Patients": len(groups[split]),
            "Images": len(subset),
            "Segmentation_Patches": int(seg["Split"].eq(split).sum()),
            "Archive_Verified": True
        })

        print(f"[OK] {split}: {len(subset):,} images")

    with zipfile.ZipFile(ZIP) as original:

        mask_counts = Counter(
            n.rsplit("/", 1)[0] + "/"
            for n in original.namelist()
            if "/cells/" in n.lower() and n.lower().endswith(".npy")
        )

        actual = seg["Original_Mask_Prefix"].map(mask_counts)

        assert actual.eq(seg["Mask_Count"]).all()
        assert actual.gt(0).all()

        if FULL_CRC_CHECK:
            assert original.testzip() is None

    print("[OK] All 29,960 segmentation patch references verified")
    print("[OK] Original nucleus masks accessible in source archive")

    config = json.loads(
        (PRE / "Preprocessing_Config.json").read_text()
    )

    assert config["masks_modified"] is False
    assert config["synthetic_missing_modalities"] is False
    assert config["resize"] is False

    pixels = pd.read_csv(VIS / "Pixel_Preservation_Verification.csv")
    assert pixels["Pixel_Identical"].eq(True).all()

    print("[OK] Original image geometry preserved")
    print("[OK] Sampled RGB pixels preserved")
    print("[OK] No artificial missing modalities")

    report = pd.DataFrame(archive_report)
    report.to_csv(PRE / "Training_Readiness_Report.csv", index=False)

    status = {
        "status": "PASSED",
        "patients": len(patients),
        "images": len(images),
        "segmentation_patches": len(seg),
        "patient_overlap": 0,
        "survival_labels_verified": True,
        "age_labels_verified": True,
        "mask_references_verified": True,
        "sampled_image_readability_verified": True,
        "full_archive_crc_verified": FULL_CRC_CHECK,
        "mask_spatial_alignment_verified": False
    }

    with open(PRE / "Training_Readiness_Status.json", "w") as f:
        json.dump(status, f, indent=4)

    print("\nFINAL DATASET SUMMARY")
    print(report.to_string(index=False))

    print("\n" + "=" * 65)
    print("ALL STORAGE VERIFICATION CHECKS PASSED")
    print("DATASET AND MANIFESTS SAVED IN GOOGLE DRIVE")
    print("SAFE TO SWITCH TO GPU RUNTIME")
    print("=" * 65)
    print("Reports saved to:", PRE)

def prepare_morphology_and_segmentation():
    import io
    import json
    import zipfile
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from pathlib import Path
    from PIL import Image, ImageChops
    from sklearn.model_selection import GroupShuffleSplit
    from tqdm.auto import tqdm

    ROOT = Path("/content/drive/MyDrive/Datasets/DLBCL-Morph")
    PRE = ROOT / "Reproduction_Preprocessed_Dataset"
    OUT = ROOT / "Reproduction_Stage1_Swin_Morphology"
    OUT.mkdir(parents=True, exist_ok=True)
    SEED = 42
    FEATURES = ["ellip_area", "shortAxis", "longAxis", "convexity", "elogation"]
    df = pd.read_csv(PRE / "Image_Manifest.csv", dtype={"Patient_ID": str})
    df = df[df["Split"].isin(["Train", "Validation"])].copy()
    df["Patch_ID"] = df["Image_Path"].map(lambda p: Path(p).stem)
    assert not set(df[df.Split == "Train"].Patient_ID) & set(df[df.Split == "Validation"].Patient_ID)

    with zipfile.ZipFile(ROOT / "DLBCL-Morph.zip") as z:

        name = next(
            n for n in z.namelist()
            if n.lower().endswith("/cells/cell_shapes.csv")
        )

        morphology = pd.read_csv(
            z.open(name),
            usecols=["patient_id", "patch_id"] + FEATURES,
            dtype={"patient_id": str, "patch_id": str}
        )

    for c in ["patient_id", "patch_id"]:
        morphology[c] = morphology[c].str.strip().str.replace(
            r"\.0$", "", regex=True
        )

    morphology = morphology.replace([np.inf, -np.inf], np.nan)

    morphology = (
        morphology.groupby(["patient_id", "patch_id"])[FEATURES]
        .mean().reset_index()
        .rename(columns={
            "patient_id": "Patient_ID",
            "patch_id": "Patch_ID"
        })
    )

    df = df.merge(
        morphology, on=["Patient_ID", "Patch_ID"],
        how="left", validate="many_to_one"
    )

    del morphology

    df["Log_Nucleus_Count"] = np.log1p(df["Mask_Count"])
    TARGETS = FEATURES + ["Log_Nucleus_Count"]

    df["Morphology_Valid"] = (
        df["Modality"].eq("HE") &
        df["Mask_Count"].gt(0) &
        df[TARGETS].notna().all(axis=1)
    )

    valid_train = df[
        df["Split"].eq("Train") & df["Morphology_Valid"]
    ]

    assert len(valid_train) > 0, "Morphology alignment failed."

    mean = valid_train[TARGETS].mean()
    std = valid_train[TARGETS].std().replace(0, 1).fillna(1)

    df[TARGETS] = ((df[TARGETS] - mean) / std).fillna(0)

    pd.DataFrame({
        "Mean": mean, "Std": std
    }).to_csv(OUT / "Morphology_Normalization.csv")

    df.to_csv(OUT / "Stage1_Training_Manifest.csv", index=False)

    print("\nMorphology-supervised patches:")
    print(df.groupby("Split")["Morphology_Valid"].sum())

    SEG_FILE = OUT / "MoNuSeg_Training.parquet"
    SEG_CACHE = OUT / "MoNuSeg_Aligned_Tiles.npz"

    if not SEG_CACHE.exists():

        if not SEG_FILE.is_file():
            raise FileNotFoundError(f"Missing {SEG_FILE}; run 01_dataset_download.py first.")

        X, Y, G = [], [], []

        parquet = pq.ParquetFile(SEG_FILE)

        for batch in tqdm(
            parquet.iter_batches(batch_size=1),
            total=parquet.metadata.num_rows,
            desc="Preparing aligned segmentation tiles"
        ):

            row = batch.to_pylist()[0]

            image = Image.open(
                io.BytesIO(row["image"]["bytes"])
            ).convert("RGB")

            union = Image.new("1", image.size)

            instances = row["instances"]

            if isinstance(instances, dict):
                instances = [
                    {"bytes": b} for b in instances["bytes"]
                ]

            for instance in instances:

                mask = Image.open(
                    io.BytesIO(instance["bytes"])
                ).convert("1")

                assert mask.size == image.size

                union = ImageChops.logical_or(union, mask)

            image = np.asarray(image)
            mask = np.asarray(union, dtype=np.uint8)

            h, w = mask.shape

            for y in range(0, h - 223, 224):
                for x in range(0, w - 223, 224):

                    X.append(image[y:y+224, x:x+224].copy())
                    Y.append(mask[y:y+224, x:x+224].copy())
                    G.append(str(row["patient"])[:12])

        np.savez_compressed(
            SEG_CACHE,
            images=np.asarray(X),
            masks=np.asarray(Y),
            groups=np.asarray(G)
        )

    seg_data = np.load(SEG_CACHE)

    seg_x = seg_data["images"]
    seg_y = seg_data["masks"]
    seg_groups = seg_data["groups"]

    seg_train, seg_val = next(
        GroupShuffleSplit(
            n_splits=1, test_size=0.20, random_state=SEED
        ).split(seg_x, groups=seg_groups)
    )

    assert not set(seg_groups[seg_train]) & set(seg_groups[seg_val])

    pd.DataFrame({
        "Tile_Index": np.arange(len(seg_x)),
        "Patient_Group": seg_groups,
        "Split": np.where(
            np.isin(np.arange(len(seg_x)), seg_train),
            "Train", "Validation"
        )
    }).to_csv(OUT / "Segmentation_Splits.csv", index=False)

def main():
    drive.mount("/content/drive")
    audit_clinical_metadata()
    audit_modalities()
    visualize_reserved_patients()
    split_and_preprocess()
    visualize_preprocessing()
    verify_dataset()
    prepare_morphology_and_segmentation()

if __name__ == "__main__":
    main()
