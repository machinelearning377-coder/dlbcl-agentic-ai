import matplotlib
matplotlib.use("Agg")
from google.colab import drive

def evaluate_and_explain():

    import io, sys, json, math, gc, hashlib, zipfile, shutil
    import subprocess, importlib.util
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    from pathlib import Path
    from PIL import Image
    from google.colab import drive
    from tqdm.auto import tqdm

    ROOT = Path("/content/drive/MyDrive/Datasets/DLBCL-Morph")
    PRE = ROOT / "Reproduction_Preprocessed_Dataset"
    BENCH = ROOT / "Reproduction_Ten_Model_Three_Stage_Benchmark"

    EXP = BENCH / "01_Swin_Tiny"

    S1 = EXP / "Stage1"
    S2 = EXP / "Stage2"
    S3 = EXP / "Stage3"

    OUT = EXP / "Leakage_Free_Final_Test"

    F1 = OUT / "Stage1_Results"
    F2 = OUT / "Stage2_Results"
    F3 = OUT / "Stage3_Results"
    XAI = OUT / "GradCAM_Explainable_AI"

    CACHE = Path("/content/DLBCL_Reproduction_Final_Test_Cache")

    for folder in [OUT, F1, F2, F3, XAI, CACHE]:
        folder.mkdir(parents=True, exist_ok=True)

    if importlib.util.find_spec("timm") is None:

        subprocess.check_call([
            sys.executable, "-m", "pip",
            "install", "-q", "timm==1.0.32"
        ])

    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from timm.data import resolve_model_data_config
    from torch.nn.utils import parametrize
    from torch.utils.data import Dataset, DataLoader

    from sklearn.metrics import (
        accuracy_score, f1_score,
        precision_recall_fscore_support,
        confusion_matrix, roc_curve, auc,
        roc_auc_score, precision_recall_curve,
        average_precision_score
    )

    assert torch.cuda.is_available(), "Enable GPU runtime."

    DEVICE = torch.device("cuda")

    AMP = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )

    MODEL_ID = "swin_tiny_patch4_window7_224.ms_in1k"

    STAINS = ["HE", "CD10", "BCL6", "MUM1", "BCL2", "MYC"]
    NAMES = ["H&E", "CD10", "BCL6", "MUM1", "BCL2", "MYC"]

    COLORS = [
        "#4477AA", "#66AA88", "#CC6677",
        "#AA4499", "#DD9944", "#44AABB"
    ]

    TARGETS = [
        "ellip_area", "shortAxis", "longAxis",
        "convexity", "elogation", "Log_Nucleus_Count"
    ]

    DPI = 1000
    BOOTSTRAPS = 2000
    BATCH = 32

    CAM_PER_STAIN = 3

    cfg = json.loads(
        (BENCH / "Benchmark_Configuration.json").read_text()
    )

    assert cfg["models"]["01_Swin_Tiny"] == MODEL_ID

    SEED = cfg["seed"]
    PATCHES = cfg["validation_patches_per_bag"]
    CONFIDENCE = cfg["confidence_threshold"]
    MARGIN = cfg["margin_threshold"]
    INITIAL = cfg["initial_routing_patches"]
    MAX_ROUTE = cfg["maximum_routing_patches"]
    RANK = cfg["rank"]
    ALPHA = cfg["alpha"]
    EMBED = cfg["embedding_dimension"]
    HIDDEN = cfg["hidden_dimension"]

    assert PATCHES == 16
    assert EMBED == 256
    assert HIDDEN == 32

    rng = np.random.default_rng(SEED)

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("timm:", timm.__version__)
    print("Backbone:", MODEL_ID)

    assert timm.__version__ == cfg["timm_version"], (
        "Use the same timm version as the benchmark."
    )

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white"
    })

    generated_figures = []

    def save(fig, folder, name):

        path = folder / name

        fig.tight_layout()

        fig.savefig(
            path, dpi=DPI,
            bbox_inches="tight",
            facecolor="white"
        )

        generated_figures.append(str(path))

        plt.show()
        plt.close(fig)

    def read_csv(path, patient_column="Patient_ID"):

        return pd.read_csv(
            path,
            dtype={patient_column: str},
            low_memory=False
        )

    def checkpoint(path):

        return torch.load(
            path, map_location="cpu",
            weights_only=False
        )

    def clear_memory():

        gc.collect()
        torch.cuda.empty_cache()

    all_meta = read_csv(
        PRE / "Patient_Splits.csv", "PATIENT_ID"
    )

    all_manifest = read_csv(
        PRE / "Image_Manifest.csv"
    )

    train_ids = set(all_meta.loc[
        all_meta.Split == "Train", "PATIENT_ID"
    ])

    val_ids = set(all_meta.loc[
        all_meta.Split == "Validation", "PATIENT_ID"
    ])

    test_ids = set(all_meta.loc[
        all_meta.Split == "Test", "PATIENT_ID"
    ])

    assert len(train_ids) == 137
    assert len(val_ids) == 29
    assert len(test_ids) == 29

    assert not train_ids & val_ids
    assert not train_ids & test_ids
    assert not val_ids & test_ids

    meta = all_meta[
        all_meta.Split == "Test"
    ].reset_index(drop=True)

    manifest = all_manifest[
        all_manifest.Split == "Test"
    ].reset_index(drop=True)

    assert len(manifest) == 22689
    assert meta.PATIENT_ID.is_unique
    assert manifest.Image_Path.is_unique
    assert set(manifest.Patient_ID) == test_ids

    assert meta.EVENT.isin([0, 1]).all()
    assert meta.OS.gt(0).all()
    assert np.isfinite(meta[["OS", "AGE"]]).all().all()

    train_pred = read_csv(
        S3 / "Training_Survival_Predictions.csv"
    )

    val_pred = read_csv(
        S3 / "Validation_Survival_Predictions.csv"
    )

    assert train_pred.Patient_ID.is_unique
    assert val_pred.Patient_ID.is_unique
    assert set(train_pred.Patient_ID).issubset(train_ids) and len(train_pred) > 0
    assert set(val_pred.Patient_ID).issubset(val_ids) and len(val_pred) > 0

    assert not set(train_pred.Patient_ID) & test_ids
    assert not set(val_pred.Patient_ID) & test_ids

    print("\nLEAKAGE-FREE TEST AUDIT")
    print("Training patients:", len(train_ids))
    print("Validation patients:", len(val_ids))
    print("Test patients:", len(meta))
    print("Test images:", len(manifest))
    print("Test observed deaths:", int(meta.EVENT.sum()))
    print("Test censored patients:", int(meta.EVENT.eq(0).sum()))
    print("Patient overlap: 0")

    source = PRE / "Test_Images.zip"
    archive_path = CACHE / source.name

    if (
        not archive_path.exists()
        or archive_path.stat().st_size != source.stat().st_size
    ):

        print("Caching independent test archive...")
        shutil.copyfile(source, archive_path)

    with zipfile.ZipFile(archive_path) as archive:

        assert set(manifest.Image_Path).issubset(
            archive.namelist()
        )

    base_ckpt = checkpoint(
        S1 / "Best_Model.pt"
    )

    fusion_ckpt = checkpoint(
        S3 / "Best_Fusion_Model.pt"
    )

    validation_summary = pd.read_csv(
        EXP / "Complete_Model_Performance.csv"
    ).iloc[0]

    assert base_ckpt["model_id"] == MODEL_ID
    assert base_ckpt["epoch"] == int(
        validation_summary.Stage1_Best_Epoch
    )

    assert fusion_ckpt["epoch"] == int(
        validation_summary.Stage3_Best_Epoch
    )

    print("Stage 1 best epoch:", base_ckpt["epoch"])
    print("Stage 3 best epoch:", fusion_ckpt["epoch"])

    class VisualBackbone(nn.Module):

        def __init__(self):

            super().__init__()

            self.encoder = timm.create_model(
                MODEL_ID,
                pretrained=False,
                num_classes=0,
                img_size=224
            )

            dim = self.encoder.num_features

            self.channels = [
                dim//8, dim//4, dim//2, dim
            ]

            config = resolve_model_data_config(
                self.encoder
            )

            self.register_buffer(
                "mean",
                torch.tensor(config["mean"]).reshape(
                    1, 3, 1, 1
                )
            )

            self.register_buffer(
                "std",
                torch.tensor(config["std"]).reshape(
                    1, 3, 1, 1
                )
            )

        def forward(self, x):

            x = (x-self.mean)/self.std

            return self.encoder.forward_intermediates(
                x,
                indices=[0, 1, 2, 3],
                intermediates_only=True,
                output_fmt="NCHW"
            )

    class MorphologyModel(nn.Module):

        def __init__(self):

            super().__init__()

            self.backbone = VisualBackbone()

            self.lateral = nn.ModuleList([
                nn.Conv2d(c, 96, 1)
                for c in self.backbone.channels
            ])

            self.decoder = nn.Sequential(
                nn.Conv2d(96, 64, 3, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.Conv2d(64, 1, 1)
            )

            self.shared = nn.Sequential(
                nn.LayerNorm(96*4),
                nn.Linear(96*4, EMBED),
                nn.GELU(),
                nn.Dropout(0.20)
            )

            self.stain_head = nn.Linear(EMBED, 6)
            self.morph_head = nn.Linear(EMBED, 6)

        def encode(self, x):

            maps = self.backbone(x)

            projected = [
                layer(f)
                for layer, f in zip(self.lateral, maps)
            ]

            pooled = torch.cat([
                f.mean((2, 3))
                for f in projected
            ], dim=1)

            return self.shared(pooled), projected

        def forward(self, x, segmentation=False):

            z, projected = self.encode(x)

            if segmentation:

                p = projected[-1]

                for f in reversed(projected[:-1]):

                    p = F.interpolate(
                        p, size=f.shape[-2:],
                        mode="bilinear",
                        align_corners=False
                    )+f

                return F.interpolate(
                    self.decoder(p),
                    size=x.shape[-2:],
                    mode="bilinear",
                    align_corners=False
                )

            return self.stain_head(z), self.morph_head(z), z

    def build_base():

        model = MorphologyModel()

        model.load_state_dict(
            base_ckpt["model"], strict=True
        )

        return model

    class LoRAWeight(nn.Module):

        def __init__(self, weight):

            super().__init__()

            out_dim, in_dim = weight.shape

            self.A = nn.Parameter(
                torch.zeros(RANK, in_dim)
            )

            self.B = nn.Parameter(
                torch.zeros(out_dim, RANK)
            )

            self.scale = ALPHA/RANK

        def forward(self, weight):

            return weight+self.scale*(self.B @ self.A)

    class FairLoRAAgent(nn.Module):

        def __init__(self, base, lora_layers):

            super().__init__()

            self.base = base
            self.base.requires_grad_(False)

            modules = dict(
                self.base.backbone.named_modules()
            )

            for name in lora_layers:

                layer = modules[name]

                assert isinstance(layer, nn.Linear)

                parametrize.register_parametrization(
                    layer, "weight",
                    LoRAWeight(layer.weight)
                )

                layer.parametrizations.weight.original.requires_grad_(
                    False
                )

            self.attention_v = nn.Linear(EMBED, 128)
            self.attention_u = nn.Linear(EMBED, 128)
            self.attention_w = nn.Linear(128, 1)

            self.risk_head = nn.Sequential(
                nn.LayerNorm(EMBED),
                nn.Linear(EMBED, 64),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(64, 1)
            )

        def forward(self, x, valid):

            b, k, c, h, w = x.shape

            z, _ = self.base.encode(
                x.reshape(b*k, c, h, w)
            )

            z = z.reshape(b, k, EMBED)

            scores = self.attention_w(
                torch.tanh(self.attention_v(z))
                *torch.sigmoid(self.attention_u(z))
            ).squeeze(-1)

            attention = scores.masked_fill(
                ~valid, float("-inf")
            ).softmax(1)

            representation = (
                attention.unsqueeze(-1)*z
            ).sum(1)

            risk = self.risk_head(
                representation
            ).squeeze(-1)

            return risk, representation, attention

    def restore_agent(stain):

        saved = checkpoint(
            S2 / f"{stain}_Agent/Best_Agent.pt"
        )

        assert saved["stain"] == stain
        assert saved["model_id"] == MODEL_ID

        agent = FairLoRAAgent(
            build_base(),
            saved["lora_layers"]
        )

        parameters = {
            n: p for n, p in agent.named_parameters()
            if p.requires_grad
        }

        assert set(parameters) == set(saved["adapters"])

        with torch.no_grad():

            for name, p in parameters.items():

                p.copy_(saved["adapters"][name])

        return (
            agent.requires_grad_(False)
            .to(DEVICE).eval()
        )

    class AdaptiveFusion(nn.Module):

        def __init__(self):

            super().__init__()

            self.project = nn.Sequential(
                nn.LayerNorm(EMBED),
                nn.Linear(EMBED, HIDDEN),
                nn.GELU(),
                nn.Dropout(0.15)
            )

            self.modality_embedding = nn.Parameter(
                torch.zeros(6, HIDDEN)
            )

            self.v = nn.Linear(HIDDEN, 16)
            self.u = nn.Linear(HIDDEN, 16)
            self.w = nn.Linear(16, 1)

            self.risk_head = nn.Sequential(
                nn.LayerNorm(HIDDEN),
                nn.Linear(HIDDEN, 16),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(16, 1)
            )

        def forward(self, x, mask):

            assert mask.any(1).all()

            z = self.project(x)+self.modality_embedding[None]

            scores = self.w(
                torch.tanh(self.v(z))
                *torch.sigmoid(self.u(z))
            ).squeeze(-1)

            weights = scores.masked_fill(
                ~mask, float("-inf")
            ).softmax(1)

            fused = (
                weights.unsqueeze(-1)*z
            ).sum(1)

            risk = self.risk_head(fused).squeeze(-1)

            return risk, weights

    fusion = AdaptiveFusion()

    fusion.load_state_dict(
        fusion_ckpt["model"], strict=True
    )

    fusion = fusion.requires_grad_(False).to(DEVICE).eval()

    assert sum(
        p.numel() for p in fusion.parameters()
    ) == 10610

    def image_tensor(image):

        return (
            torch.from_numpy(
                np.array(image, copy=True)
            ).permute(2, 0, 1).float()/255
        )

    def read_patches(archive, paths, originals=False):

        images, tensors = [], []

        for path in paths:

            with Image.open(
                io.BytesIO(archive.read(path))
            ) as image:

                rgb = np.array(
                    image.convert("RGB"), copy=True
                )

            assert rgb.shape == (224, 224, 3)

            images.append(rgb)
            tensors.append(image_tensor(rgb))

        x = torch.stack(tensors).to(DEVICE)

        if originals:
            return x, np.stack(images)

        return x

    def deterministic_paths(paths, pid, stain):

        paths = sorted(paths)

        seed = int.from_bytes(
            hashlib.sha256(
                f"{SEED}:{pid}:{stain}".encode()
            ).digest()[:8], "little"
        )

        local_rng = np.random.default_rng(seed)

        chosen = local_rng.choice(
            len(paths),
            min(PATCHES, len(paths)),
            replace=False
        )

        return [paths[k] for k in chosen]

    router = build_base().requires_grad_(False).to(DEVICE).eval()

    class TestPatchDataset(Dataset):

        def __init__(self, frame):

            self.frame = frame
            self.archive = zipfile.ZipFile(archive_path)

        def __len__(self):
            return len(self.frame)

        def __getitem__(self, index):

            row = self.frame.iloc[index]

            with Image.open(io.BytesIO(
                self.archive.read(row.Image_Path)
            )) as image:

                x = image_tensor(image.convert("RGB"))

            return x, STAINS.index(row.Modality)

    dataset = TestPatchDataset(manifest)

    loader = DataLoader(
        dataset, batch_size=BATCH,
        shuffle=False, num_workers=0
    )

    probabilities = []
    morphology_predictions = []
    labels = []

    try:

        with torch.inference_mode():

            for x, y in tqdm(
                loader,
                desc="Stage 1 full test patch inference"
            ):

                with torch.autocast("cuda", dtype=AMP):

                    logits, morph, _ = router(x.to(DEVICE))

                probabilities.append(
                    logits.float().softmax(1).cpu().numpy()
                )

                morphology_predictions.append(
                    morph.float().cpu().numpy()
                )

                labels.append(y.numpy())

    finally:

        dataset.archive.close()

    probabilities = np.concatenate(probabilities)
    morphology_predictions = np.concatenate(
        morphology_predictions
    )

    y = np.concatenate(labels)
    pred = probabilities.argmax(1)

    assert len(y) == 22689

    patch_results = manifest[[
        "Patient_ID", "Image_Path", "Modality"
    ]].copy()

    patch_results["Predicted_Stain"] = [
        STAINS[i] for i in pred
    ]

    patch_results["Confidence"] = probabilities.max(1)
    patch_results["Correct"] = y == pred

    for j, stain in enumerate(STAINS):

        patch_results[f"Probability_{stain}"] = (
            probabilities[:, j]
        )

    for j, feature in enumerate(TARGETS):

        patch_results[f"Predicted_{feature}"] = (
            morphology_predictions[:, j]
        )

    patch_results.to_csv(
        F1 / "Test_Patch_Predictions.csv",
        index=False
    )

    cm = confusion_matrix(
        y, pred, labels=np.arange(6)
    )

    p, r, f, support = precision_recall_fscore_support(
        y, pred,
        labels=np.arange(6),
        zero_division=0
    )

    stain_records = []

    for j, stain in enumerate(STAINS):

        tp = cm[j, j]
        fp = cm[:, j].sum()-tp
        fn = cm[j, :].sum()-tp
        tn = cm.sum()-tp-fp-fn

        stain_records.append({
            "Stain": stain,
            "Precision": p[j],
            "Recall": r[j],
            "F1": f[j],
            "Specificity": tn/(tn+fp),
            "AUROC": roc_auc_score(
                y == j, probabilities[:, j]
            ),
            "AUPRC": average_precision_score(
                y == j, probabilities[:, j]
            ),
            "Support": int(support[j])
        })

    stain_metrics = pd.DataFrame(stain_records)

    stain_metrics.to_csv(
        F1 / "Test_Stain_Performance.csv",
        index=False
    )

    stage1_summary = {
        "Stain_Accuracy": accuracy_score(y, pred),
        "Stain_Macro_F1": f1_score(y, pred, average="macro"),
        "Stain_Macro_AUROC": stain_metrics.AUROC.mean(),
        "Stain_Macro_AUPRC": stain_metrics.AUPRC.mean(),
        "Test_Patches": len(y)
    }

    morph_file = (
        ROOT / "Reproduction_Stage1_Swin_Morphology"
        / "Stage1_Training_Manifest.csv"
    )

    if morph_file.exists():

        morph_ref = read_csv(morph_file)

        morph_ref = morph_ref[
            morph_ref.Split == "Test"
        ].copy()

        required = {
            "Image_Path", "Patient_ID",
            "Morphology_Valid", *TARGETS
        }

        if not morph_ref.empty and required.issubset(
            morph_ref.columns
        ):

            morph_ref = morph_ref[
                morph_ref.Morphology_Valid.astype(str)
                .str.lower().isin(["true", "1"])
            ]

            matched_morph = patch_results.merge(
                morph_ref[[
                    "Patient_ID", "Image_Path", *TARGETS
                ]],
                on=["Patient_ID", "Image_Path"],
                validate="one_to_one"
            )

            morph_records = []

            for feature in TARGETS:

                a = matched_morph[feature].to_numpy(float)
                b = matched_morph[
                    f"Predicted_{feature}"
                ].to_numpy(float)

                valid = np.isfinite(a) & np.isfinite(b)

                if valid.any():

                    morph_records.append({
                        "Feature": feature,
                        "MAE": np.abs(
                            a[valid]-b[valid]
                        ).mean(),
                        "RMSE": np.sqrt(
                            np.mean((a[valid]-b[valid])**2)
                        ),
                        "Patches": int(valid.sum())
                    })

            if morph_records:

                pd.DataFrame(morph_records).to_csv(
                    F1 / "Test_Morphology_Metrics.csv",
                    index=False
                )

                stage1_summary["Morphology_MAE"] = float(
                    pd.DataFrame(morph_records).MAE.mean()
                )

    pd.DataFrame([stage1_summary]).to_csv(
        F1 / "Complete_Stage1_Test_Performance.csv",
        index=False
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))

    sns.heatmap(
        cm, annot=True, fmt="d",
        cmap="Blues", cbar=False,
        xticklabels=NAMES, yticklabels=NAMES,
        ax=axes[0]
    )

    sns.heatmap(
        cm/cm.sum(1, keepdims=True),
        annot=True, fmt=".2%",
        cmap="Blues", cbar=False,
        vmin=0, vmax=1,
        xticklabels=NAMES, yticklabels=NAMES,
        ax=axes[1]
    )

    axes[0].set_title("Test confusion matrix")
    axes[1].set_title("Normalized confusion matrix")

    for ax in axes:
        ax.set_xlabel("Predicted modality")
        ax.set_ylabel("Actual modality")

    save(fig, F1, "01_Test_Stain_Confusion_Matrices.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    for j, stain in enumerate(STAINS):

        truth = y == j

        fpr, tpr, _ = roc_curve(
            truth, probabilities[:, j]
        )

        precision, recall, _ = precision_recall_curve(
            truth, probabilities[:, j]
        )

        axes[0].plot(
            fpr, tpr, color=COLORS[j],
            label=f"{NAMES[j]} ({stain_metrics.iloc[j].AUROC:.3f})"
        )

        axes[1].plot(
            recall, precision, color=COLORS[j],
            label=f"{NAMES[j]} ({stain_metrics.iloc[j].AUPRC:.3f})"
        )

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)

    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")

    for ax in axes:

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(frameon=False, fontsize=8)

    save(fig, F1, "02_Test_Stain_ROC_PR.png")

    fig, axes = plt.subplots(2, 3, figsize=(8, 5))

    with zipfile.ZipFile(archive_path) as archive:

        for j, ax in enumerate(axes.flat):

            k = int(rng.choice(np.flatnonzero(y == j)))

            with Image.open(io.BytesIO(
                archive.read(manifest.iloc[k].Image_Path)
            )) as image:

                ax.imshow(image.convert("RGB"))

            ax.set_title(
                f"{NAMES[j]} | Pred: {NAMES[pred[k]]}\n"
                f"Confidence: {probabilities[k].max():.3f}"
            )

            ax.axis("off")

    save(fig, F1, "03_Test_Pathology_Examples.png")

    @torch.inference_mode()
    def classify(archive, paths):

        with torch.autocast("cuda", dtype=AMP):

            logits, _, _ = router(
                read_patches(archive, paths)
            )

        return logits.float().softmax(1).cpu().numpy()

    def assess(probabilities):

        p = probabilities.mean(0)
        order = np.argsort(p)[::-1]

        confidence = float(p[order[0]])
        margin = float(p[order[0]]-p[order[1]])

        accepted = (
            confidence >= CONFIDENCE
            and margin >= MARGIN
        )

        return STAINS[order[0]], confidence, accepted

    def route_bag(archive, paths):

        used = min(INITIAL, len(paths))

        evidence = classify(
            archive, paths[:used]
        )

        selected, confidence, accepted = assess(evidence)

        if accepted:

            return selected, confidence, used, "Direct_Routing"

        limit = min(MAX_ROUTE, len(paths))

        if limit > used:

            evidence = np.concatenate([
                evidence,
                classify(archive, paths[used:limit])
            ])

            used = limit

            selected, confidence, accepted = assess(evidence)

            if accepted:

                return selected, confidence, used, "Reanalysis"

        return None, confidence, used, "Abstained"

    patient_lookup = {
        pid: i for i, pid in enumerate(meta.PATIENT_ID)
    }

    N = len(meta)

    natural = np.zeros((N, 6), dtype=bool)
    counts = np.zeros((N, 6), dtype=np.int32)

    features = np.zeros(
        (N, 6, EMBED), dtype=np.float32
    )

    routing_records = []
    jobs = []

    with zipfile.ZipFile(archive_path) as archive:

        grouped = manifest.groupby(
            ["Patient_ID", "Modality"], sort=True
        )

        for (pid, actual), group in tqdm(
            grouped, desc="Live test agentic routing"
        ):

            i = patient_lookup[pid]
            natural[i, STAINS.index(actual)] = True

            paths = deterministic_paths(
                group.Image_Path.tolist(),
                pid, actual
            )

            selected, confidence, used, action = route_bag(
                archive, paths
            )

            routing_records.append({
                "Patient_ID": pid,
                "Actual_Modality": actual,
                "Selected_Agent": selected or "Abstained",
                "Confidence": confidence,
                "Patches_Consulted": used,
                "Action": action,
                "Accepted": selected is not None,
                "Correct": selected == actual,
                "Sampled_Paths": json.dumps(paths)
            })

            jobs.append({
                "index": i,
                "pid": pid,
                "actual": actual,
                "selected": selected,
                "paths": paths
            })

    routing = pd.DataFrame(routing_records)

    routing.to_csv(
        F2 / "Test_Agentic_Routing.csv",
        index=False
    )

    del router
    clear_memory()

    routed_records = []
    oracle_records = []

    bag_embeddings = {}

    with zipfile.ZipFile(archive_path) as archive:

        for j, stain in enumerate(STAINS):

            agent = restore_agent(stain)

            selected_jobs = [
                job for job in jobs
                if job["selected"] == stain
                or job["actual"] == stain
            ]

            with torch.inference_mode():

                for job in tqdm(
                    selected_jobs,
                    desc=f"Testing {stain} FairLoRA agent"
                ):

                    x = read_patches(
                        archive, job["paths"]
                    )[None]

                    valid = torch.ones(
                        (1, x.shape[1]),
                        dtype=torch.bool,
                        device=DEVICE
                    )

                    with torch.autocast("cuda", dtype=AMP):

                        risk, z, attention = agent(x, valid)

                    risk_value = float(risk[0].float().cpu())

                    embedding = z[0].float().cpu().numpy()

                    patch_attention = (
                        attention[0].float().cpu().numpy()
                    )

                    i = job["index"]

                    if job["actual"] == stain:

                        oracle_records.append({
                            "Patient_ID": job["pid"],
                            "Agent": stain,
                            "OS": float(meta.iloc[i].OS),
                            "Event": int(meta.iloc[i].EVENT),
                            "Age_Group": int(meta.iloc[i].AGE >= 60),
                            "Risk": risk_value
                        })

                    if job["selected"] == stain:

                        features[i, j] += embedding
                        counts[i, j] += 1

                        bag_embeddings[(
                            job["pid"], job["actual"]
                        )] = embedding.copy()

                        routed_records.append({
                            "Patient_ID": job["pid"],
                            "Actual_Modality": job["actual"],
                            "Selected_Agent": stain,
                            "Agent_Risk": risk_value,
                            "Patch_Attention": json.dumps(
                                patch_attention.tolist()
                            ),
                            "Image_Paths": json.dumps(
                                job["paths"]
                            )
                        })

            del agent
            clear_memory()

    features /= np.maximum(
        counts[..., None], 1
    )

    available = counts > 0
    eligible = available.any(1)

    assert np.isfinite(features).all()
    assert eligible.any()

    routed = pd.DataFrame(routed_records)
    oracle = pd.DataFrame(oracle_records)

    routed.to_csv(
        F2 / "Test_Routed_Agent_Predictions.csv",
        index=False
    )

    oracle.to_csv(
        F2 / "Test_Oracle_Agent_Predictions.csv",
        index=False
    )

    np.savez_compressed(
        OUT / "Test_Modality_Embeddings.npz",
        patient_ids=meta.PATIENT_ID.to_numpy(dtype=str),
        embeddings=features,
        natural_mask=natural,
        available_mask=available,
        routed_counts=counts
    )

    idx = np.flatnonzero(eligible)

    with torch.inference_mode():

        risks, weights = fusion(
            torch.tensor(features[idx], device=DEVICE),
            torch.tensor(available[idx], device=DEVICE)
        )

    risks = risks.cpu().numpy()
    weights = weights.cpu().numpy()

    assert np.isfinite(risks).all()
    assert np.allclose(weights.sum(1), 1, atol=1e-6)
    assert np.allclose(weights[~available[idx]], 0)

    test = meta.iloc[idx][[
        "PATIENT_ID", "OS", "EVENT", "AGE"
    ]].reset_index(drop=True)

    test = test.rename(columns={
        "PATIENT_ID": "Patient_ID",
        "EVENT": "Event",
        "AGE": "Age"
    })

    test["Age_Group"] = (test.Age >= 60).astype(int)
    test["Risk"] = risks

    test["Natural_Modality_Count"] = natural[idx].sum(1)
    test["Routed_Modality_Count"] = available[idx].sum(1)

    for j, stain in enumerate(STAINS):

        test[f"Natural_{stain}"] = natural[idx, j]
        test[f"Available_{stain}"] = available[idx, j]
        test[f"Weight_{stain}"] = weights[:, j]

    event_times = np.asarray(
        fusion_ckpt["baseline_event_times"]
    )

    hazard = np.asarray(
        fusion_ckpt["baseline_cumulative_hazard"]
    )

    risk_center = float(
        fusion_ckpt["risk_center"]
    )

    threshold = float(
        fusion_ckpt["risk_threshold"]
    )

    max_followup = float(
        fusion_ckpt["maximum_training_followup"]
    )

    assert np.isclose(
        risk_center, train_pred.Risk.mean()
    )

    def survival_probability(risk, horizon):

        risk = np.atleast_1d(
            np.asarray(risk, dtype=float)
        )

        horizon = np.atleast_1d(
            np.asarray(horizon, dtype=float)
        )

        assert np.all(horizon <= max_followup)

        i = np.searchsorted(
            event_times, horizon, side="right"
        )-1

        h = np.where(
            i >= 0, hazard[np.maximum(i, 0)], 0
        )

        return np.exp(
            -np.exp(risk[:, None]-risk_center)
            *h[None, :]
        )

    test["Risk_Group"] = np.where(
        test.Risk >= threshold,
        "High Risk", "Low Risk"
    )

    for h in [3, 5]:

        test[f"Survival_{h}Y"] = survival_probability(
            test.Risk, h
        )[:, 0]

    test.to_csv(
        OUT / "Test_Survival_Predictions.csv",
        index=False
    )

    coverage = meta[[
        "PATIENT_ID", "AGE", "OS", "EVENT"
    ]].copy()

    coverage["Prediction_Available"] = eligible
    coverage["Natural_Modality_Count"] = natural.sum(1)
    coverage["Routed_Modality_Count"] = available.sum(1)

    coverage.to_csv(
        OUT / "Test_Patient_Coverage.csv",
        index=False
    )

    print("\nTest patients receiving predictions:", len(test))
    print("Patient coverage:", eligible.mean())

    def cindex(frame, risk_column="Risk"):

        t = frame.OS.to_numpy()
        e = frame.Event.to_numpy()
        r = frame[risk_column].to_numpy()

        pairs = (
            (t[:, None] < t[None, :])
            & (e[:, None] == 1)
        )

        if not pairs.any():
            return np.nan

        d = (r[:, None]-r[None, :])[pairs]

        return float(np.mean(
            (d > 0).astype(float)+0.5*(d == 0)
        ))

    def fairness_gap(frame):

        return abs(
            cindex(frame[frame.Age_Group == 0])
            -cindex(frame[frame.Age_Group == 1])
        )

    def bootstrap(frame, metric=cindex):

        if frame.empty:
            return np.nan, np.nan, 0

        results = []

        for _ in range(BOOTSTRAPS):

            sample = frame.iloc[
                rng.integers(0, len(frame), len(frame))
            ]

            results.append(metric(sample))

        results = np.asarray(results)
        results = results[np.isfinite(results)]

        if len(results) < 100:
            return np.nan, np.nan, len(results)

        lo, hi = np.percentile(results, [2.5, 97.5])

        return lo, hi, len(results)

    def km_curve(frame, censoring=False):

        t = frame.OS.to_numpy()
        e = frame.Event.to_numpy()

        times, survival = [0.0], [1.0]
        s = 1.0

        for u in np.unique(t):

            n = (t >= u).sum()

            d = (
                (t == u)
                & (e == (0 if censoring else 1))
            ).sum()

            s *= 1-d/n

            times.append(float(u))
            survival.append(float(s))

        return np.asarray(times), np.asarray(survival)

    def step_value(times, values, query, side="right"):

        i = np.searchsorted(
            times, np.asarray(query), side=side
        )-1

        return np.where(
            i >= 0,
            values[np.maximum(i, 0)],
            1.0
        )

    ct, cs = km_curve(train_pred, censoring=True)
    kt, ks = km_curve(train_pred)

    def horizon_metrics(frame, horizon):

        t = frame.OS.to_numpy()
        e = frame.Event.to_numpy()
        r = frame.Risk.to_numpy()

        cases = (t <= horizon) & (e == 1)
        controls = t > horizon

        result = {
            "Horizon": horizon,
            "Cases": int(cases.sum()),
            "Controls": int(controls.sum()),
            "Early_Censored": int(
                len(frame)-cases.sum()-controls.sum()
            ),
            "AUROC": np.nan,
            "Brier": np.nan,
            "KM_Brier": np.nan,
            "ROC": None
        }

        if horizon >= max_followup or horizon >= t.max():
            return result

        cg = step_value(
            ct, cs, t[cases], side="left"
        )

        sg = float(step_value(ct, cs, horizon))

        if np.any(cg <= 0) or sg <= 0:
            return result

        s = survival_probability(
            r, horizon
        )[:, 0]

        result["Brier"] = (
            np.sum(s[cases]**2/cg)
            +np.sum((1-s[controls])**2/sg)
        )/len(frame)

        ref = float(step_value(kt, ks, horizon))

        result["KM_Brier"] = (
            np.sum(ref**2/cg)
            +controls.sum()*(1-ref)**2/sg
        )/len(frame)

        if cases.any() and controls.any():

            labels = np.r_[
                np.ones(cases.sum()),
                np.zeros(controls.sum())
            ]

            scores = np.r_[r[cases], r[controls]]

            sample_weights = np.r_[
                1/cg,
                np.full(controls.sum(), 1/sg)
            ]

            fpr, tpr, _ = roc_curve(
                labels, scores,
                sample_weight=sample_weights
            )

            result["AUROC"] = auc(fpr, tpr)
            result["ROC"] = (fpr, tpr)

        return result

    agent_records = []

    for stain in tqdm(
        STAINS, desc="Individual agent evaluation"
    ):

        p = oracle[oracle.Agent == stain].copy()

        lo, hi, valid = bootstrap(p)

        agent_records.append({
            "Agent": stain,
            "Patients": len(p),
            "Events": int(p.Event.sum()),
            "C_Index": cindex(p),
            "CI_Lower": lo,
            "CI_Upper": hi,
            "Young_C_Index": cindex(p[p.Age_Group == 0]),
            "Older_C_Index": cindex(p[p.Age_Group == 1]),
            "Fairness_Gap": fairness_gap(p),
            "Valid_Bootstraps": valid
        })

    agent_metrics = pd.DataFrame(agent_records)

    agent_metrics.to_csv(
        F2 / "Test_Oracle_Agent_Performance.csv",
        index=False
    )

    routed_eval = routed.merge(
        meta[["PATIENT_ID", "OS", "EVENT", "AGE"]],
        left_on="Patient_ID",
        right_on="PATIENT_ID",
        validate="many_to_one"
    )

    routed_eval = routed_eval.rename(columns={
        "Agent_Risk": "Risk",
        "EVENT": "Event"
    })

    routed_eval["Age_Group"] = (
        routed_eval.AGE >= 60
    ).astype(int)

    routed_eval = routed_eval[
        routed_eval.Actual_Modality.eq(
            routed_eval.Selected_Agent
        )
    ]

    routed_metrics = []

    for stain in STAINS:

        p = routed_eval[
            routed_eval.Selected_Agent == stain
        ]

        routed_metrics.append({
            "Agent": stain,
            "Correctly_Routed_Patients": p.Patient_ID.nunique(),
            "C_Index": cindex(p),
            "Fairness_Gap": fairness_gap(p)
        })

    pd.DataFrame(routed_metrics).to_csv(
        F2 / "Test_Correctly_Routed_Agent_Performance.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(7.5, 4.5))

    for i, row in agent_metrics.iterrows():

        ax.scatter(
            row.C_Index, i,
            color=COLORS[i], s=65
        )

        if np.isfinite(row.CI_Lower):

            ax.hlines(
                i, row.CI_Lower, row.CI_Upper,
                color=COLORS[i], linewidth=2
            )

    ax.set_yticks(range(6), NAMES)
    ax.invert_yaxis()
    ax.axvline(0.5, color="gray", linestyle="--")
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Oracle-agent C-index with 95% CI")

    save(fig, F2, "01_Test_Agent_C_Index.png")

    routing_cm = pd.crosstab(
        routing.Actual_Modality,
        routing.Selected_Agent
    ).reindex(
        index=STAINS,
        columns=STAINS+["Abstained"],
        fill_value=0
    )

    routing_cm.to_csv(
        F2 / "Test_Routing_Confusion_Matrix.csv"
    )

    fig, ax = plt.subplots(figsize=(7.5, 5.5))

    sns.heatmap(
        routing_cm,
        annot=True, fmt="d", cmap="Blues",
        xticklabels=NAMES+["Abstained"],
        yticklabels=NAMES,
        ax=ax
    )

    ax.set_xlabel("Selected agent")
    ax.set_ylabel("Actual staining modality")

    save(fig, F2, "02_Test_Agentic_Routing_Confusion.png")

    decisions = pd.crosstab(
        routing.Actual_Modality,
        routing.Action
    ).reindex(
        index=STAINS,
        columns=[
            "Direct_Routing", "Reanalysis", "Abstained"
        ],
        fill_value=0
    )

    decisions.to_csv(
        F2 / "Test_Routing_Decisions.csv"
    )

    decisions.index = NAMES

    ax = decisions.plot(
        kind="bar", stacked=True,
        figsize=(8, 4.5),
        color=["#168B78", "#5488BB", "#DD9944"]
    )

    ax.tick_params(axis="x", rotation=0)
    ax.set_ylabel("Patient-modality bags")
    ax.legend(frameon=False)

    save(ax.figure, F2, "03_Test_Routing_Decisions.png")

    fair_records = []

    for name, p in tqdm([
        ("Overall", test),
        ("Age < 60", test[test.Age_Group == 0]),
        ("Age >= 60", test[test.Age_Group == 1])
    ], desc="Test survival bootstrapping"):

        lo, hi, valid = bootstrap(p)

        fair_records.append({
            "Group": name,
            "Patients": len(p),
            "Events": int(p.Event.sum()),
            "C_Index": cindex(p),
            "CI_Lower": lo,
            "CI_Upper": hi,
            "Valid_Bootstraps": valid
        })

    fair = pd.DataFrame(fair_records)

    fair.to_csv(
        F3 / "Test_Age_Fairness_Performance.csv",
        index=False
    )

    gap_lo, gap_hi, gap_valid = bootstrap(
        test, fairness_gap
    )

    fig, ax = plt.subplots(figsize=(7.5, 4))

    for i, row in fair.iterrows():

        ax.scatter(
            row.C_Index, i,
            color=COLORS[i], s=70
        )

        if np.isfinite(row.CI_Lower):

            ax.hlines(
                i, row.CI_Lower, row.CI_Upper,
                color=COLORS[i], linewidth=2
            )

    ax.set_yticks(
        range(3),
        [
            f"{row.Group} (n={row.Patients})"
            for row in fair.itertuples()
        ]
    )

    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    ax.axvline(0.5, linestyle="--", color="gray")
    ax.set_xlabel("Test C-index with 95% bootstrap CI")

    save(fig, F3, "01_Test_Age_Fairness.png")

    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    horizon_records = []

    for h, color in zip([3, 5], COLORS[:2]):

        result = horizon_metrics(test, h)

        horizon_records.append({
            k: v for k, v in result.items()
            if k != "ROC"
        })

        if result["ROC"] is not None:

            fpr, tpr = result["ROC"]

            ax.plot(
                fpr, tpr,
                color=color, linewidth=2,
                label=f"{h}-year AUROC = {result['AUROC']:.3f}"
            )

    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="lower right")

    save(fig, F3, "02_Test_Survival_ROC.png")

    horizon_results = pd.DataFrame(horizon_records)

    horizon_results.to_csv(
        F3 / "Test_Survival_Horizon_Metrics.csv",
        index=False
    )

    time_results = pd.DataFrame([
        {
            k: v for k, v in horizon_metrics(test, h).items()
            if k != "ROC"
        }
        for h in np.linspace(1, 5, 81)
    ])

    time_results.to_csv(
        F3 / "Test_Time_Dependent_Metrics.csv",
        index=False
    )

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))

    axes[0].plot(
        time_results.Horizon, time_results.AUROC,
        color="#4477AA", linewidth=2
    )

    axes[0].axhline(0.5, color="gray", linestyle="--")
    axes[0].set_ylim(0, 1.02)
    axes[0].set_ylabel("Time-dependent AUROC")

    axes[1].plot(
        time_results.Horizon, time_results.Brier,
        color="#4477AA", label="Proposed model"
    )

    axes[1].plot(
        time_results.Horizon, time_results.KM_Brier,
        "--", color="#CC6677",
        label="Training KM baseline"
    )

    axes[1].set_ylabel("IPCW Brier score")
    axes[1].legend(frameon=False, fontsize=8)

    for ax in axes:
        ax.set_xlabel("Time (years)")
        ax.grid(alpha=0.15)

    save(fig, F3, "03_Test_Time_Dependent_Performance.png")

    ibs = np.nan
    baseline_ibs = np.nan

    if np.isfinite(
        time_results[["Brier", "KM_Brier"]]
    ).all().all():

        integrate = getattr(np, "trapezoid", None)

        if integrate is None:
            integrate = np.trapz

        t = time_results.Horizon.to_numpy()

        ibs = integrate(
            time_results.Brier, t
        )/(t[-1]-t[0])

        baseline_ibs = integrate(
            time_results.KM_Brier, t
        )/(t[-1]-t[0])

    fig, ax = plt.subplots(figsize=(7, 5.5))

    for group, color in [
        ("Low Risk", "#4477AA"),
        ("High Risk", "#CC6677")
    ]:

        p = test[test.Risk_Group == group]

        if p.empty:
            continue

        t, s = km_curve(p)

        ax.step(
            t, s, where="post",
            linewidth=2, color=color,
            label=f"{group} (n={len(p)})"
        )

        censored = p.loc[p.Event == 0, "OS"]

        ax.scatter(
            censored,
            step_value(t, s, censored),
            marker="+", color=color
        )

    ax.set_xlabel("Follow-up time (years)")
    ax.set_ylabel("Overall survival probability")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    ax.grid(alpha=0.15)

    save(fig, F3, "04_Test_Kaplan_Meier.png")

    selected = test.sort_values("Risk").iloc[
        np.linspace(
            0, len(test)-1, min(6, len(test))
        ).round().astype(int)
    ]

    horizons = np.linspace(
        0, min(10, max_followup), 201
    )

    curves = survival_probability(
        selected.Risk, horizons
    )

    fig, ax = plt.subplots(figsize=(7, 5.5))

    for i, row in enumerate(selected.itertuples()):

        ax.step(
            horizons, curves[i], where="post",
            color=COLORS[i], linewidth=2,
            label=f"Patient {i+1} | Risk {row.Risk:.2f}"
        )

    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Predicted survival probability")
    ax.set_ylim(0, 1.03)
    ax.legend(frameon=False, fontsize=8)

    save(fig, F3, "05_Test_Individual_Survival.png")

    weight_cols = [f"Weight_{s}" for s in STAINS]
    available_cols = [f"Available_{s}" for s in STAINS]

    ordered = test.sort_values(
        ["Routed_Modality_Count", "Risk"],
        ascending=False
    )

    fig, ax = plt.subplots(figsize=(7.5, 8))

    sns.heatmap(
        ordered[weight_cols],
        mask=~ordered[available_cols].to_numpy(bool),
        annot=True, fmt=".2f",
        cmap="YlGnBu",
        vmin=0, vmax=1,
        xticklabels=NAMES,
        yticklabels=[
            f"P{i+1:02d}" for i in range(len(ordered))
        ],
        linewidths=0.4,
        annot_kws={"fontsize": 8},
        cbar_kws={"label": "Attention weight"},
        ax=ax
    )

    ax.set_facecolor("#E5E7EB")
    ax.set_xlabel("Staining modality")
    ax.set_ylabel("Test patient")

    save(fig, F3, "06_Test_Modality_Attention_Heatmap.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 7))

    order = np.argsort(-natural.sum(1))

    for ax, matrix, title in [
        (axes[0], natural, "Natural availability"),
        (axes[1], available, "Routed availability")
    ]:

        sns.heatmap(
            matrix[order].astype(int),
            cmap=["#E5E7EB", "#397F8D"],
            vmin=0, vmax=1,
            cbar=False,
            xticklabels=NAMES,
            yticklabels=False,
            linewidths=0.5,
            ax=ax
        )

        ax.set_title(title)
        ax.set_xlabel("Modality")

    axes[0].set_ylabel("All test patients")

    save(fig, F3, "07_Test_Modality_Availability.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))

    importance = []

    for j, stain in enumerate(STAINS):

        w = weights[available[idx, j], j]

        importance.append({
            "Modality": stain,
            "Available_Patients": len(w),
            "Mean_Weight_All": weights[:, j].mean(),
            "Mean_Weight_When_Available": (
                w.mean() if len(w) else np.nan
            )
        })

        if len(w):

            bp = ax.boxplot(
                w, positions=[j+1],
                widths=0.5,
                patch_artist=True,
                showmeans=True
            )

            bp["boxes"][0].set_facecolor(COLORS[j])

            ax.scatter(
                rng.normal(j+1, 0.04, len(w)),
                w, s=15, color=COLORS[j], alpha=0.5
            )

    ax.set_xticks(range(1, 7), NAMES)
    ax.set_ylabel("Attention weight when available")
    ax.set_ylim(0, 1.03)

    save(fig, F3, "08_Test_Modality_Attention_Distribution.png")

    pd.DataFrame(importance).to_csv(
        F3 / "Test_Modality_Importance.csv",
        index=False
    )

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))

    calibration_records = []

    for ax, h in zip(axes, [3, 5]):

        p = test.copy()

        p["Probability"] = 1-p[f"Survival_{h}Y"]

        p["Bin"] = pd.qcut(
            p.Probability, 3, duplicates="drop"
        )

        points = []

        for _, sub in p.groupby("Bin", observed=True):

            t, s = km_curve(sub)

            if sub.OS.max() < h and s[-1] > 0:
                continue

            point = {
                "Horizon": h,
                "Patients": len(sub),
                "Predicted": sub.Probability.mean(),
                "Observed": 1-float(step_value(t, s, h))
            }

            points.append(point)
            calibration_records.append(point)

        ax.plot(
            [0, 1], [0, 1], "k--",
            alpha=0.5, label="Perfect calibration"
        )

        if points:

            p = pd.DataFrame(points)

            ax.plot(
                p.Predicted, p.Observed,
                "o-", color="#4477AA",
                label="Proposed framework"
            )

            for row in p.itertuples():

                ax.annotate(
                    f"n={row.Patients}",
                    (row.Predicted, row.Observed),
                    xytext=(5, 5),
                    textcoords="offset points",
                    fontsize=8
                )

        ax.set_title(f"{h}-Year Calibration")
        ax.set_xlabel("Predicted death probability")
        ax.set_ylabel("Observed KM death probability")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(frameon=False, fontsize=8)

    save(fig, F3, "09_Test_Survival_Calibration.png")

    pd.DataFrame(calibration_records).to_csv(
        F3 / "Test_Calibration_Data.csv",
        index=False
    )

    test["Modality_Group"] = pd.cut(
        test.Natural_Modality_Count,
        bins=[0, 3, 5, 6],
        labels=["1-3", "4-5", "6"]
    )

    modality_records = []

    for group, p in test.groupby(
        "Modality_Group", observed=True
    ):

        modality_records.append({
            "Modalities": str(group),
            "Patients": len(p),
            "Events": int(p.Event.sum()),
            "C_Index": cindex(p)
        })

    modality_metrics = pd.DataFrame(modality_records)

    modality_metrics.to_csv(
        F3 / "Test_Natural_Modality_Performance.csv",
        index=False
    )

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    bars = axes[0].bar(
        modality_metrics.Modalities,
        modality_metrics.Patients,
        color="#4477AA"
    )

    axes[0].bar_label(bars)
    axes[0].set_ylabel("Patients")
    axes[0].set_ylim(
        0, modality_metrics.Patients.max()*1.2
    )

    axes[1].bar(
        modality_metrics.Modalities,
        modality_metrics.C_Index,
        color="#66AA88"
    )

    for i, value in enumerate(modality_metrics.C_Index):

        if not np.isfinite(value):
            axes[1].text(i, 0.05, "N/A", ha="center")

    axes[1].axhline(0.5, linestyle="--", color="gray")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Test C-index")

    for ax in axes:
        ax.set_xlabel("Naturally available modalities")

    save(fig, F3, "10_Test_Natural_Modality_Performance.png")

    paired_records = []

    for stain in tqdm(
        STAINS, desc="Matched-patient comparison"
    ):

        p = oracle[oracle.Agent == stain]

        matched = test.merge(
            p[["Patient_ID", "Risk"]],
            on="Patient_ID",
            suffixes=("_Fusion", "_Agent"),
            validate="one_to_one"
        )

        agent_c = cindex(matched, "Risk_Agent")
        fusion_c = cindex(matched, "Risk_Fusion")

        def difference(frame):

            return (
                cindex(frame, "Risk_Fusion")
                -cindex(frame, "Risk_Agent")
            )

        lo, hi, valid = bootstrap(
            matched, difference
        )

        paired_records.append({
            "Agent": stain,
            "Matched_Patients": len(matched),
            "Agent_C_Index": agent_c,
            "Fusion_C_Index": fusion_c,
            "Difference": fusion_c-agent_c,
            "CI_Lower": lo,
            "CI_Upper": hi,
            "Valid_Bootstraps": valid
        })

    paired = pd.DataFrame(paired_records)

    paired.to_csv(
        F3 / "Test_Matched_Agent_Fusion.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(8.5, 4.5))

    x = np.arange(6)

    for shift, column, label, color in [
        (-0.18, "Agent_C_Index", "Oracle agent", "#4477AA"),
        (0.18, "Fusion_C_Index", "Adaptive fusion", "#66AA88")
    ]:

        bars = ax.bar(
            x+shift, paired[column],
            width=0.36, color=color, label=label
        )

        ax.bar_label(
            bars, fmt="%.3f", fontsize=8, padding=2
        )

    ax.set_xticks(x, NAMES)
    ax.set_ylabel("Matched-patient C-index")
    ax.axhline(0.5, color="gray", linestyle="--")
    ax.set_ylim(0, 1.1)
    ax.legend(frameon=False)

    save(fig, F3, "11_Test_Agent_vs_Fusion.png")

    accepted = routing[routing.Accepted]

    overall = {
        **stage1_summary,
        "Test_Patients": N,
        "Predicted_Patients": len(test),
        "Observed_Deaths": int(test.Event.sum()),
        "Patient_Coverage": float(eligible.mean()),
        "Final_C_Index": cindex(test),
        "C_Index_CI_Lower": fair.iloc[0].CI_Lower,
        "C_Index_CI_Upper": fair.iloc[0].CI_Upper,
        "Young_C_Index": fair.iloc[1].C_Index,
        "Older_C_Index": fair.iloc[2].C_Index,
        "Fairness_Gap": fairness_gap(test),
        "Gap_CI_Lower": gap_lo,
        "Gap_CI_Upper": gap_hi,
        "Valid_Gap_Bootstraps": gap_valid,
        "Three_Year_AUROC": horizon_results.iloc[0].AUROC,
        "Five_Year_AUROC": horizon_results.iloc[1].AUROC,
        "Three_Year_Brier": horizon_results.iloc[0].Brier,
        "Five_Year_Brier": horizon_results.iloc[1].Brier,
        "IBS_1_to_5_Years": ibs,
        "KM_Baseline_IBS": baseline_ibs,
        "Mean_Oracle_Agent_C_Index": agent_metrics.C_Index.mean(),
        "Routing_Bags": len(routing),
        "Routing_Coverage": routing.Accepted.mean(),
        "Overall_Routing_Accuracy": routing.Correct.mean(),
        "Accepted_Routing_Accuracy": accepted.Correct.mean(),
        "Mean_Patches_Consulted": routing.Patches_Consulted.mean(),
        "Total_Unique_Parameters": int(
            validation_summary.Total_Unique_Parameters
        )
    }

    pd.DataFrame([overall]).to_csv(
        OUT / "Complete_Leakage_Free_Test_Performance.csv",
        index=False
    )

    comparison_columns = [
        "Final_C_Index",
        "Three_Year_AUROC",
        "Five_Year_AUROC",
        "Fairness_Gap",
        "Three_Year_Brier",
        "Five_Year_Brier"
    ]

    comparison = pd.DataFrame({
        "Metric": comparison_columns,
        "Validation": [
            validation_summary[key]
            for key in comparison_columns
        ],
        "Test": [
            overall[key]
            for key in comparison_columns
        ]
    })

    comparison.to_csv(
        OUT / "Validation_vs_Test_Performance.csv",
        index=False
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    for ax, rows, labels in [
        (
            axes[0], comparison.iloc[:3],
            ["C-index", "3Y AUROC", "5Y AUROC"]
        ),
        (
            axes[1], comparison.iloc[3:],
            ["Fairness gap", "3Y Brier", "5Y Brier"]
        )
    ]:

        rows.set_index("Metric").plot(
            kind="bar", ax=ax,
            color=["#4477AA", "#66AA88"],
            width=0.65
        )

        for container in ax.containers:

            ax.bar_label(
                container, fmt="%.3f",
                fontsize=8, padding=2
            )

        ax.set_xticklabels(labels, rotation=0)
        ax.set_xlabel("")
        ax.set_ylim(0, 1.1)
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.15)

    axes[0].set_title("Discrimination")
    axes[1].set_title("Error and disparity")

    save(fig, F3, "12_Validation_vs_Test.png")

    print("\nTEST PERFORMANCE")
    print(pd.Series(overall).to_string())

    prediction_map = test.set_index("Patient_ID")

    def calculate_gradcam(activation, gradient):

        activation = activation.detach().float()
        gradient = gradient.detach().float()

        assert activation.shape == gradient.shape
        assert activation.ndim == 4

        if activation.shape[-1] == 384:

            activation = activation.permute(0, 3, 1, 2)
            gradient = gradient.permute(0, 3, 1, 2)

        else:

            assert activation.shape[1] == 384

        channel_weights = gradient.mean(
            dim=(2, 3), keepdim=True
        )

        signed_cam = (
            channel_weights*activation
        ).sum(1)

        positive_cam = signed_cam.relu()

        positive_cam = F.interpolate(
            positive_cam[:, None],
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )[:, 0]

        maximum = positive_cam.max().item()

        normalized = (
            positive_cam/maximum
            if maximum > 1e-12
            else torch.zeros_like(positive_cam)
        )

        return (
            normalized.cpu().numpy(),
            positive_cam.cpu().numpy(),
            signed_cam.cpu().numpy()
        )

    def overlay_heatmap(image, heatmap):

        rgb = image.astype(np.float32)/255

        colored = plt.get_cmap("turbo")(
            heatmap
        )[..., :3]

        alpha = 0.65*heatmap[..., None]

        return np.clip(
            (1-alpha)*rgb+alpha*colored,
            0, 1
        )

    xai_rng = np.random.default_rng(SEED)

    cam_jobs = {}

    for stain in STAINS:

        pool = routed[
            routed.Actual_Modality.eq(stain)
            & routed.Selected_Agent.eq(stain)
        ].copy()

        if CAM_PER_STAIN is None:

            selected = pool

        else:

            n = min(CAM_PER_STAIN, len(pool))

            chosen = xai_rng.choice(
                pool.index.to_numpy(),
                size=n, replace=False
            )

            selected = pool.loc[chosen]

        cam_jobs[stain] = selected

    print(
        "\nGrad-CAM test bags selected:",
        sum(len(p) for p in cam_jobs.values())
    )

    xai_records = []
    visualizations = {s: [] for s in STAINS}

    with zipfile.ZipFile(archive_path) as archive:

        for stain in STAINS:

            selected = cam_jobs[stain]

            if selected.empty:
                continue

            agent = restore_agent(stain)

            j = STAINS.index(stain)

            target_layer = (
                agent.base.backbone.encoder.layers[2]
            )

            captured = {}

            def capture_activation(module, inputs, output):

                captured["activation"] = output

            hook = target_layer.register_forward_hook(
                capture_activation
            )

            try:

                for row_index, row in tqdm(
                    selected.iterrows(),
                    total=len(selected),
                    desc=f"Final-risk Grad-CAM: {stain}"
                ):

                    pid = str(row.Patient_ID)
                    i = patient_lookup[pid]

                    assert eligible[i]
                    assert counts[i, j] > 0

                    paths = json.loads(row.Image_Paths)

                    x, originals = read_patches(
                        archive, paths, originals=True
                    )

                    x = x.detach().requires_grad_(True)

                    valid = torch.ones(
                        (1, len(paths)),
                        dtype=torch.bool, device=DEVICE
                    )

                    captured.clear()

                    with torch.enable_grad():

                        with torch.autocast("cuda", dtype=AMP):

                            agent_risk, z, attention = agent(
                                x[None], valid
                            )

                        activation = captured["activation"]

                        assert activation.requires_grad

                        cached = torch.tensor(
                            features[i], device=DEVICE,
                            dtype=torch.float32
                        )

                        original_bag = torch.tensor(
                            bag_embeddings[(pid, stain)],
                            device=DEVICE,
                            dtype=torch.float32
                        )

                        updated_slot = cached[j] + (
                            z[0].float()-original_bag
                        )/int(counts[i, j])

                        patient_features = torch.stack([
                            updated_slot if k == j
                            else cached[k]
                            for k in range(6)
                        ])[None]

                        mask = torch.tensor(
                            available[i],
                            device=DEVICE,
                            dtype=torch.bool
                        )[None]

                        final_risk, modality_attention = fusion(
                            patient_features, mask
                        )

                        saved_risk = float(
                            prediction_map.loc[pid, "Risk"]
                        )

                        reconstructed_risk = float(
                            final_risk.detach().cpu()
                        )

                        reconstruction_error = abs(
                            reconstructed_risk-saved_risk
                        )

                        assert np.isclose(
                            saved_risk,
                            reconstructed_risk,
                            atol=0.02,
                            rtol=0.001
                        ), (
                            f"Risk mismatch for patient {pid}: "
                            f"{saved_risk} vs {reconstructed_risk}"
                        )

                        gradient = torch.autograd.grad(
                            final_risk.sum(),
                            activation,
                            retain_graph=False,
                            create_graph=False
                        )[0]

                        assert torch.isfinite(gradient).all()

                        heatmaps, raw_maps, signed_maps = (
                            calculate_gradcam(
                                activation, gradient
                            )
                        )

                    patch_attention = (
                        attention[0].detach().float().cpu().numpy()
                    )

                    saved_attention = np.asarray(
                        json.loads(row.Patch_Attention)
                    )

                    assert np.allclose(
                        patch_attention,
                        saved_attention,
                        atol=0.02
                    )

                    top = int(np.argmax(saved_attention))

                    image = originals[top]
                    heatmap = heatmaps[top]

                    overlay = overlay_heatmap(
                        image, heatmap
                    )

                    positive_response = bool(
                        raw_maps[top].max() > 1e-12
                    )

                    modality_weight = float(
                        modality_attention[0, j]
                        .detach().cpu()
                    )

                    prefix = f"{stain}_{pid}_{row_index}"

                    Image.fromarray(image).save(
                        XAI / f"{prefix}_Original.png"
                    )

                    plt.imsave(
                        XAI / f"{prefix}_Heatmap.png",
                        heatmap, cmap="turbo",
                        vmin=0, vmax=1
                    )

                    Image.fromarray(
                        np.uint8(np.round(overlay*255))
                    ).save(
                        XAI / f"{prefix}_Overlay.png"
                    )

                    np.savez_compressed(
                        XAI / f"{prefix}_GradCAM_Data.npz",
                        heatmaps=heatmaps,
                        raw_positive_cam=raw_maps,
                        signed_cam=signed_maps,
                        patch_attention=patch_attention,
                        image_paths=np.asarray(paths, dtype=str),
                        selected_patch=top
                    )

                    fig, axes = plt.subplots(
                        1, 3, figsize=(7.5, 2.8)
                    )

                    axes[0].imshow(image)

                    axes[1].imshow(
                        heatmap, cmap="turbo",
                        vmin=0, vmax=1
                    )

                    axes[2].imshow(overlay)

                    for ax, title in zip(axes, [
                        "Original image",
                        "Grad-CAM",
                        "Heatmap overlay"
                    ]):

                        ax.set_title(title)
                        ax.axis("off")

                    fig.suptitle(
                        f"{NAMES[j]} | Patient {pid} | "
                        f"Risk: {reconstructed_risk:.3f}"
                    )

                    if not positive_response:

                        axes[1].text(
                            0.5, -0.06,
                            "No positive Grad-CAM response",
                            transform=axes[1].transAxes,
                            ha="center", fontsize=8
                        )

                    save(
                        fig, XAI,
                        f"{prefix}_GradCAM_Comparison.png"
                    )

                    record = {
                        "Patient_ID": pid,
                        "Modality": stain,
                        "Image_Path": paths[top],
                        "Selected_Agent": row.Selected_Agent,
                        "Saved_Final_Risk": saved_risk,
                        "Reconstructed_Final_Risk":
                            reconstructed_risk,
                        "Risk_Reconstruction_Error":
                            reconstruction_error,
                        "Agent_Risk": float(
                            agent_risk[0].detach().float().cpu()
                        ),
                        "Patch_Attention":
                            float(patch_attention[top]),
                        "Modality_Attention": modality_weight,
                        "Survival_3Y": float(
                            prediction_map.loc[pid, "Survival_3Y"]
                        ),
                        "Survival_5Y": float(
                            prediction_map.loc[pid, "Survival_5Y"]
                        ),
                        "Positive_Gradient_Response":
                            positive_response,
                        "Heatmap_Mean": float(heatmap.mean()),
                        "Target_Layer": "encoder.layers.2",
                        "Target": "Final_Fused_Survival_Log_Risk",
                        "Original_File": f"{prefix}_Original.png",
                        "Heatmap_File": f"{prefix}_Heatmap.png",
                        "Overlay_File": f"{prefix}_Overlay.png"
                    }

                    xai_records.append(record)

                    visualizations[stain].append({
                        "image": image,
                        "heatmap": heatmap,
                        "overlay": overlay,
                        "positive": positive_response,
                        "risk": reconstructed_risk,
                        "weight": modality_weight
                    })

                    captured.clear()

                    del x, z, activation, gradient
                    del final_risk, patient_features
                    del updated_slot, attention

                    clear_memory()

            finally:

                hook.remove()

            del agent
            clear_memory()

    maximum_examples = max(
        [len(items) for items in visualizations.values()],
        default=0
    )

    for example_index in range(maximum_examples):

        items = [
            (stain, visualizations[stain][example_index])
            for stain in STAINS
            if len(visualizations[stain]) > example_index
        ]

        fig, axes = plt.subplots(
            len(items), 3,
            figsize=(6.8, 1.9*len(items)),
            squeeze=False
        )

        for i, (stain, item) in enumerate(items):

            axes[i, 0].imshow(item["image"])

            axes[i, 1].imshow(
                item["heatmap"],
                cmap="turbo",
                vmin=0, vmax=1
            )

            axes[i, 2].imshow(item["overlay"])

            for ax in axes[i]:
                ax.axis("off")

            axes[i, 0].text(
                -0.12, 0.5,
                NAMES[STAINS.index(stain)],
                transform=axes[i, 0].transAxes,
                rotation=90,
                ha="center", va="center",
                fontweight="bold",
                fontsize=10
            )

            axes[i, 2].text(
                0.5, -0.04,
                f"Risk: {item['risk']:.3f} | "
                f"Weight: {item['weight']:.3f}",
                transform=axes[i, 2].transAxes,
                ha="center", va="top",
                fontsize=7
            )

            if not item["positive"]:

                axes[i, 1].text(
                    0.5, -0.04,
                    "No positive response",
                    transform=axes[i, 1].transAxes,
                    ha="center", va="top",
                    fontsize=7
                )

        for j, title in enumerate([
            "Original image",
            "Grad-CAM heatmap",
            "Grad-CAM overlay"
        ]):

            axes[0, j].set_title(
                title, fontweight="bold", fontsize=10
            )

        fig.subplots_adjust(
            left=0.10, right=0.98,
            top=0.97, bottom=0.06,
            wspace=0.04, hspace=0.15
        )

        cax = fig.add_axes([
            0.28, 0.025, 0.44, 0.012
        ])

        colorbar = fig.colorbar(
            plt.cm.ScalarMappable(
                norm=plt.Normalize(0, 1),
                cmap="turbo"
            ),
            cax=cax,
            orientation="horizontal"
        )

        colorbar.set_label(
            "Normalized positive Grad-CAM response",
            fontsize=8
        )

        path = XAI / (
            f"Complete_Multi_Stain_GradCAM_"
            f"{example_index+1:02d}.png"
        )

        fig.savefig(
            path, dpi=DPI,
            bbox_inches="tight",
            facecolor="white"
        )

        generated_figures.append(str(path))

        plt.show()
        plt.close(fig)

    xai_report = pd.DataFrame(xai_records)

    xai_report.to_csv(
        XAI / "GradCAM_Explanation_Report.csv",
        index=False
    )

    status = {
        "model": MODEL_ID,
        "checkpoint_directory": str(EXP),
        "stage1_epoch": int(base_ckpt["epoch"]),
        "stage3_epoch": int(fusion_ckpt["epoch"]),
        "test_patients": N,
        "test_images": len(manifest),
        "predicted_patients": len(test),
        "patient_coverage": float(eligible.mean()),
        "training_validation_overlap": 0,
        "training_test_overlap": 0,
        "validation_test_overlap": 0,
        "model_parameters_updated": False,
        "test_threshold_optimization": False,
        "intentional_leakage_model_used": False,
        "synthetic_missing_modalities": False,
        "previously_accessed_holdout": True,
        "patches_per_survival_bag": PATCHES,
        "bootstrap_iterations": BOOTSTRAPS,
        "gradcam_target": "Final fused survival log-risk",
        "gradcam_layer": "encoder.layers.2",
        "gradcam_bags": len(xai_report),
        "gradcam_modalities": (
            int(xai_report.Modality.nunique())
            if len(xai_report) else 0
        ),
        "figure_dpi": DPI,
        "figures_generated": len(generated_figures)
    }

    (OUT / "Final_Test_And_XAI_Status.json").write_text(
        json.dumps(status, indent=4)
    )

    print("\n" + "="*75)
    print("LEAKAGE-FREE FINAL TEST PERFORMANCE")
    print("="*75)

    print(pd.Series(overall).to_string())

    print("\nSTAGE 1: TEST STAIN CLASSIFICATION")
    print(stain_metrics.round(4).to_string(index=False))

    print("\nSTAGE 2: ORACLE-AGENT PERFORMANCE")
    print(agent_metrics.round(4).to_string(index=False))

    print("\nSTAGE 3: SURVIVAL AND FAIRNESS")
    print(fair.round(4).to_string(index=False))

    print("\nVALIDATION VS TEST")
    print(comparison.round(4).to_string(index=False))

    print("\nNATURAL MODALITY PERFORMANCE")
    print(modality_metrics.round(4).to_string(index=False))

    print("\nGRAD-CAM RECONSTRUCTION VERIFICATION")

    if len(xai_report):

        print(xai_report[[
            "Patient_ID",
            "Modality",
            "Patch_Attention",
            "Modality_Attention",
            "Saved_Final_Risk",
            "Reconstructed_Final_Risk",
            "Risk_Reconstruction_Error",
            "Positive_Gradient_Response"
        ]].round(6).to_string(index=False))

    print("\n" + "="*75)
    print("FINAL TESTING AND EXPLAINABLE AI COMPLETED")
    print("="*75)
    print("Model: Leakage-Free Swin Transformer-Tiny")
    print("Test patients:", N)
    print("Test images indexed:", len(manifest))
    print("Predicted patients:", len(test))
    print("Patient-level overlap: 0")
    print("Retraining performed: No")
    print("Leakage experiment used: No")
    print("Artificial missing modalities: No")
    print("Grad-CAM bags explained:", len(xai_report))
    print("Figures generated:", len(generated_figures))
    print("Figure resolution: 1000 DPI")
    print("All results saved to:", OUT)
    print("="*75)

def main():
    drive.mount("/content/drive")
    evaluate_and_explain()

if __name__ == "__main__":
    main()
