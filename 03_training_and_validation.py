import matplotlib
matplotlib.use("Agg")
from google.colab import drive

def train_and_benchmark():

    import os, sys, subprocess, io, json, math, gc
    import random, shutil, hashlib, zipfile, traceback
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    from pathlib import Path
    from PIL import Image
    from google.colab import drive
    from tqdm.auto import tqdm
    from contextlib import ExitStack

    ROOT = Path("/content/drive/MyDrive/Datasets/DLBCL-Morph")
    PRE = ROOT / "Reproduction_Preprocessed_Dataset"
    OLD = ROOT / "Reproduction_Stage1_Swin_Morphology"
    OUT = ROOT / "Reproduction_Ten_Model_Three_Stage_Benchmark"
    CACHE = Path("/content/DLBCL_Reproduction_Benchmark_Cache")

    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "timm==1.0.32",
        "transformers==4.57.6",
        "safetensors"
    ])

    import timm
    import transformers
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from transformers import CLIPVisionModel, CLIPVisionConfig
    from timm.data import resolve_model_data_config
    from torch.nn.utils import parametrize
    from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    assert torch.cuda.is_available(), "Enable GPU runtime."

    DEVICE = torch.device("cuda")
    AMP = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("timm:", timm.__version__)
    print("Transformers:", transformers.__version__)

    SEED = 42

    S1_EPOCHS = 20
    S2_EPOCHS = 15
    S3_EPOCHS = 100
    PATIENCE = 20

    S1_BATCH = 8
    VAL_BATCH = 32
    SAMPLES_PER_EPOCH = 4096

    TRAIN_PATCHES = 8
    VAL_PATCHES = 16
    PATIENT_BATCH = 8

    RANK = 8
    ALPHA = 16
    EMBED = 256
    HIDDEN = 32

    LR1 = 1e-4
    LR2 = 2e-4
    LR3 = 3e-4

    FAIRNESS_WEIGHT = 0.15
    FAIRNESS_SELECTION_WEIGHT = 0.10
    COVERAGE_PENALTY = 0.25

    CONFIDENCE = 0.80
    MARGIN = 0.20
    INITIAL_ROUTE = 4
    MAX_ROUTE = 12

    DPI = 1000

    STAINS = ["HE", "CD10", "BCL6", "MUM1", "BCL2", "MYC"]

    TARGETS = [
        "ellip_area", "shortAxis", "longAxis",
        "convexity", "elogation", "Log_Nucleus_Count"
    ]

    MODELS = {
        "01_Swin_Tiny":
            "swin_tiny_patch4_window7_224.ms_in1k",

        "02_Swin_Small":
            "swin_small_patch4_window7_224.ms_in22k_ft_in1k",

        "03_Swin_Base":
            "swin_base_patch4_window7_224.ms_in22k_ft_in1k",

        "04_DeiT3_Small":
            "deit3_small_patch16_224.fb_in22k_ft_in1k",

        "05_DeiT3_Base":
            "deit3_base_patch16_224.fb_in22k_ft_in1k",

        "06_DINOv2_Small":
            "vit_small_patch14_dinov2.lvd142m",

        "07_DINOv2_Base":
            "vit_base_patch14_dinov2.lvd142m",

        "08_MAE_Base":
            "vit_base_patch16_224.mae",

        "09_CLIP_Base":
            "vit_base_patch16_clip_224.openai",

        "10_PLIP":
            "vinid/plip"
    }

    def seed_everything(seed=SEED):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    seed_everything()

    def clear_memory():
        gc.collect()
        torch.cuda.empty_cache()

    def atomic_save(obj, path):
        tmp = path.with_suffix(".tmp")
        torch.save(obj, tmp)
        tmp.replace(path)

    def load_checkpoint(path):
        return torch.load(
            path, map_location="cpu", weights_only=False
        )

    def write_json(path, data):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=4))
        tmp.replace(path)

    def trainable_count(model):
        return sum(
            p.numel() for p in model.parameters()
            if p.requires_grad
        )

    def total_count(model):
        return sum(p.numel() for p in model.parameters())

    def scaler_factory():
        return torch.amp.GradScaler(
            "cuda", enabled=AMP == torch.float16
        )

    def optimize(loss, optimizer, scaler, parameters):
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(parameters, 1.0)
        scaler.step(optimizer)
        scaler.update()

    CONFIG = {
        "models": MODELS,
        "seed": SEED,
        "stage1_epochs": S1_EPOCHS,
        "stage2_epochs": S2_EPOCHS,
        "stage3_epochs": S3_EPOCHS,
        "stage1_patches_per_epoch": SAMPLES_PER_EPOCH,
        "stage1_batch": S1_BATCH,
        "training_patches_per_bag": TRAIN_PATCHES,
        "validation_patches_per_bag": VAL_PATCHES,
        "patient_batch": PATIENT_BATCH,
        "stage3_patience": PATIENCE,
        "learning_rates": [LR1, LR2, LR3],
        "rank": RANK,
        "alpha": ALPHA,
        "embedding_dimension": EMBED,
        "hidden_dimension": HIDDEN,
        "fairness_weight": FAIRNESS_WEIGHT,
        "fairness_selection_weight": FAIRNESS_SELECTION_WEIGHT,
        "coverage_penalty": COVERAGE_PENALTY,
        "confidence_threshold": CONFIDENCE,
        "margin_threshold": MARGIN,
        "initial_routing_patches": INITIAL_ROUTE,
        "maximum_routing_patches": MAX_ROUTE,
        "synthetic_missing_modalities": False,
        "test_split_used": False,
        "timm_version": timm.__version__,
        "transformers_version": transformers.__version__
    }

    config_path = OUT / "Benchmark_Configuration.json"

    if config_path.exists():

        assert json.loads(config_path.read_text()) == CONFIG, (
            "Benchmark configuration changed. "
            "Use a new output directory for a different experiment."
        )

    else:
        write_json(config_path, CONFIG)

    meta = pd.read_csv(
        PRE / "Patient_Splits.csv",
        dtype={"PATIENT_ID": str},
        low_memory=False
    )

    manifest = pd.read_csv(
        PRE / "Image_Manifest.csv",
        dtype={"Patient_ID": str},
        low_memory=False
    )

    train_ids = set(meta.loc[
        meta.Split == "Train", "PATIENT_ID"
    ])

    val_ids = set(meta.loc[
        meta.Split == "Validation", "PATIENT_ID"
    ])

    test_ids = set(meta.loc[
        meta.Split == "Test", "PATIENT_ID"
    ])

    assert len(train_ids) == 137
    assert len(val_ids) == 29
    assert len(test_ids) == 29

    assert not train_ids & val_ids
    assert not train_ids & test_ids
    assert not val_ids & test_ids

    meta = meta[
        meta.Split.isin(["Train", "Validation"])
    ].reset_index(drop=True)

    manifest = manifest[
        manifest.Split.isin(["Train", "Validation"])
    ].copy()

    assert set(manifest.Patient_ID) == train_ids | val_ids
    assert meta.PATIENT_ID.is_unique
    assert meta.EVENT.isin([0, 1]).all()
    assert np.isfinite(meta[["OS", "AGE"]]).all().all()
    assert meta.OS.gt(0).all()

    assert manifest.Patient_ID.map(
        meta.set_index("PATIENT_ID")["Split"]
    ).eq(manifest.Split).all()

    morph = pd.read_csv(
        OLD / "Stage1_Training_Manifest.csv",
        dtype={"Patient_ID": str},
        low_memory=False
    )

    morph = morph[
        morph.Split.isin(["Train", "Validation"])
    ].copy()

    morph["Morphology_Valid"] = (
        morph.Morphology_Valid.astype(str)
        .str.lower().isin(["true", "1"])
    )

    assert not set(morph.Patient_ID) & test_ids
    assert set(morph.Image_Path) == set(manifest.Image_Path)
    assert len(morph) == len(manifest)

    for split in ["Train", "Validation"]:

        source = PRE / f"{split}_Images.zip"
        destination = CACHE / source.name

        if (
            not destination.exists()
            or destination.stat().st_size != source.stat().st_size
        ):
            print("Caching:", source.name)
            shutil.copyfile(source, destination)

    with np.load(
        OLD / "MoNuSeg_Aligned_Tiles.npz",
        allow_pickle=False
    ) as data:

        SEG_IMAGES = data["images"].copy()
        SEG_MASKS = data["masks"].copy()

    seg_splits = pd.read_csv(
        OLD / "Segmentation_Splits.csv"
    )

    seg_train = seg_splits.loc[
        seg_splits.Split == "Train", "Tile_Index"
    ].to_numpy(dtype=int)

    seg_val = seg_splits.loc[
        seg_splits.Split == "Validation", "Tile_Index"
    ].to_numpy(dtype=int)

    assert not set(seg_train) & set(seg_val)

    assert not set(
        seg_splits.loc[
            seg_splits.Split == "Train", "Patient_Group"
        ]
    ) & set(
        seg_splits.loc[
            seg_splits.Split == "Validation", "Patient_Group"
        ]
    )

    assert SEG_IMAGES.shape[1:] == (224, 224, 3)
    assert SEG_MASKS.shape[1:] == (224, 224)
    assert len(SEG_IMAGES) == len(SEG_MASKS)
    assert np.isin(SEG_MASKS, [0, 1]).all()

    print("\nDATASET VERIFICATION")
    print("Training patients:", len(train_ids))
    print("Validation patients:", len(val_ids))
    print("Reserved test patients:", len(test_ids))
    print("MoNuSeg training tiles:", len(seg_train))
    print("MoNuSeg validation tiles:", len(seg_val))
    print("Patient overlap: 0")

    class VisualBackbone(nn.Module):

        def __init__(self, model_id, pretrained):

            super().__init__()

            self.is_plip = model_id == "vinid/plip"
            self.is_swin = model_id.startswith("swin_")

            if self.is_plip:

                if pretrained:

                    self.encoder = CLIPVisionModel.from_pretrained(
                        model_id, token=False
                    )

                else:

                    config = CLIPVisionConfig.from_pretrained(
                        model_id, token=False
                    )

                    self.encoder = CLIPVisionModel(config)

                dim = self.encoder.config.hidden_size

                self.channels = [dim]*4

                mean = [0.48145466, 0.4578275, 0.40821073]
                std = [0.26862954, 0.26130258, 0.27577711]

            else:

                self.encoder = timm.create_model(
                    model_id,
                    pretrained=pretrained,
                    num_classes=0,
                    img_size=224
                )

                dim = self.encoder.num_features

                self.channels = (
                    [dim//8, dim//4, dim//2, dim]
                    if self.is_swin else [dim]*4
                )

                data_config = resolve_model_data_config(
                    self.encoder
                )

                mean = data_config["mean"]
                std = data_config["std"]

            self.register_buffer(
                "mean",
                torch.tensor(mean).reshape(1, 3, 1, 1)
            )

            self.register_buffer(
                "std",
                torch.tensor(std).reshape(1, 3, 1, 1)
            )

        def forward(self, x):

            x = (x-self.mean)/self.std

            if self.is_plip:

                output = self.encoder(
                    pixel_values=x,
                    output_hidden_states=True,
                    return_dict=True
                )

                states = output.hidden_states

                depth = len(states)-1

                indices = [
                    depth//4,
                    depth//2,
                    3*depth//4,
                    depth
                ]

                maps = []

                for i in indices:

                    tokens = states[i][:, 1:, :]

                    b, n, c = tokens.shape
                    side = math.isqrt(n)

                    assert side*side == n

                    maps.append(
                        tokens.transpose(1, 2)
                        .reshape(b, c, side, side)
                    )

            else:

                indices = (
                    [0, 1, 2, 3]
                    if self.is_swin
                    else [2, 5, 8, 11]
                )

                maps = self.encoder.forward_intermediates(
                    x,
                    indices=indices,
                    intermediates_only=True,
                    output_fmt="NCHW"
                )

            assert len(maps) == 4

            for f, c in zip(maps, self.channels):
                assert f.shape[1] == c

            return maps

    class MorphologyModel(nn.Module):

        def __init__(self, model_id, pretrained):

            super().__init__()

            self.backbone = VisualBackbone(
                model_id, pretrained
            )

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
            self.morph_head = nn.Linear(EMBED, len(TARGETS))

        def encode(self, x):

            maps = self.backbone(x)

            projected = [
                layer(f) for layer, f in zip(
                    self.lateral, maps
                )
            ]

            pooled = torch.cat([
                f.mean((2, 3)) for f in projected
            ], dim=1)

            embedding = self.shared(pooled)

            return embedding, projected

        def forward(self, x, segmentation=False):

            embedding, projected = self.encode(x)

            if segmentation:

                p = projected[-1]

                for f in reversed(projected[:-1]):

                    p = F.interpolate(
                        p, size=f.shape[-2:],
                        mode="bilinear",
                        align_corners=False
                    )+f

                logits = self.decoder(p)

                return F.interpolate(
                    logits, size=x.shape[-2:],
                    mode="bilinear",
                    align_corners=False
                )

            return (
                self.stain_head(embedding),
                self.morph_head(embedding),
                embedding
            )

    def image_tensor(image):

        return (
            torch.from_numpy(np.array(image, copy=True))
            .permute(2, 0, 1).float()/255.0
        )

    class PathologyDataset(Dataset):

        def __init__(self, frame, split):

            self.frame = frame.reset_index(drop=True)

            self.archive = zipfile.ZipFile(
                CACHE / f"{split}_Images.zip"
            )

        def __len__(self):
            return len(self.frame)

        def __getitem__(self, i):

            row = self.frame.iloc[i]

            with Image.open(io.BytesIO(
                self.archive.read(row.Image_Path)
            )) as im:

                x = image_tensor(im.convert("RGB"))

            return (
                x,
                torch.tensor(STAINS.index(row.Modality)),
                torch.tensor(
                    row[TARGETS].to_numpy(dtype=np.float32)
                ),
                torch.tensor(bool(row.Morphology_Valid))
            )

        def close(self):
            self.archive.close()

    class SegmentationDataset(Dataset):

        def __init__(self, indices):
            self.indices = indices

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, i):

            j = self.indices[i]

            return (
                image_tensor(SEG_IMAGES[j]),
                torch.from_numpy(
                    SEG_MASKS[j].copy()
                ).float().unsqueeze(0)
            )

    def read_patches(archive, paths):

        result = []

        for path in paths:

            with Image.open(io.BytesIO(
                archive.read(path)
            )) as im:

                x = image_tensor(im.convert("RGB"))

            assert x.shape == (3, 224, 224)

            result.append(x)

        return torch.stack(result)

    def deterministic_paths(paths, pid, stain, limit):

        paths = sorted(paths)

        seed = int.from_bytes(
            hashlib.sha256(
                f"{SEED}:{pid}:{stain}".encode()
            ).digest()[:8], "little"
        )

        rng = np.random.default_rng(seed)

        selected = rng.choice(
            len(paths),
            min(limit, len(paths)),
            replace=False
        )

        return [paths[k] for k in selected]

    def cindex(time, event, risk):

        t = np.asarray(time)
        e = np.asarray(event)
        r = np.asarray(risk)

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

    def evaluate_survival(frame):

        result = {
            "C_Index": cindex(
                frame.OS, frame.Event, frame.Risk
            )
        }

        for group, name in [
            (0, "Young_C_Index"),
            (1, "Older_C_Index")
        ]:

            p = frame[frame.Age_Group == group]

            result[name] = cindex(
                p.OS, p.Event, p.Risk
            )

        result["Fairness_Gap"] = abs(
            result["Young_C_Index"]-
            result["Older_C_Index"]
        )

        return result

    def selection_score(metrics, coverage=1.0):

        c = metrics["C_Index"]
        gap = metrics["Fairness_Gap"]

        if not np.isfinite(c):
            return -np.inf

        if not np.isfinite(gap):
            gap = 1.0

        return (
            c
            - FAIRNESS_SELECTION_WEIGHT*gap
            - COVERAGE_PENALTY*(1-coverage)
        )

    def pairwise_losses(risk, time, event, age):

        risk = risk.float()

        comparable = (
            (time[:, None] < time[None, :])
            & (event[:, None] == 1)
        )

        margin = risk[:, None]-risk[None, :]

        rank = (
            F.softplus(-margin[comparable]).mean()
            if comparable.any() else risk.sum()*0
        )

        group_scores = []

        for group in [0, 1]:

            pairs = (
                comparable
                & (age[:, None] == group)
                & (age[None, :] == group)
            )

            if pairs.any():

                group_scores.append(
                    margin[pairs].sigmoid().mean()
                )

        fairness = (
            (group_scores[0]-group_scores[1]).abs()
            if len(group_scores) == 2
            else risk.sum()*0
        )

        return rank, fairness

    def cox_loss(risk, time, event):

        event = event.bool()

        assert event.any()

        risk_set = time[None, :] >= time[:, None]

        expanded = risk[None, :].expand(
            len(risk), len(risk)
        )

        denominator = torch.logsumexp(
            expanded.masked_fill(
                ~risk_set, float("-inf")
            ),
            dim=1
        )

        return -(risk[event]-denominator[event]).mean()

    def train_stage1(model_id, folder):

        folder.mkdir(parents=True, exist_ok=True)

        BEST = folder / "Best_Model.pt"
        LAST = folder / "Last_Checkpoint.pt"
        DONE = folder / "Completed.json"

        if DONE.exists():

            assert BEST.exists()

            print("Stage 1 already completed.")

            return load_checkpoint(BEST)["metrics"]

        seed_everything()

        model = MorphologyModel(
            model_id,
            pretrained=not LAST.exists()
        ).to(DEVICE)

        parameters = list(model.parameters())

        optimizer = torch.optim.AdamW([
            {
                "params": model.backbone.parameters(),
                "lr": LR1*0.2
            },
            {
                "params": [
                    p for n, p in model.named_parameters()
                    if not n.startswith("backbone.")
                ],
                "lr": LR1
            }
        ], weight_decay=1e-4)

        scaler = scaler_factory()

        history = []
        start = 1
        best_score = -np.inf

        if LAST.exists():

            saved = load_checkpoint(LAST)

            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            scaler.load_state_dict(saved["scaler"])

            history = saved["history"]
            start = saved["epoch"]+1
            best_score = saved["best_score"]

            print("Resuming Stage 1 from epoch:", start)

            del saved

        train_frame = morph[
            morph.Split == "Train"
        ].reset_index(drop=True)

        val_frame = morph[
            morph.Split == "Validation"
        ].reset_index(drop=True)

        patient_patch_counts = train_frame.groupby([
            "Modality", "Patient_ID"
        ]).Patient_ID.transform("size")

        modality_patient_counts = train_frame.groupby(
            "Modality"
        ).Patient_ID.nunique()

        sample_weights = 1.0/(
            patient_patch_counts.to_numpy()
            * train_frame.Modality.map(
                modality_patient_counts
            ).to_numpy()
        )

        train_data = PathologyDataset(train_frame, "Train")
        val_data = PathologyDataset(val_frame, "Validation")

        seg_train_data = SegmentationDataset(seg_train)
        seg_val_data = SegmentationDataset(seg_val)

        val_loader = DataLoader(
            val_data, batch_size=VAL_BATCH,
            shuffle=False, num_workers=0
        )

        seg_val_loader = DataLoader(
            seg_val_data, batch_size=VAL_BATCH,
            shuffle=False, num_workers=0
        )

        try:

            for epoch in range(start, S1_EPOCHS+1):

                seed_everything(SEED+epoch)

                sampler = WeightedRandomSampler(
                    sample_weights,
                    SAMPLES_PER_EPOCH,
                    replacement=True,
                    generator=torch.Generator().manual_seed(
                        SEED+epoch
                    )
                )

                loader = DataLoader(
                    train_data,
                    batch_size=S1_BATCH,
                    sampler=sampler,
                    num_workers=0
                )

                seg_loader = DataLoader(
                    seg_train_data,
                    batch_size=S1_BATCH,
                    shuffle=True, num_workers=0,
                    generator=torch.Generator().manual_seed(
                        SEED+1000+epoch
                    )
                )

                seg_iterator = iter(seg_loader)

                model.train()

                stain_losses, morph_losses, seg_losses = [], [], []

                progress = tqdm(
                    loader,
                    desc=f"Stage 1 | Epoch {epoch}/{S1_EPOCHS}",
                    leave=False
                )

                for step, (x, y, target, valid) in enumerate(progress):

                    x = x.to(DEVICE)
                    y = y.to(DEVICE)
                    target = target.to(DEVICE)
                    valid = valid.to(DEVICE)

                    with torch.autocast("cuda", dtype=AMP):

                        logits, predicted, _ = model(x)

                        stain_loss = F.cross_entropy(
                            logits, y
                        )

                        morphology_loss = (
                            F.smooth_l1_loss(
                                predicted[valid],
                                target[valid]
                            )
                            if valid.any()
                            else predicted.sum()*0
                        )

                        loss = stain_loss+0.5*morphology_loss

                    optimize(
                        loss, optimizer, scaler, parameters
                    )

                    stain_losses.append(stain_loss.item())
                    morph_losses.append(morphology_loss.item())

                    if step % 4 == 0:

                        try:
                            sx, sy = next(seg_iterator)
                        except StopIteration:
                            seg_iterator = iter(seg_loader)
                            sx, sy = next(seg_iterator)

                        sx, sy = sx.to(DEVICE), sy.to(DEVICE)

                        with torch.autocast("cuda", dtype=AMP):

                            logits = model(
                                sx, segmentation=True
                            )

                            bce = F.binary_cross_entropy_with_logits(
                                logits, sy
                            )

                            probs = logits.float().sigmoid()

                            intersection = (
                                probs*sy
                            ).sum((1, 2, 3))

                            dice = (
                                2*intersection+1e-6
                            )/(
                                probs.sum((1, 2, 3))
                                + sy.sum((1, 2, 3))
                                + 1e-6
                            )

                            seg_loss = bce+1-dice.mean()

                        optimize(
                            seg_loss, optimizer,
                            scaler, parameters
                        )

                        seg_losses.append(seg_loss.item())

                    progress.set_postfix(
                        Stain=f"{np.mean(stain_losses):.3f}"
                    )

                model.eval()

                true, pred = [], []
                morph_error = []

                with torch.inference_mode():

                    for x, y, target, valid in val_loader:

                        with torch.autocast("cuda", dtype=AMP):

                            logits, predicted, _ = model(
                                x.to(DEVICE)
                            )

                        true.extend(y.numpy())

                        pred.extend(
                            logits.argmax(1).cpu().numpy()
                        )

                        if valid.any():

                            morph_error.extend(
                                (
                                    predicted.float().cpu()[valid]
                                    -target[valid]
                                ).abs().numpy().ravel()
                            )

                    dice_values, iou_values = [], []

                    for x, gt in seg_val_loader:

                        with torch.autocast("cuda", dtype=AMP):

                            p = model(
                                x.to(DEVICE),
                                segmentation=True
                            )

                        p = p.float().sigmoid().cpu() > 0.5
                        gt = gt.bool()

                        tp = (p & gt).sum((1, 2, 3)).float()
                        union = (p | gt).sum((1, 2, 3)).float()

                        denom = (
                            p.sum((1, 2, 3))
                            +gt.sum((1, 2, 3))
                        ).float()

                        dice_values.extend(
                            ((2*tp+1e-6)/(denom+1e-6)).numpy()
                        )

                        iou_values.extend(
                            ((tp+1e-6)/(union+1e-6)).numpy()
                        )

                result = {
                    "Epoch": epoch,
                    "Train_Stain_Loss": float(np.mean(stain_losses)),
                    "Train_Morphology_Loss": float(np.mean(morph_losses)),
                    "Train_Segmentation_Loss": float(np.mean(seg_losses)),
                    "Stain_Accuracy": accuracy_score(true, pred),
                    "Stain_Macro_F1": f1_score(
                        true, pred, average="macro",
                        labels=np.arange(6),
                        zero_division=0
                    ),
                    "Morphology_MAE": float(np.mean(morph_error)),
                    "Segmentation_Dice": float(np.mean(dice_values)),
                    "Segmentation_IoU": float(np.mean(iou_values)),
                    "Total_Parameters": total_count(model),
                    "Trainable_Parameters": trainable_count(model)
                }

                score = (
                    0.4*result["Stain_Macro_F1"]
                    +0.4*result["Segmentation_Dice"]
                    +0.2/(1+result["Morphology_MAE"])
                )

                result["Selection_Score"] = score
                history.append(result)

                if score > best_score:

                    best_score = score

                    atomic_save({
                        "model": model.state_dict(),
                        "epoch": epoch,
                        "model_id": model_id,
                        "metrics": result
                    }, BEST)

                atomic_save({
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "epoch": epoch,
                    "best_score": best_score,
                    "history": history
                }, LAST)

                pd.DataFrame(history).to_csv(
                    folder / "Training_History.csv",
                    index=False
                )

                print(
                    f"Stage 1 | Epoch {epoch:02d} | "
                    f"Accuracy={result['Stain_Accuracy']:.4f} | "
                    f"Dice={result['Segmentation_Dice']:.4f} | "
                    f"Morph MAE={result['Morphology_MAE']:.4f}"
                )

        finally:

            train_data.close()
            val_data.close()

        best = load_checkpoint(BEST)["metrics"]

        write_json(DONE, {"completed": True})

        if LAST.exists():
            LAST.unlink()

        del model, optimizer, scaler, parameters
        clear_memory()

        return best

    class LoRAWeight(nn.Module):

        def __init__(self, weight):

            super().__init__()

            out_dim, in_dim = weight.shape

            self.A = nn.Parameter(
                torch.empty(RANK, in_dim)
            )

            self.B = nn.Parameter(
                torch.zeros(out_dim, RANK)
            )

            nn.init.kaiming_uniform_(
                self.A, a=math.sqrt(5)
            )

            self.scale = ALPHA/RANK

        def forward(self, weight):

            return weight+self.scale*(self.B @ self.A)

    def inject_lora(backbone):

        candidates = []

        for name, layer in backbone.named_modules():

            if not isinstance(layer, nn.Linear):
                continue

            if name.endswith((
                "attn.qkv", "attn.proj",
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.out_proj"
            )):

                candidates.append((name, layer))

        groups = list(dict.fromkeys([
            name.rsplit(".", 1)[0]
            for name, _ in candidates
        ]))

        selected = set(groups[-2:])

        assert len(selected) == 2, (
            "Expected two supported attention blocks."
        )

        names = []

        for name, layer in candidates:

            if name.rsplit(".", 1)[0] in selected:

                parametrize.register_parametrization(
                    layer, "weight",
                    LoRAWeight(layer.weight)
                )

                layer.parametrizations.weight.original.requires_grad_(
                    False
                )

                names.append(name)

        assert names

        return names

    class FairLoRAAgent(nn.Module):

        def __init__(self, base):

            super().__init__()

            self.base = base
            self.base.requires_grad_(False)

            self.lora_layers = inject_lora(
                self.base.backbone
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
                * torch.sigmoid(self.attention_u(z))
            ).squeeze(-1)

            weights = scores.masked_fill(
                ~valid, float("-inf")
            ).softmax(1)

            representation = (
                weights.unsqueeze(-1)*z
            ).sum(1)

            risk = self.risk_head(
                representation
            ).squeeze(-1)

            return risk, representation, weights

    def adapter_state(model):

        return {
            n: p.detach().cpu().clone()
            for n, p in model.named_parameters()
            if p.requires_grad
        }

    def restore_adapters(model, state):

        parameters = {
            n: p for n, p in model.named_parameters()
            if p.requires_grad
        }

        assert set(parameters) == set(state)

        with torch.no_grad():

            for n, p in parameters.items():
                p.copy_(state[n])

    def build_base(model_id, stage1):

        base = MorphologyModel(
            model_id, pretrained=False
        )

        saved = load_checkpoint(
            stage1 / "Best_Model.pt"
        )

        base.load_state_dict(saved["model"])

        return base

    class PatientBags(Dataset):

        def __init__(self, stain, split, patches):

            self.stain = stain
            self.split = split
            self.patches = patches

            self.archive = zipfile.ZipFile(
                CACHE / f"{split}_Images.zip"
            )

            frame = manifest[
                manifest.Split.eq(split)
                & manifest.Modality.eq(stain)
            ]

            self.items = []

            for pid, p in frame.groupby("Patient_ID"):

                for column in ["OS", "Event", "Age"]:
                    assert p[column].nunique() == 1

                self.items.append({
                    "pid": pid,
                    "paths": sorted(p.Image_Path.tolist()),
                    "time": float(p.OS.iloc[0]),
                    "event": int(p.Event.iloc[0]),
                    "age": int(p.Age.iloc[0] >= 60)
                })

        def __len__(self):
            return len(self.items)

        def __getitem__(self, index):

            row = self.items[index]

            if self.split == "Train":

                rng = np.random.default_rng(
                    np.random.randint(0, 2**31)
                )

                chosen = rng.choice(
                    len(row["paths"]),
                    min(self.patches, len(row["paths"])),
                    replace=False
                )

                paths = [row["paths"][i] for i in chosen]

            else:

                paths = deterministic_paths(
                    row["paths"], row["pid"],
                    self.stain, self.patches
                )

            images = read_patches(self.archive, paths)

            x = torch.zeros(
                self.patches, 3, 224, 224
            )

            valid = torch.zeros(
                self.patches, dtype=torch.bool
            )

            x[:len(paths)] = images
            valid[:len(paths)] = True

            return (
                x, valid, row["time"],
                row["event"], row["age"], row["pid"]
            )

        def close(self):
            self.archive.close()

    class BalancedPatientSampler:

        def __init__(self, dataset, epoch):

            self.groups = []

            for age in [0, 1]:
                for event in [0, 1]:

                    ids = [
                        i for i, row in enumerate(dataset.items)
                        if row["age"] == age
                        and row["event"] == event
                    ]

                    if ids:
                        self.groups.append(ids)

            self.steps = math.ceil(
                len(dataset)/PATIENT_BATCH
            )

            self.epoch = epoch

        def __len__(self):
            return self.steps

        def __iter__(self):

            rng = np.random.default_rng(
                SEED+self.epoch
            )

            for _ in range(self.steps):

                batch = []

                for group in self.groups:

                    k = PATIENT_BATCH//len(self.groups)

                    selected = rng.choice(
                        group, k, replace=len(group)<k
                    )

                    batch.extend(selected.tolist())

                while len(batch) < PATIENT_BATCH:

                    group = self.groups[
                        rng.integers(len(self.groups))
                    ]

                    batch.append(int(rng.choice(group)))

                rng.shuffle(batch)

                yield batch

    def train_stage2(model_id, stage1, folder):

        folder.mkdir(parents=True, exist_ok=True)

        results = []

        for stain in STAINS:

            seed_everything()

            agent_dir = folder / f"{stain}_Agent"

            agent_dir.mkdir(parents=True, exist_ok=True)

            BEST = agent_dir / "Best_Agent.pt"
            LAST = agent_dir / "Last_Checkpoint.pt"
            DONE = agent_dir / "Completed.json"

            if DONE.exists():

                results.append(
                    load_checkpoint(BEST)["metrics"]
                )

                print(stain, "agent already completed.")

                continue

            model = FairLoRAAgent(
                build_base(model_id, stage1)
            ).to(DEVICE)

            params = [
                p for p in model.parameters()
                if p.requires_grad
            ]

            optimizer = torch.optim.AdamW(
                params, lr=LR2, weight_decay=2e-4
            )

            scaler = scaler_factory()

            train = PatientBags(
                stain, "Train", TRAIN_PATCHES
            )

            val = PatientBags(
                stain, "Validation", VAL_PATCHES
            )

            val_loader = DataLoader(
                val, batch_size=2,
                shuffle=False, num_workers=0
            )

            history = []
            start = 1
            best_score = -np.inf

            if LAST.exists():

                saved = load_checkpoint(LAST)

                restore_adapters(model, saved["adapters"])

                optimizer.load_state_dict(saved["optimizer"])
                scaler.load_state_dict(saved["scaler"])

                history = saved["history"]
                start = saved["epoch"]+1
                best_score = saved["best_score"]

                del saved

            try:

                for epoch in range(start, S2_EPOCHS+1):

                    seed_everything(SEED+epoch)

                    loader = DataLoader(
                        train,
                        batch_sampler=BalancedPatientSampler(
                            train, epoch
                        ),
                        num_workers=0
                    )

                    model.train()
                    model.base.eval()

                    losses, ranking_losses, fair_losses = [], [], []

                    progress = tqdm(
                        loader,
                        desc=f"Stage 2 {stain} | {epoch}/{S2_EPOCHS}",
                        leave=False
                    )

                    for x, valid, time, event, age, _ in progress:

                        with torch.autocast("cuda", dtype=AMP):

                            risk, _, _ = model(
                                x.to(DEVICE),
                                valid.to(DEVICE)
                            )

                            ranking, fairness = pairwise_losses(
                                risk,
                                time.to(DEVICE),
                                event.to(DEVICE),
                                age.to(DEVICE)
                            )

                            loss = (
                                ranking
                                +FAIRNESS_WEIGHT*fairness
                            )

                        optimize(
                            loss, optimizer, scaler, params
                        )

                        losses.append(loss.item())
                        ranking_losses.append(ranking.item())
                        fair_losses.append(fairness.item())

                    model.eval()

                    records = []

                    with torch.inference_mode():

                        for x, valid, time, event, age, pid in val_loader:

                            with torch.autocast("cuda", dtype=AMP):

                                risk, _, _ = model(
                                    x.to(DEVICE),
                                    valid.to(DEVICE)
                                )

                            for i, patient in enumerate(pid):

                                records.append({
                                    "Patient_ID": patient,
                                    "OS": float(time[i]),
                                    "Event": int(event[i]),
                                    "Age_Group": int(age[i]),
                                    "Risk": float(risk[i].float().cpu())
                                })

                    predictions = pd.DataFrame(records)

                    metrics = evaluate_survival(predictions)

                    score = selection_score(metrics)

                    result = {
                        "Agent": stain,
                        "Epoch": epoch,
                        "Train_Loss": float(np.mean(losses)),
                        "Ranking_Loss": float(np.mean(ranking_losses)),
                        "Fairness_Loss": float(np.mean(fair_losses)),
                        "Training_Patients": len(train),
                        "Validation_Patients": len(val),
                        "Validation_Events": int(predictions.Event.sum()),
                        "Total_Parameters": total_count(model),
                        "Trainable_Parameters": trainable_count(model),
                        **metrics,
                        "Selection_Score": score
                    }

                    history.append(result)

                    if score > best_score:

                        best_score = score

                        atomic_save({
                            "adapters": adapter_state(model),
                            "epoch": epoch,
                            "stain": stain,
                            "model_id": model_id,
                            "lora_layers": model.lora_layers,
                            "metrics": result
                        }, BEST)

                        predictions.to_csv(
                            agent_dir / "Validation_Predictions.csv",
                            index=False
                        )

                    atomic_save({
                        "adapters": adapter_state(model),
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(),
                        "epoch": epoch,
                        "best_score": best_score,
                        "history": history
                    }, LAST)

                    pd.DataFrame(history).to_csv(
                        agent_dir / "Training_History.csv",
                        index=False
                    )

                    print(
                        f"{stain} | Epoch {epoch:02d} | "
                        f"C-index={metrics['C_Index']:.4f} | "
                        f"Gap={metrics['Fairness_Gap']:.4f}"
                    )

            finally:

                train.close()
                val.close()

            results.append(
                load_checkpoint(BEST)["metrics"]
            )

            write_json(DONE, {"completed": True})

            if LAST.exists():
                LAST.unlink()

            del model, optimizer, scaler, params
            clear_memory()

        summary = pd.DataFrame(results)

        summary.to_csv(
            folder / "Agent_Performance_Summary.csv",
            index=False
        )

        return summary

    def assess_routing(probabilities):

        p = probabilities.mean(0)

        order = np.argsort(p)[::-1]

        confidence = float(p[order[0]])
        margin = float(p[order[0]]-p[order[1]])

        accepted = (
            confidence >= CONFIDENCE
            and margin >= MARGIN
        )

        return STAINS[order[0]], confidence, accepted

    def extract_embeddings(model_id, stage1, stage2, folder):

        folder.mkdir(parents=True, exist_ok=True)

        FILE = folder / "Patient_Embeddings.npz"
        DONE = folder / "Extraction_Completed.json"

        if DONE.exists() and FILE.exists():

            with np.load(FILE, allow_pickle=False) as data:
                return {k: data[k].copy() for k in data.files}

        router = build_base(
            model_id, stage1
        ).requires_grad_(False).to(DEVICE).eval()

        N = len(meta)

        lookup = {
            pid: i for i, pid in enumerate(meta.PATIENT_ID)
        }

        embeddings = np.zeros(
            (N, 6, EMBED), dtype=np.float32
        )

        natural = np.zeros((N, 6), dtype=bool)
        counts = np.zeros((N, 6), dtype=np.int32)

        jobs = {s: [] for s in STAINS}

        routing_records, agent_records = [], []

        with ExitStack() as stack:

            archives = {
                split: stack.enter_context(
                    zipfile.ZipFile(
                        CACHE / f"{split}_Images.zip"
                    )
                )
                for split in ["Train", "Validation"]
            }

            grouped = manifest.groupby([
                "Patient_ID", "Modality"
            ])

            for (pid, actual), p in tqdm(
                grouped, desc="Live agentic routing"
            ):

                i = lookup[pid]
                split = p.Split.iloc[0]

                natural[i, STAINS.index(actual)] = True

                paths = deterministic_paths(
                    p.Image_Path.tolist(),
                    pid, actual, VAL_PATCHES
                )

                archive = archives[split]

                def classify(selected_paths):

                    x = read_patches(
                        archive, selected_paths
                    ).to(DEVICE)

                    with torch.inference_mode():

                        with torch.autocast("cuda", dtype=AMP):

                            logits, _, _ = router(x)

                    return logits.float().softmax(1).cpu().numpy()

                used = min(INITIAL_ROUTE, len(paths))

                evidence = classify(paths[:used])

                selected, confidence, accepted = assess_routing(
                    evidence
                )

                action = "Direct_Routing"

                if not accepted:

                    limit = min(MAX_ROUTE, len(paths))

                    if limit > used:

                        evidence = np.concatenate([
                            evidence,
                            classify(paths[used:limit])
                        ])

                        used = limit

                        selected, confidence, accepted = assess_routing(
                            evidence
                        )

                        action = "Reanalysis"

                if not accepted:
                    action = "Abstained"
                    selected = None

                routing_records.append({
                    "Patient_ID": pid,
                    "Split": split,
                    "Actual_Modality": actual,
                    "Selected_Agent": selected or "Abstained",
                    "Confidence": confidence,
                    "Action": action,
                    "Accepted": accepted,
                    "Correct": selected == actual,
                    "Patches_Consulted": used,
                    "Image_Paths": json.dumps(paths)
                })

                if accepted:

                    jobs[selected].append({
                        "pid": pid,
                        "index": i,
                        "split": split,
                        "actual": actual,
                        "paths": paths
                    })

            del router
            clear_memory()

            routing = pd.DataFrame(routing_records)

            routing.to_csv(
                folder / "Live_Agentic_Routing.csv",
                index=False
            )

            for j, stain in enumerate(STAINS):

                agent = FairLoRAAgent(
                    build_base(model_id, stage1)
                )

                saved = load_checkpoint(
                    stage2 / f"{stain}_Agent/Best_Agent.pt"
                )

                restore_adapters(
                    agent, saved["adapters"]
                )

                agent = agent.requires_grad_(False).to(DEVICE).eval()

                with torch.inference_mode():

                    for job in tqdm(
                        jobs[stain],
                        desc=f"Extracting {stain} embeddings",
                        leave=False
                    ):

                        x = read_patches(
                            archives[job["split"]],
                            job["paths"]
                        )[None].to(DEVICE)

                        valid = torch.ones(
                            (1, x.shape[1]),
                            dtype=torch.bool,
                            device=DEVICE
                        )

                        with torch.autocast("cuda", dtype=AMP):

                            risk, z, attention = agent(x, valid)

                        i = job["index"]

                        embeddings[i, j] += (
                            z[0].float().cpu().numpy()
                        )

                        counts[i, j] += 1

                        agent_records.append({
                            "Patient_ID": job["pid"],
                            "Split": job["split"],
                            "Actual_Modality": job["actual"],
                            "Selected_Agent": stain,
                            "Risk": float(risk[0].float().cpu()),
                            "Patch_Attention": json.dumps(
                                attention[0].float().cpu().tolist()
                            ),
                            "Image_Paths": json.dumps(job["paths"])
                        })

                del agent, saved
                clear_memory()

        embeddings /= np.maximum(
            counts[..., None], 1
        )

        available = counts > 0

        assert np.isfinite(embeddings).all()

        result = {
            "patient_ids": meta.PATIENT_ID.to_numpy(dtype=str),
            "splits": meta.Split.to_numpy(dtype=str),
            "embeddings": embeddings,
            "available_mask": available,
            "natural_mask": natural,
            "time": meta.OS.to_numpy(dtype=float),
            "event": meta.EVENT.to_numpy(dtype=int),
            "age": meta.AGE.to_numpy(dtype=float)
        }

        np.savez_compressed(FILE, **result)

        pd.DataFrame(agent_records).to_csv(
            folder / "Routed_Agent_Predictions.csv",
            index=False
        )

        write_json(DONE, {"completed": True})

        return result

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

            nn.init.normal_(
                self.modality_embedding, std=0.02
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

            return self.risk_head(fused).squeeze(-1), weights

    def survival_metrics(train, val):

        t = train.OS.to_numpy()
        e = train.Event.to_numpy()
        r = train.Risk.to_numpy(dtype=np.float64)

        center = r.mean()
        rr = np.exp(r-center)

        event_times = np.unique(t[e == 1])

        increments = [
            ((t == u) & (e == 1)).sum()/rr[t >= u].sum()
            for u in event_times
        ]

        hazard = np.cumsum(increments)

        censor_times = np.unique(t)
        censor_survival = []
        g = 1.0

        for u in censor_times:

            g *= 1-(
                ((t == u) & (e == 0)).sum()/(t >= u).sum()
            )

            censor_survival.append(g)

        censor_survival = np.asarray(censor_survival)

        def step(times, values, query, side, initial):

            i = np.searchsorted(
                times, np.asarray(query), side=side
            )-1

            return np.where(
                i >= 0, values[np.maximum(i, 0)], initial
            )

        records = []

        for horizon in [3.0, 5.0]:

            h = step(
                event_times, hazard,
                horizon, "right", 0
            )

            for p in [train, val]:

                p[f"Survival_{int(horizon)}Y"] = np.exp(
                    -h*np.exp(p.Risk.to_numpy()-center)
                )

            vt = val.OS.to_numpy()
            ve = val.Event.to_numpy()

            cases = (vt <= horizon) & (ve == 1)
            controls = vt > horizon

            case_g = step(
                censor_times, censor_survival,
                vt[cases], "left", 1
            )

            control_g = float(step(
                censor_times, censor_survival,
                horizon, "right", 1
            ))

            auc_value = np.nan
            brier = np.nan

            if (
                horizon < t.max()
                and horizon < vt.max()
                and control_g > 0
                and np.all(case_g > 0)
            ):

                s = val[f"Survival_{int(horizon)}Y"].to_numpy()

                brier = (
                    np.sum(s[cases]**2/case_g)
                    +np.sum((1-s[controls])**2/control_g)
                )/len(val)

                if cases.any() and controls.any():

                    labels = np.r_[
                        np.ones(cases.sum()),
                        np.zeros(controls.sum())
                    ]

                    scores = np.r_[
                        val.Risk.to_numpy()[cases],
                        val.Risk.to_numpy()[controls]
                    ]

                    weights = np.r_[
                        1/case_g,
                        np.full(
                            controls.sum(), 1/control_g
                        )
                    ]

                    auc_value = roc_auc_score(
                        labels, scores,
                        sample_weight=weights
                    )

            records.append({
                "Horizon": horizon,
                "Cases": int(cases.sum()),
                "Controls": int(controls.sum()),
                "AUROC": auc_value,
                "Brier": brier
            })

        baseline = {
            "risk_center": float(center),
            "risk_threshold": float(train.Risk.median()),
            "baseline_event_times": event_times.tolist(),
            "baseline_cumulative_hazard": hazard.tolist(),
            "maximum_training_followup": float(t.max())
        }

        return pd.DataFrame(records), baseline

    def train_stage3(data, folder):

        folder.mkdir(parents=True, exist_ok=True)

        BEST = folder / "Best_Fusion_Model.pt"
        LAST = folder / "Last_Checkpoint.pt"
        DONE = folder / "Completed.json"

        if DONE.exists():

            return pd.read_csv(
                folder / "Performance.csv"
            ).iloc[0].to_dict()

        eligible = data["available_mask"].any(1)

        tr_idx = np.flatnonzero(
            (data["splits"] == "Train") & eligible
        )

        va_idx = np.flatnonzero(
            (data["splits"] == "Validation") & eligible
        )

        assert len(tr_idx) > 0 and len(va_idx) > 0

        coverage = len(va_idx)/len(val_ids)

        def tensors(idx):

            return (
                torch.tensor(
                    data["embeddings"][idx], device=DEVICE
                ),
                torch.tensor(
                    data["available_mask"][idx], device=DEVICE
                ),
                torch.tensor(
                    data["time"][idx],
                    dtype=torch.float32, device=DEVICE
                ),
                torch.tensor(
                    data["event"][idx], device=DEVICE
                ),
                torch.tensor(
                    (data["age"][idx] >= 60).astype(int),
                    device=DEVICE
                )
            )

        tx, tm, tt, te, ta = tensors(tr_idx)
        vx, vm, vt, ve, va = tensors(va_idx)

        assert te.sum() > 0 and ve.sum() > 0

        seed_everything()

        model = AdaptiveFusion().to(DEVICE)

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=LR3,
            weight_decay=1e-3
        )

        history = []
        start = 1
        best_score = -np.inf
        stale = 0

        if LAST.exists():

            saved = load_checkpoint(LAST)

            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])

            history = saved["history"]
            start = saved["epoch"]+1
            best_score = saved["best_score"]
            stale = saved["stale"]

            del saved

        def prediction_frame(idx, risk, weights):

            risk = risk.detach().cpu().numpy()
            weights = weights.detach().cpu().numpy()

            assert np.allclose(
                weights.sum(1), 1, atol=1e-6
            )

            assert np.allclose(
                weights[~data["available_mask"][idx]], 0
            )

            p = pd.DataFrame({
                "Patient_ID": data["patient_ids"][idx],
                "OS": data["time"][idx],
                "Event": data["event"][idx],
                "Age": data["age"][idx],
                "Age_Group": (
                    data["age"][idx] >= 60
                ).astype(int),
                "Risk": risk,
                "Natural_Modality_Count":
                    data["natural_mask"][idx].sum(1),
                "Routed_Modality_Count":
                    data["available_mask"][idx].sum(1)
            })

            for j, stain in enumerate(STAINS):

                p[f"Weight_{stain}"] = weights[:, j]

                p[f"Available_{stain}"] = (
                    data["available_mask"][idx, j]
                )

            return p

        progress = tqdm(
            range(start, S3_EPOCHS+1),
            desc="Stage 3 fusion training"
        )

        for epoch in progress:

            if stale >= PATIENCE:
                break

            seed_everything(SEED+epoch)

            model.train()
            optimizer.zero_grad(set_to_none=True)

            risk, _ = model(tx, tm)

            cox = cox_loss(risk, tt, te)

            _, fairness = pairwise_losses(
                risk, tt, te, ta
            )

            loss = cox+FAIRNESS_WEIGHT*fairness

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()

            model.eval()

            with torch.inference_mode():

                vr, vw = model(vx, vm)
                tr, tw = model(tx, tm)

                validation_loss = cox_loss(
                    vr, vt, ve
                ).item()

            vp = prediction_frame(va_idx, vr, vw)
            tp = prediction_frame(tr_idx, tr, tw)

            metrics = evaluate_survival(vp)

            score = selection_score(metrics, coverage)

            result = {
                "Epoch": epoch,
                "Train_Loss": loss.item(),
                "Train_Cox_Loss": cox.item(),
                "Train_Fairness_Loss": fairness.item(),
                "Validation_Cox_Loss": validation_loss,
                "Train_C_Index": evaluate_survival(tp)["C_Index"],
                **metrics,
                "Patient_Coverage": coverage,
                "Selection_Score": score
            }

            history.append(result)

            if score > best_score+1e-6:

                best_score = score
                stale = 0

                atomic_save({
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "metrics": result
                }, BEST)

            else:
                stale += 1

            atomic_save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "best_score": best_score,
                "stale": stale,
                "history": history
            }, LAST)

            pd.DataFrame(history).to_csv(
                folder / "Training_History.csv",
                index=False
            )

            progress.set_postfix(
                C=f"{metrics['C_Index']:.4f}",
                Gap=f"{metrics['Fairness_Gap']:.4f}"
            )

        best = load_checkpoint(BEST)

        model.load_state_dict(best["model"])
        model.eval()

        with torch.inference_mode():

            tr, tw = model(tx, tm)
            vr, vw = model(vx, vm)

        tp = prediction_frame(tr_idx, tr, tw)
        vp = prediction_frame(va_idx, vr, vw)

        horizons, baseline = survival_metrics(tp, vp)

        for p in [tp, vp]:

            p["Risk_Group"] = np.where(
                p.Risk >= baseline["risk_threshold"],
                "High Risk", "Low Risk"
            )

        tp.to_csv(
            folder / "Training_Survival_Predictions.csv",
            index=False
        )

        vp.to_csv(
            folder / "Validation_Survival_Predictions.csv",
            index=False
        )

        horizons.to_csv(
            folder / "Time_Dependent_Metrics.csv",
            index=False
        )

        coverage_report = pd.DataFrame({
            "Patient_ID": data["patient_ids"],
            "Split": data["splits"],
            "Prediction_Available": eligible,
            "Natural_Modality_Count":
                data["natural_mask"].sum(1),
            "Routed_Modality_Count":
                data["available_mask"].sum(1)
        })

        coverage_report.to_csv(
            folder / "Patient_Coverage.csv",
            index=False
        )

        metrics = evaluate_survival(vp)

        result = {
            "Best_Epoch": best["epoch"],
            "Training_Patients": len(tp),
            "Validation_Patients": len(vp),
            "Validation_Events": int(vp.Event.sum()),
            "Patient_Coverage": coverage,
            **metrics,
            "Three_Year_AUROC": horizons.iloc[0].AUROC,
            "Five_Year_AUROC": horizons.iloc[1].AUROC,
            "Three_Year_Brier": horizons.iloc[0].Brier,
            "Five_Year_Brier": horizons.iloc[1].Brier,
            "Fusion_Parameters": total_count(model),
            "Selection_Score": selection_score(
                metrics, coverage
            )
        }

        best.update(baseline)

        atomic_save(best, BEST)

        pd.DataFrame([result]).to_csv(
            folder / "Performance.csv",
            index=False
        )

        write_json(DONE, {"completed": True})

        if LAST.exists():
            LAST.unlink()

        del model, optimizer
        clear_memory()

        return result

    def save_figure(fig, path):

        fig.tight_layout()

        fig.savefig(
            path, dpi=DPI,
            bbox_inches="tight", facecolor="white"
        )

        plt.show()
        plt.close(fig)

    def plot_model_results(folder):

        h1 = pd.read_csv(
            folder / "Stage1/Training_History.csv"
        )

        h3 = pd.read_csv(
            folder / "Stage3/Training_History.csv"
        )

        fig, axes = plt.subplots(
            2, 3, figsize=(13, 8)
        )

        axes[0, 0].plot(
            h1.Epoch, h1.Stain_Accuracy,
            label="Accuracy"
        )

        axes[0, 0].plot(
            h1.Epoch, h1.Stain_Macro_F1,
            label="Macro F1"
        )

        axes[0, 0].set_title("Stage 1 — Stain Recognition")

        axes[0, 1].plot(
            h1.Epoch, h1.Segmentation_Dice,
            label="Dice"
        )

        axes[0, 1].plot(
            h1.Epoch, h1.Segmentation_IoU,
            label="IoU"
        )

        axes[0, 1].set_title("Stage 1 — Segmentation")

        axes[0, 2].plot(
            h1.Epoch, h1.Morphology_MAE,
            label="Morphology MAE"
        )

        axes[0, 2].set_title("Stage 1 — Morphology Regression")

        for stain in STAINS:

            h2 = pd.read_csv(
                folder / f"Stage2/{stain}_Agent/Training_History.csv"
            )

            axes[1, 0].plot(
                h2.Epoch, h2.C_Index,
                label=stain
            )

        axes[1, 0].set_title("Stage 2 — Survival Agents")

        axes[1, 1].plot(
            h3.Epoch, h3.Train_C_Index,
            label="Training"
        )

        axes[1, 1].plot(
            h3.Epoch, h3.C_Index,
            label="Validation"
        )

        axes[1, 1].set_title("Stage 3 — Survival Fusion")

        axes[1, 2].plot(
            h3.Epoch, h3.Fairness_Gap,
            label="Age fairness gap"
        )

        axes[1, 2].set_title("Stage 3 — Fairness")

        for ax in axes.flat:

            ax.set_xlabel("Epoch")
            ax.grid(alpha=0.15)
            ax.legend(frameon=False, fontsize=8)

        save_figure(
            fig, folder / "Complete_Training_Convergence.png"
        )

    completed = []
    failures = []

    for name, model_id in MODELS.items():

        print("\n" + "="*75)
        print("TRAINING MODEL:", name)
        print("PUBLIC MODEL ID:", model_id)
        print("="*75)

        folder = OUT / name

        folder.mkdir(parents=True, exist_ok=True)

        result_file = folder / "Complete_Model_Performance.csv"

        try:

            if result_file.exists():

                previous = pd.read_csv(
                    result_file
                ).iloc[0].to_dict()

                completed.append(previous)

                print("Complete experiment already saved.")

            else:

                stage1 = folder / "Stage1"
                stage2 = folder / "Stage2"
                stage3 = folder / "Stage3"

                result1 = train_stage1(
                    model_id, stage1
                )

                clear_memory()

                result2 = train_stage2(
                    model_id, stage1, stage2
                )

                clear_memory()

                data = extract_embeddings(
                    model_id, stage1, stage2,
                    folder / "Extracted_Features"
                )

                result3 = train_stage3(
                    data, stage3
                )

                routing = pd.read_csv(
                    folder / "Extracted_Features/Live_Agentic_Routing.csv"
                )

                rv = routing[
                    routing.Split == "Validation"
                ]

                accepted = rv[
                    rv.Selected_Agent != "Abstained"
                ]

                stage1_params = int(
                    result1["Total_Parameters"]
                )

                agent_params = int(
                    result2.Trainable_Parameters.sum()
                )

                result = {
                    "Model": name,
                    "Pretrained_Model_ID": model_id,

                    "Stage1_Best_Epoch": result1["Epoch"],
                    "Stain_Accuracy": result1["Stain_Accuracy"],
                    "Stain_Macro_F1": result1["Stain_Macro_F1"],
                    "Segmentation_Dice": result1["Segmentation_Dice"],
                    "Segmentation_IoU": result1["Segmentation_IoU"],
                    "Morphology_MAE": result1["Morphology_MAE"],

                    "Mean_Agent_C_Index":
                        result2.C_Index.mean(),

                    "Best_Agent_C_Index":
                        result2.C_Index.max(),

                    "Best_Individual_Agent":
                        result2.loc[
                            result2.C_Index.idxmax(), "Agent"
                        ],

                    "Mean_Agent_Fairness_Gap":
                        result2.Fairness_Gap.mean(),

                    "Routing_Coverage":
                        len(accepted)/len(rv),

                    "Overall_Routing_Accuracy":
                        rv.Correct.mean(),

                    "Accepted_Routing_Accuracy":
                        accepted.Correct.mean(),

                    "Stage3_Best_Epoch":
                        result3["Best_Epoch"],

                    "Validation_Patients":
                        result3["Validation_Patients"],

                    "Patient_Coverage":
                        result3["Patient_Coverage"],

                    "Final_C_Index":
                        result3["C_Index"],

                    "Young_C_Index":
                        result3["Young_C_Index"],

                    "Older_C_Index":
                        result3["Older_C_Index"],

                    "Fairness_Gap":
                        result3["Fairness_Gap"],

                    "Three_Year_AUROC":
                        result3["Three_Year_AUROC"],

                    "Five_Year_AUROC":
                        result3["Five_Year_AUROC"],

                    "Three_Year_Brier":
                        result3["Three_Year_Brier"],

                    "Five_Year_Brier":
                        result3["Five_Year_Brier"],

                    "Stage1_Parameters":
                        stage1_params,

                    "Six_Agent_Additional_Parameters":
                        agent_params,

                    "Fusion_Parameters":
                        result3["Fusion_Parameters"],

                    "Total_Unique_Parameters":
                        stage1_params+agent_params
                        +result3["Fusion_Parameters"],

                    "Final_Selection_Score":
                        result3["Selection_Score"]
                }

                pd.DataFrame([result]).to_csv(
                    result_file, index=False
                )

                completed.append(result)

                print("\nCOMPLETE MODEL PERFORMANCE")
                print(pd.Series(result).to_string())

                del data
                clear_memory()

            try:
                plot_model_results(folder)
            except Exception as plot_error:
                print("Plotting warning:", str(plot_error))

        except Exception as error:

            failures.append({
                "Model": name,
                "Error": str(error),
                "Traceback": traceback.format_exc()
            })

            pd.DataFrame(failures).to_csv(
                OUT / "Failed_Experiments.csv",
                index=False
            )

            print("MODEL NOT COMPLETED:", name)
            print(traceback.format_exc())
            print("Saved checkpoints will be retained.")

        finally:

            clear_memory()

        if completed:

            partial = pd.DataFrame(completed).sort_values(
                "Final_Selection_Score",
                ascending=False
            )

            partial.to_csv(
                OUT / "Partial_Benchmark_Leaderboard.csv",
                index=False
            )

    assert completed, "No model completed successfully."

    benchmark = pd.DataFrame(completed)

    benchmark["Rank_Eligible"] = (
        np.isfinite(benchmark.Final_C_Index)
        & np.isfinite(benchmark.Fairness_Gap)
        & np.isfinite(benchmark.Final_Selection_Score)
    )

    benchmark = benchmark.sort_values(
        ["Rank_Eligible", "Final_Selection_Score"],
        ascending=[False, False]
    ).reset_index(drop=True)

    benchmark["Rank"] = np.nan

    eligible_rows = benchmark.index[
        benchmark.Rank_Eligible
    ]

    benchmark.loc[eligible_rows, "Rank"] = np.arange(
        1, len(eligible_rows)+1
    )

    benchmark.to_csv(
        OUT / "Complete_Ten_Model_Benchmark.csv",
        index=False
    )

    print("\n" + "="*90)
    print("COMPLETE BACKBONE COMPARISON")
    print("="*90)

    print(benchmark[[
        "Rank",
        "Model",
        "Stain_Accuracy",
        "Segmentation_Dice",
        "Morphology_MAE",
        "Final_C_Index",
        "Three_Year_AUROC",
        "Five_Year_AUROC",
        "Fairness_Gap",
        "Patient_Coverage",
        "Final_Selection_Score"
    ]].round(4).to_string(index=False))

    all_completed = (
        len(benchmark) == len(MODELS)
        and set(benchmark.Model) == set(MODELS)
    )

    ranked = benchmark[
        benchmark.Rank_Eligible
    ]

    if all_completed and not ranked.empty:

        winner = ranked.iloc[0]

        selection = {
            "selected_model": winner.Model,
            "model_id": winner.Pretrained_Model_ID,
            "validation_c_index": float(winner.Final_C_Index),
            "fairness_gap": float(winner.Fairness_Gap),
            "patient_coverage": float(winner.Patient_Coverage),
            "selection_score": float(winner.Final_Selection_Score),
            "model_selection_split": "Validation",
            "test_used_for_selection": False,
            "checkpoint_directory": str(OUT / winner.Model)
        }

        write_json(
            OUT / "Selected_Best_Model.json",
            selection
        )

        print("\nSELECTED BEST MODEL:", winner.Model)

    else:

        print(
            "\nFINAL SELECTION DEFERRED: "
            "not all ten experiments completed or "
            "no model has evaluable survival and fairness."
        )

    labels = [
        name.split("_", 1)[1].replace("_", " ")
        for name in benchmark.Model
    ]

    x = np.arange(len(benchmark))

    def comparison_plot(columns, ylabel, filename):

        fig, ax = plt.subplots(figsize=(12, 5))

        width = 0.8/len(columns)

        for j, (column, label) in enumerate(columns):

            positions = (
                x+(j-(len(columns)-1)/2)*width
            )

            bars = ax.bar(
                positions,
                benchmark[column],
                width=width,
                label=label
            )

            ax.bar_label(
                bars, fmt="%.3f",
                padding=2, fontsize=7
            )

        ax.set_xticks(
            x, labels, rotation=25, ha="right"
        )

        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, fontsize=9)
        ax.grid(axis="y", alpha=0.15)

        save_figure(fig, OUT / filename)

    comparison_plot([
        ("Stain_Accuracy", "Accuracy"),
        ("Stain_Macro_F1", "Macro F1")
    ], "Classification performance",
       "01_Model_Stain_Classification_Comparison.png")

    comparison_plot([
        ("Segmentation_Dice", "Dice"),
        ("Segmentation_IoU", "IoU")
    ], "Segmentation performance",
       "02_Model_Segmentation_Comparison.png")

    comparison_plot([
        ("Morphology_MAE", "Standardized MAE")
    ], "Morphology prediction error",
       "03_Model_Morphology_Comparison.png")

    comparison_plot([
        ("Mean_Agent_C_Index", "Mean agent C-index"),
        ("Best_Agent_C_Index", "Best individual agent")
    ], "Agent survival C-index",
       "04_Model_Agent_Performance.png")

    comparison_plot([
        ("Routing_Coverage", "Routing coverage"),
        ("Overall_Routing_Accuracy", "Overall correct routing")
    ], "Routing performance",
       "05_Model_Agentic_Routing_Comparison.png")

    comparison_plot([
        ("Final_C_Index", "C-index"),
        ("Three_Year_AUROC", "3-year AUROC"),
        ("Five_Year_AUROC", "5-year AUROC")
    ], "Survival discrimination",
       "06_Model_Final_Survival_Comparison.png")

    comparison_plot([
        ("Young_C_Index", "Age < 60"),
        ("Older_C_Index", "Age >= 60")
    ], "Subgroup survival C-index",
       "07_Model_Demographic_Fairness.png")

    comparison_plot([
        ("Fairness_Gap", "Age C-index gap")
    ], "Absolute fairness gap",
       "08_Model_Fairness_Gap_Comparison.png")

    comparison_plot([
        ("Three_Year_Brier", "3-year Brier"),
        ("Five_Year_Brier", "5-year Brier")
    ], "IPCW Brier score",
       "09_Model_Survival_Probability_Error.png")

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.bar(
        labels,
        benchmark.Total_Unique_Parameters/1e6
    )

    ax.set_ylabel("Unique parameters (millions)")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.15)

    save_figure(
        fig, OUT / "10_Model_Parameter_Comparison.png"
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    for row, label in zip(
        benchmark.itertuples(), labels
    ):

        ax.scatter(
            row.Fairness_Gap,
            row.Final_C_Index,
            s=85
        )

        ax.annotate(
            label,
            (row.Fairness_Gap, row.Final_C_Index),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8
        )

    ax.set_xlabel("Age fairness gap (lower is better)")
    ax.set_ylabel("Validation C-index (higher is better)")
    ax.axhline(0.5, linestyle="--", color="gray")
    ax.grid(alpha=0.15)

    save_figure(
        fig, OUT / "11_Performance_Fairness_Tradeoff.png"
    )

    comparison_plot([
        ("Final_Selection_Score", "Selection score")
    ], "Fairness and coverage adjusted score",
       "12_Final_Backbone_Ranking.png")

    status = {
        "requested_models": len(MODELS),
        "completed_models": len(benchmark),
        "all_models_completed": bool(all_completed),
        "completed_model_names": benchmark.Model.tolist(),
        "incomplete_model_names": [
            name for name in MODELS
            if name not in set(benchmark.Model)
        ],
        "final_selection_available":
            bool(all_completed and not ranked.empty),
        "test_split_used": False,
        "synthetic_missing_modalities": False,
        "figure_resolution": DPI
    }

    write_json(
        OUT / "Benchmark_Status.json",
        status
    )

    print("\n" + "="*75)
    print("TEN-MODEL BENCHMARK STATUS")
    print("="*75)

    print("Models requested:", len(MODELS))
    print("Models completed:", len(benchmark))
    print("All experiments completed:", all_completed)
    print("Independent test images accessed: No")
    print("Authentication required for model weights: No")
    print("Original experiment modified: No")
    print("Checkpointing enabled: Yes")
    print("Comparison figures generated: 12")
    print("All results saved to:", OUT)
    print("="*75)

def evaluate_validation():

    import io, sys, json, zipfile, shutil, subprocess, gc
    import importlib.util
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
    OLD = ROOT / "Reproduction_Stage1_Swin_Morphology"

    EXP = (
        ROOT / "Reproduction_Ten_Model_Three_Stage_Benchmark"
        / "01_Swin_Tiny"
    )

    S1 = EXP / "Stage1"
    S2 = EXP / "Stage2"
    S3 = EXP / "Stage3"

    OUT = EXP / "Leakage_Free_Detailed_Results"

    F1 = OUT / "Stage1_Morphological_Learning"
    F2 = OUT / "Stage2_Agentic_FairLoRA"
    F3 = OUT / "Stage3_Survival_Fusion"

    CACHE = Path("/content/DLBCL_Reproduction_Benchmark_Cache")

    for directory in [OUT, F1, F2, F3, CACHE]:
        directory.mkdir(parents=True, exist_ok=True)

    if importlib.util.find_spec("timm") is None:

        subprocess.check_call([
            sys.executable, "-m", "pip", "install",
            "-q", "timm==1.0.32"
        ])

    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from timm.data import resolve_model_data_config
    from torch.utils.data import Dataset, DataLoader

    from sklearn.metrics import (
        accuracy_score, f1_score,
        precision_recall_fscore_support,
        confusion_matrix, roc_curve, auc,
        roc_auc_score, precision_recall_curve,
        average_precision_score,
        mean_absolute_error, mean_squared_error,
        r2_score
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

    TARGETS = [
        "ellip_area", "shortAxis", "longAxis",
        "convexity", "elogation", "Log_Nucleus_Count"
    ]

    TARGET_NAMES = [
        "Elliptical area", "Short axis", "Long axis",
        "Convexity", "Elongation", "Log nucleus count"
    ]

    COLORS = [
        "#4477AA", "#66AA88", "#CC6677",
        "#AA4499", "#DD9944", "#44AABB"
    ]

    DPI = 1000
    BOOTSTRAPS = 2000
    SEED = 42
    BATCH = 32

    rng = np.random.default_rng(SEED)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "legend.fontsize": 9
    })

    generated_figures = []

    def save(fig, folder, filename):

        path = folder / filename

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

    def bool_array(values):

        return (
            pd.Series(values).astype(str)
            .str.lower().isin(["true", "1"])
            .to_numpy()
        )

    def load_ckpt(path):

        return torch.load(
            path,
            map_location="cpu",
            weights_only=False
        )

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("timm:", timm.__version__)

    if timm.__version__ != "1.0.32":

        print(
            "Warning: The original benchmark used timm 1.0.32."
            " Check checkpoint compatibility."
        )

    meta = read_csv(
        PRE / "Patient_Splits.csv",
        "PATIENT_ID"
    )

    manifest = read_csv(
        PRE / "Image_Manifest.csv"
    )

    train_ids = set(
        meta.loc[meta.Split == "Train", "PATIENT_ID"]
    )

    val_ids = set(
        meta.loc[meta.Split == "Validation", "PATIENT_ID"]
    )

    test_ids = set(
        meta.loc[meta.Split == "Test", "PATIENT_ID"]
    )

    assert len(train_ids) == 137
    assert len(val_ids) == 29
    assert len(test_ids) == 29

    assert not train_ids & val_ids
    assert not train_ids & test_ids
    assert not val_ids & test_ids

    manifest = manifest[
        manifest.Split.isin(["Train", "Validation"])
    ].copy()

    assert not set(manifest.Patient_ID) & test_ids

    morph = read_csv(
        OLD / "Stage1_Training_Manifest.csv"
    )

    morph = morph[
        morph.Split == "Validation"
    ].reset_index(drop=True)

    morph["Morphology_Valid"] = bool_array(
        morph.Morphology_Valid
    )

    assert set(morph.Patient_ID) == val_ids
    assert len(morph) == 21811
    assert morph.Image_Path.is_unique

    assert set(morph.Image_Path) == set(
        manifest.loc[
            manifest.Split == "Validation",
            "Image_Path"
        ]
    )

    summary = pd.read_csv(
        EXP / "Complete_Model_Performance.csv"
    ).iloc[0]

    assert summary.Model == "01_Swin_Tiny"

    s1_ckpt = load_ckpt(S1 / "Best_Model.pt")
    s3_ckpt = load_ckpt(S3 / "Best_Fusion_Model.pt")

    assert s1_ckpt["model_id"] == MODEL_ID

    print("\nLEAKAGE-FREE DATA VERIFICATION")
    print("Training patients:", len(train_ids))
    print("Validation patients:", len(val_ids))
    print("Training-validation overlap:", len(train_ids & val_ids))
    print("Validation images:", len(morph))
    print("Stage 1 best epoch:", s1_ckpt["epoch"])
    print("Stage 3 best epoch:", s3_ckpt["epoch"])

    audit = {
        "training_patients": len(train_ids),
        "validation_patients": len(val_ids),
        "reserved_test_patients": len(test_ids),
        "train_validation_overlap": len(train_ids & val_ids),
        "train_test_overlap": len(train_ids & test_ids),
        "validation_test_overlap": len(val_ids & test_ids),
        "model": MODEL_ID,
        "test_images_used_in_this_evaluation": False
    }

    (OUT / "Leakage_Free_Audit.json").write_text(
        json.dumps(audit, indent=4)
    )

    source = PRE / "Validation_Images.zip"
    archive_path = CACHE / source.name

    if (
        not archive_path.exists()
        or archive_path.stat().st_size != source.stat().st_size
    ):

        print("Caching validation image archive...")
        shutil.copyfile(source, archive_path)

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
                nn.Linear(96*4, 256),
                nn.GELU(),
                nn.Dropout(0.20)
            )

            self.stain_head = nn.Linear(256, 6)
            self.morph_head = nn.Linear(256, 6)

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

            embedding, projected = self.encode(x)

            if segmentation:

                p = projected[-1]

                for f in reversed(projected[:-1]):

                    p = F.interpolate(
                        p,
                        size=f.shape[-2:],
                        mode="bilinear",
                        align_corners=False
                    ) + f

                return F.interpolate(
                    self.decoder(p),
                    size=x.shape[-2:],
                    mode="bilinear",
                    align_corners=False
                )

            return (
                self.stain_head(embedding),
                self.morph_head(embedding),
                embedding
            )

    model = MorphologyModel()

    model.load_state_dict(
        s1_ckpt["model"], strict=True
    )

    model = (
        model.requires_grad_(False)
        .to(DEVICE).eval()
    )

    print(
        "\nStage 1 restored parameters:",
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

    class ValidationDataset(Dataset):

        def __init__(self, frame):

            self.frame = frame
            self.archive = zipfile.ZipFile(archive_path)

        def __len__(self):
            return len(self.frame)

        def __getitem__(self, i):

            row = self.frame.iloc[i]

            with Image.open(io.BytesIO(
                self.archive.read(row.Image_Path)
            )) as image:

                image = np.array(
                    image.convert("RGB"), copy=True
                )

            assert image.shape == (224, 224, 3)

            x = (
                torch.from_numpy(image)
                .permute(2, 0, 1).float()/255
            )

            return (
                x,
                torch.tensor(STAINS.index(row.Modality)),
                torch.tensor(
                    row[TARGETS].to_numpy(dtype=np.float32)
                ),
                torch.tensor(bool(row.Morphology_Valid))
            )

    dataset = ValidationDataset(morph)

    loader = DataLoader(
        dataset,
        batch_size=BATCH,
        shuffle=False,
        num_workers=0
    )

    probabilities = []
    targets = []
    morph_predictions = []
    valid_masks = []
    labels = []

    try:

        with torch.inference_mode():

            for x, y, target, valid in tqdm(
                loader, desc="Stage 1 validation inference"
            ):

                with torch.autocast("cuda", dtype=AMP):

                    logits, prediction, _ = model(
                        x.to(DEVICE)
                    )

                probabilities.append(
                    logits.float().softmax(1).cpu().numpy()
                )

                morph_predictions.append(
                    prediction.float().cpu().numpy()
                )

                targets.append(target.numpy())
                valid_masks.append(valid.numpy())
                labels.append(y.numpy())

    finally:

        dataset.archive.close()

    probabilities = np.concatenate(probabilities)
    morph_predictions = np.concatenate(morph_predictions)
    targets = np.concatenate(targets)
    valid = np.concatenate(valid_masks).astype(bool)
    y = np.concatenate(labels)

    pred = probabilities.argmax(1)

    assert len(y) == 21811
    assert np.isfinite(morph_predictions[valid]).all()
    assert np.isfinite(targets[valid]).all()

    patch_results = morph[[
        "Patient_ID", "Modality", "Image_Path"
    ]].copy()

    patch_results["Predicted_Stain"] = [
        STAINS[i] for i in pred
    ]

    patch_results["Correct"] = y == pred

    patch_results["Confidence"] = probabilities.max(1)

    for j, stain in enumerate(STAINS):

        patch_results[f"Probability_{stain}"] = (
            probabilities[:, j]
        )

    patch_results.to_csv(
        F1 / "Stain_Validation_Predictions.csv",
        index=False
    )

    cm = confusion_matrix(
        y, pred, labels=np.arange(6)
    )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y, pred,
            labels=np.arange(6),
            zero_division=0
        )
    )

    stain_records = []

    for j, stain in enumerate(STAINS):

        tp = cm[j, j]
        fp = cm[:, j].sum()-tp
        fn = cm[j, :].sum()-tp
        tn = cm.sum()-tp-fp-fn

        stain_records.append({
            "Modality": stain,
            "Precision": precision[j],
            "Recall": recall[j],
            "F1_Score": f1[j],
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
        F1 / "Stain_Classification_Metrics.csv",
        index=False
    )

    h1 = pd.read_csv(S1 / "Training_History.csv")

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))

    for ax, column, label in zip(
        axes.flat,
        [
            "Train_Stain_Loss",
            "Train_Morphology_Loss",
            "Train_Segmentation_Loss",
            "Stain_Accuracy",
            "Segmentation_Dice",
            "Morphology_MAE"
        ],
        [
            "Stain classification loss",
            "Morphology regression loss",
            "Segmentation loss",
            "Validation stain accuracy",
            "Validation segmentation Dice",
            "Validation morphology MAE"
        ]
    ):

        ax.plot(
            h1.Epoch, h1[column],
            color="#4477AA", linewidth=1.8
        )

        ax.axvline(
            s1_ckpt["epoch"],
            linestyle="--",
            color="gray", alpha=0.6
        )

        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.grid(alpha=0.15)

    save(fig, F1, "01_Stage1_Training_Convergence.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.heatmap(
        cm, annot=True, fmt="d",
        cmap="Blues",
        xticklabels=NAMES,
        yticklabels=NAMES,
        cbar=False, ax=axes[0]
    )

    normalized = cm/cm.sum(1, keepdims=True)

    sns.heatmap(
        normalized,
        annot=True, fmt=".2%",
        cmap="Blues",
        vmin=0, vmax=1,
        xticklabels=NAMES,
        yticklabels=NAMES,
        cbar=False, ax=axes[1]
    )

    axes[0].set_title("Confusion matrix")
    axes[1].set_title("Row-normalized confusion matrix")

    for ax in axes:

        ax.set_xlabel("Predicted modality")
        ax.set_ylabel("Actual modality")

    save(fig, F1, "02_Stain_Confusion_Matrices.png")

    pd.DataFrame(
        cm, index=NAMES, columns=NAMES
    ).to_csv(F1 / "Stain_Confusion_Matrix.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    for j, stain in enumerate(STAINS):

        truth = y == j

        fpr, tpr, _ = roc_curve(
            truth, probabilities[:, j]
        )

        p, r, _ = precision_recall_curve(
            truth, probabilities[:, j]
        )

        axes[0].plot(
            fpr, tpr,
            color=COLORS[j],
            label=(
                f"{NAMES[j]} "
                f"({stain_metrics.iloc[j].AUROC:.3f})"
            )
        )

        axes[1].plot(
            r, p,
            color=COLORS[j],
            label=(
                f"{NAMES[j]} "
                f"({stain_metrics.iloc[j].AUPRC:.3f})"
            )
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
        ax.grid(alpha=0.15)

    save(fig, F1, "03_Stain_ROC_and_PR_Curves.png")

    morph_records = []

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))

    for j, ax in enumerate(axes.flat):

        a = targets[valid, j]
        p = morph_predictions[valid, j]

        mae = mean_absolute_error(a, p)
        rmse = np.sqrt(mean_squared_error(a, p))

        pearson = (
            np.corrcoef(a, p)[0, 1]
            if np.std(a) > 0 and np.std(p) > 0
            else np.nan
        )

        morph_records.append({
            "Feature": TARGET_NAMES[j],
            "Standardized_MAE": mae,
            "Standardized_RMSE": rmse,
            "R2": r2_score(a, p),
            "Pearson_r": pearson,
            "Patches": len(a)
        })

        ax.scatter(
            a, p,
            s=5, alpha=0.20,
            color=COLORS[j]
        )

        low = min(a.min(), p.min())
        high = max(a.max(), p.max())

        ax.plot(
            [low, high], [low, high],
            "k--", alpha=0.5
        )

        ax.set_title(
            f"{TARGET_NAMES[j]} | MAE={mae:.3f}"
        )

        ax.set_xlabel("Reference (standardized)")
        ax.set_ylabel("Prediction (standardized)")

    save(fig, F1, "04_Morphology_Regression.png")

    morph_metrics = pd.DataFrame(morph_records)

    morph_metrics.to_csv(
        F1 / "Morphology_Regression_Metrics.csv",
        index=False
    )

    morph_output = morph.loc[
        valid, ["Patient_ID", "Image_Path"]
    ].copy()

    for j, target in enumerate(TARGETS):

        morph_output[f"Reference_{target}"] = (
            targets[valid, j]
        )

        morph_output[f"Predicted_{target}"] = (
            morph_predictions[valid, j]
        )

    morph_output.to_csv(
        F1 / "Morphology_Validation_Predictions.csv",
        index=False
    )

    fig, axes = plt.subplots(2, 3, figsize=(9, 6))

    with zipfile.ZipFile(archive_path) as archive:

        for j, ax in enumerate(axes.flat):

            candidates = np.flatnonzero(y == j)
            k = int(rng.choice(candidates))

            path = morph.iloc[k].Image_Path

            with Image.open(
                io.BytesIO(archive.read(path))
            ) as image:

                ax.imshow(image.convert("RGB"))

            ax.set_title(
                f"{NAMES[j]} | Pred: "
                f"{NAMES[pred[k]]}\n"
                f"Confidence: {probabilities[k].max():.3f}"
            )

            ax.axis("off")

    save(fig, F1, "05_Stain_Recognition_Examples.png")

    with np.load(
        OLD / "MoNuSeg_Aligned_Tiles.npz",
        allow_pickle=False
    ) as data:

        seg_images = data["images"].copy()
        seg_masks = data["masks"].copy()

    seg_split = pd.read_csv(
        OLD / "Segmentation_Splits.csv"
    )

    seg_train_rows = seg_split[
        seg_split.Split == "Train"
    ]

    seg_val_rows = seg_split[
        seg_split.Split == "Validation"
    ]

    assert not set(
        seg_train_rows.Patient_Group
    ) & set(seg_val_rows.Patient_Group)

    seg_indices = seg_val_rows.Tile_Index.to_numpy(int)

    assert len(seg_indices) == 128

    seg_predictions = []

    with torch.inference_mode():

        for start in tqdm(
            range(0, len(seg_indices), BATCH),
            desc="MoNuSeg segmentation inference"
        ):

            indices = seg_indices[start:start+BATCH]

            x = torch.from_numpy(
                seg_images[indices].copy()
            ).permute(0, 3, 1, 2).float()/255

            with torch.autocast("cuda", dtype=AMP):

                logits = model(
                    x.to(DEVICE),
                    segmentation=True
                )

            seg_predictions.append(
                (
                    logits.float().sigmoid()
                    .cpu().numpy()[:, 0] > 0.5
                )
            )

    seg_predictions = np.concatenate(seg_predictions)
    reference_masks = seg_masks[seg_indices].astype(bool)

    seg_records = []

    for i, tile in enumerate(seg_indices):

        p = seg_predictions[i]
        g = reference_masks[i]

        tp = int((p & g).sum())
        fp = int((p & ~g).sum())
        fn = int((~p & g).sum())
        tn = int((~p & ~g).sum())

        seg_records.append({
            "Tile_Index": int(tile),
            "Dice": (2*tp+1e-6)/(2*tp+fp+fn+1e-6),
            "IoU": (tp+1e-6)/(tp+fp+fn+1e-6),
            "Precision": tp/(tp+fp) if tp+fp else np.nan,
            "Recall": tp/(tp+fn) if tp+fn else np.nan,
            "Specificity": tn/(tn+fp) if tn+fp else np.nan,
            "Pixel_Accuracy": (tp+tn)/(tp+tn+fp+fn)
        })

    seg_metrics = pd.DataFrame(seg_records)

    seg_metrics.to_csv(
        F1 / "Segmentation_Tile_Metrics.csv",
        index=False
    )

    seg_metrics.drop(
        columns="Tile_Index"
    ).agg(["mean", "std", "median"]).to_csv(
        F1 / "Segmentation_Statistics.csv"
    )

    chosen = rng.choice(
        len(seg_indices), 4, replace=False
    )

    fig, axes = plt.subplots(
        4, 5, figsize=(11, 8)
    )

    for i, k in enumerate(chosen):

        image = seg_images[seg_indices[k]]
        gt = reference_masks[k]
        pm = seg_predictions[k]

        overlay = image.astype(float)/255

        overlay[pm] = (
            0.55*overlay[pm]
            +0.45*np.array([1, 0.15, 0.15])
        )

        errors = np.zeros(
            (*gt.shape, 3), dtype=float
        )

        errors[pm & gt] = [0.15, 0.75, 0.35]
        errors[pm & ~gt] = [0.95, 0.20, 0.20]
        errors[~pm & gt] = [0.20, 0.45, 0.95]

        panels = [
            image, gt, pm, overlay, errors
        ]

        titles = [
            "Original image",
            "Ground truth",
            "Predicted mask",
            "Segmentation overlay",
            "Error map"
        ]

        for j, panel in enumerate(panels):

            axes[i, j].imshow(
                panel,
                cmap="gray" if j in [1, 2] else None
            )

            axes[i, j].axis("off")

            if i == 0:
                axes[i, j].set_title(titles[j], fontsize=9)

        axes[i, 2].text(
            0.5, -0.04,
            f"Dice = {seg_metrics.iloc[k].Dice:.3f}",
            transform=axes[i, 2].transAxes,
            ha="center", va="top", fontsize=8
        )

    save(fig, F1, "06_MoNuSeg_Segmentation_Examples.png")

    seg_columns = [
        "Dice", "IoU", "Precision",
        "Recall", "Specificity", "Pixel_Accuracy"
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    bp = ax.boxplot(
        [
            seg_metrics[c].dropna()
            for c in seg_columns
        ],
        patch_artist=True,
        showmeans=True
    )

    for patch, color in zip(bp["boxes"], COLORS):

        patch.set_facecolor(color)
        patch.set_alpha(0.65)

    ax.set_xticks(
        range(1, 7),
        [
            "Dice", "IoU", "Precision",
            "Recall", "Specificity", "Accuracy"
        ]
    )

    ax.set_ylabel("Segmentation performance")
    ax.set_ylim(0, 1.03)
    ax.grid(axis="y", alpha=0.15)

    save(fig, F1, "07_Segmentation_Distributions.png")

    fig, ax = plt.subplots(figsize=(10, 5))

    x = np.arange(6)
    width = 0.20

    for j, column in enumerate([
        "Precision", "Recall", "F1_Score", "Specificity"
    ]):

        ax.bar(
            x+(j-1.5)*width,
            stain_metrics[column],
            width=width,
            color=COLORS[j],
            label=column.replace("_", " ")
        )

    ax.set_xticks(x, NAMES)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Classification performance")
    ax.legend(frameon=False, ncol=2)
    ax.grid(axis="y", alpha=0.15)

    save(fig, F1, "08_Stain_Wise_Performance.png")

    stage1_summary = {
        "Best_Epoch": s1_ckpt["epoch"],
        "Stain_Accuracy": accuracy_score(y, pred),
        "Stain_Macro_F1": f1_score(
            y, pred, average="macro"
        ),
        "Stain_Macro_AUROC": stain_metrics.AUROC.mean(),
        "Stain_Macro_AUPRC": stain_metrics.AUPRC.mean(),
        "Morphology_MAE": float(
            np.abs(
                morph_predictions[valid]-targets[valid]
            ).mean()
        ),
        "Segmentation_Dice": seg_metrics.Dice.mean(),
        "Segmentation_IoU": seg_metrics.IoU.mean(),
        "Validation_Patches": len(y),
        "Morphology_Valid_Patches": int(valid.sum()),
        "MoNuSeg_Validation_Tiles": len(seg_indices)
    }

    pd.DataFrame([stage1_summary]).to_csv(
        F1 / "Complete_Stage1_Performance.csv",
        index=False
    )

    for key in [
        "Stain_Accuracy", "Stain_Macro_F1",
        "Morphology_MAE", "Segmentation_Dice",
        "Segmentation_IoU"
    ]:

        if not np.isclose(
            stage1_summary[key],
            s1_ckpt["metrics"][key],
            atol=0.003
        ):

            print(
                "Reconstruction warning:", key,
                stage1_summary[key],
                s1_ckpt["metrics"][key]
            )

    del model, loader, dataset
    gc.collect()
    torch.cuda.empty_cache()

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

        young = cindex(
            frame[frame.Age_Group == 0]
        )

        older = cindex(
            frame[frame.Age_Group == 1]
        )

        return abs(young-older)

    def bootstrap(frame, metric=cindex):

        if frame.empty:
            return np.nan, np.nan, 0

        values = []

        for _ in range(BOOTSTRAPS):

            p = frame.iloc[
                rng.integers(0, len(frame), len(frame))
            ]

            values.append(metric(p))

        values = np.asarray(values)
        values = values[np.isfinite(values)]

        if len(values) < 100:

            return np.nan, np.nan, len(values)

        lo, hi = np.percentile(values, [2.5, 97.5])

        return lo, hi, len(values)

    def km_curve(frame, censoring=False):

        t = frame.OS.to_numpy()
        e = frame.Event.to_numpy()

        times, values = [0.0], [1.0]
        s = 1.0

        for u in np.unique(t):

            risk_set = (t >= u).sum()

            events = (
                (t == u)
                & (e == (0 if censoring else 1))
            ).sum()

            s *= 1-events/risk_set

            times.append(float(u))
            values.append(float(s))

        return np.asarray(times), np.asarray(values)

    def step_value(times, values, query, side="right"):

        i = np.searchsorted(
            times, np.asarray(query), side=side
        )-1

        return np.where(
            i >= 0, values[np.maximum(i, 0)], 1.0
        )

    def ipcw_roc(frame, training, horizon):

        t = frame.OS.to_numpy()
        e = frame.Event.to_numpy()
        r = frame.Risk.to_numpy()

        cases = (t <= horizon) & (e == 1)
        controls = t > horizon

        if (
            not cases.any()
            or not controls.any()
            or horizon >= training.OS.max()
        ):

            return None

        ct, cs = km_curve(training, censoring=True)

        case_g = step_value(
            ct, cs, t[cases], side="left"
        )

        control_g = float(
            step_value(ct, cs, horizon)
        )

        if np.any(case_g <= 0) or control_g <= 0:
            return None

        labels = np.r_[
            np.ones(cases.sum()),
            np.zeros(controls.sum())
        ]

        scores = np.r_[r[cases], r[controls]]

        weights = np.r_[
            1/case_g,
            np.full(controls.sum(), 1/control_g)
        ]

        fpr, tpr, _ = roc_curve(
            labels, scores, sample_weight=weights
        )

        return fpr, tpr, auc(fpr, tpr)

    agents = pd.read_csv(
        S2 / "Agent_Performance_Summary.csv"
    ).set_index("Agent").loc[STAINS]

    agent_predictions = {}
    agent_records = []

    for stain in tqdm(
        STAINS, desc="Stage 2 patient bootstrapping"
    ):

        p = read_csv(
            S2 / f"{stain}_Agent"
            / "Validation_Predictions.csv"
        )

        assert p.Patient_ID.is_unique
        assert set(p.Patient_ID).issubset(val_ids)

        agent_predictions[stain] = p

        c = cindex(p)

        assert np.isclose(
            c, agents.loc[stain, "C_Index"],
            atol=1e-5
        )

        lo, hi, valid_boot = bootstrap(p)

        gap_lo, gap_hi, gap_valid = bootstrap(
            p, fairness_gap
        )

        training = manifest[
            manifest.Split.eq("Train")
            & manifest.Modality.eq(stain)
        ][["Patient_ID", "OS", "Event"]].drop_duplicates(
            "Patient_ID"
        )

        r3 = ipcw_roc(p, training, 3)
        r5 = ipcw_roc(p, training, 5)

        young = p[p.Age_Group == 0]
        older = p[p.Age_Group == 1]

        agent_records.append({
            "Agent": stain,
            "Patients": len(p),
            "Events": int(p.Event.sum()),
            "C_Index": c,
            "CI_Lower": lo,
            "CI_Upper": hi,
            "Young_Patients": len(young),
            "Young_Events": int(young.Event.sum()),
            "Young_C_Index": cindex(young),
            "Older_Patients": len(older),
            "Older_Events": int(older.Event.sum()),
            "Older_C_Index": cindex(older),
            "Fairness_Gap": fairness_gap(p),
            "Gap_CI_Lower": gap_lo,
            "Gap_CI_Upper": gap_hi,
            "Three_Year_AUROC": (
                r3[2] if r3 is not None else np.nan
            ),
            "Five_Year_AUROC": (
                r5[2] if r5 is not None else np.nan
            ),
            "Valid_C_Index_Bootstraps": valid_boot,
            "Valid_Gap_Bootstraps": gap_valid,
            "Total_Parameters":
                agents.loc[stain, "Total_Parameters"],
            "Trainable_Parameters":
                agents.loc[stain, "Trainable_Parameters"]
        })

    agent_metrics = pd.DataFrame(agent_records)

    agent_metrics.to_csv(
        F2 / "Complete_Agent_Performance.csv",
        index=False
    )

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))

    for j, stain in enumerate(STAINS):

        h = pd.read_csv(
            S2 / f"{stain}_Agent"
            / "Training_History.csv"
        )

        for ax, column in zip(
            axes,
            ["Train_Loss", "C_Index", "Fairness_Gap"]
        ):

            ax.plot(
                h.Epoch, h[column],
                color=COLORS[j],
                label=NAMES[j],
                linewidth=1.6
            )

    for ax, label in zip(
        axes,
        ["Training loss", "Validation C-index",
         "Age fairness gap"]
    ):

        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.grid(alpha=0.15)
        ax.legend(frameon=False, fontsize=7)

    save(fig, F2, "01_Agent_Training_Convergence.png")

    fig, ax = plt.subplots(figsize=(8, 5))

    for i, row in agent_metrics.iterrows():

        ax.scatter(
            row.C_Index, i,
            color=COLORS[i], s=65, zorder=3
        )

        if np.isfinite(row.CI_Lower):

            ax.hlines(
                i, row.CI_Lower, row.CI_Upper,
                color=COLORS[i], linewidth=2
            )

    ax.set_yticks(range(6), NAMES)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    ax.axvline(0.5, color="gray", linestyle="--")
    ax.set_xlabel("Survival C-index with 95% bootstrap CI")
    ax.grid(axis="x", alpha=0.15)

    save(fig, F2, "02_Agent_C_Index_Confidence_Intervals.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for shift, column, label, color in [
        (-0.18, "Young_C_Index", "Age < 60", "#4477AA"),
        (0.18, "Older_C_Index", "Age >= 60", "#CC6677")
    ]:

        axes[0].bar(
            x+shift, agent_metrics[column],
            width=0.36, color=color, label=label
        )

    axes[0].set_ylabel("Age-group C-index")
    axes[0].legend(frameon=False)

    axes[1].bar(
        x, agent_metrics.Fairness_Gap,
        color="#66AA88", width=0.65
    )

    axes[1].set_ylabel("Absolute age C-index gap")

    for ax in axes:

        ax.set_xticks(x, NAMES)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.15)

    save(fig, F2, "03_Agent_Demographic_Fairness.png")

    routing = read_csv(
        EXP / "Extracted_Features/Live_Agentic_Routing.csv"
    )

    rv = routing[
        routing.Split == "Validation"
    ].copy()

    assert set(rv.Patient_ID).issubset(val_ids)

    rv["Accepted"] = rv.Selected_Agent.ne("Abstained")

    rv["Correct"] = (
        rv.Selected_Agent == rv.Actual_Modality
    )

    route_cm = pd.crosstab(
        rv.Actual_Modality, rv.Selected_Agent
    ).reindex(
        index=STAINS,
        columns=STAINS+["Abstained"],
        fill_value=0
    )

    route_cm.to_csv(
        F2 / "Routing_Confusion_Matrix.csv"
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        route_cm, annot=True, fmt="d",
        cmap="Blues",
        xticklabels=NAMES+["Abstained"],
        yticklabels=NAMES,
        ax=ax
    )

    ax.set_xlabel("Selected agent")
    ax.set_ylabel("Actual staining modality")

    save(fig, F2, "04_Agentic_Routing_Confusion_Matrix.png")

    decisions = pd.crosstab(
        rv.Actual_Modality, rv.Action
    ).reindex(
        index=STAINS,
        columns=[
            "Direct_Routing", "Reanalysis", "Abstained"
        ],
        fill_value=0
    )

    decisions.to_csv(F2 / "Routing_Decisions.csv")

    decisions.index = NAMES

    ax = decisions.plot(
        kind="bar", stacked=True,
        figsize=(9, 5),
        color=["#168B78", "#5488BB", "#DD9944"]
    )

    ax.tick_params(axis="x", rotation=0)
    ax.set_xlabel("Staining modality")
    ax.set_ylabel("Patient-modality bags")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.15)

    save(ax.figure, F2, "05_Agentic_Routing_Decisions.png")

    routing_records = []

    for stain, p in rv.groupby("Actual_Modality"):

        accepted = p[p.Accepted]

        routing_records.append({
            "Modality": stain,
            "Bags": len(p),
            "Coverage": p.Accepted.mean(),
            "Overall_Accuracy": p.Correct.mean(),
            "Accepted_Accuracy": (
                accepted.Correct.mean()
                if len(accepted) else np.nan
            ),
            "Mean_Confidence": p.Confidence.mean(),
            "Mean_Patches_Consulted":
                p.Patches_Consulted.mean()
        })

    pd.DataFrame(routing_records).to_csv(
        F2 / "Modality_Wise_Routing_Performance.csv",
        index=False
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    for ax, horizon in zip(axes, [3, 5]):

        for j, stain in enumerate(STAINS):

            p = agent_predictions[stain]

            training = manifest[
                manifest.Split.eq("Train")
                & manifest.Modality.eq(stain)
            ][["Patient_ID", "OS", "Event"]].drop_duplicates(
                "Patient_ID"
            )

            result = ipcw_roc(p, training, horizon)

            if result is None:
                continue

            fpr, tpr, score = result

            ax.plot(
                fpr, tpr,
                color=COLORS[j],
                label=f"{NAMES[j]} ({score:.3f})"
            )

        ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
        ax.set_title(f"{horizon}-Year Survival ROC")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.legend(frameon=False, fontsize=8)

    save(fig, F2, "06_Agent_Time_Dependent_ROC.png")

    total = agent_metrics.Total_Parameters.to_numpy()
    trainable = agent_metrics.Trainable_Parameters.to_numpy()

    percentage = 100*trainable/total

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    axes[0].bar(
        NAMES, trainable/1000,
        color=COLORS
    )

    axes[0].set_ylabel("Trainable parameters (thousands)")

    bars = axes[1].bar(
        NAMES, percentage,
        color=COLORS
    )

    axes[1].bar_label(
        bars, fmt="%.3f%%", padding=3, fontsize=8
    )

    axes[1].set_ylabel("Trainable parameter percentage")
    axes[1].set_ylim(0, percentage.max()*1.25)

    for ax in axes:
        ax.grid(axis="y", alpha=0.15)

    save(fig, F2, "07_FairLoRA_Parameter_Efficiency.png")

    train = read_csv(
        S3 / "Training_Survival_Predictions.csv"
    )

    val = read_csv(
        S3 / "Validation_Survival_Predictions.csv"
    )

    assert train.Patient_ID.is_unique
    assert val.Patient_ID.is_unique

    assert set(train.Patient_ID).issubset(train_ids) and len(train) > 0
    assert set(val.Patient_ID).issubset(val_ids) and len(val) > 0

    assert not set(train.Patient_ID) & set(val.Patient_ID)

    assert np.isfinite(train.Risk).all()
    assert np.isfinite(val.Risk).all()

    assert np.isclose(
        cindex(val),
        summary.Final_C_Index,
        atol=1e-5
    )

    for frame in [train, val]:

        for stain in STAINS:

            frame[f"Available_{stain}"] = bool_array(
                frame[f"Available_{stain}"]
            )

    weight_cols = [f"Weight_{s}" for s in STAINS]
    available_cols = [f"Available_{s}" for s in STAINS]

    weights = val[weight_cols].to_numpy(float)
    available = val[available_cols].to_numpy(bool)

    assert np.allclose(weights.sum(1), 1, atol=1e-6)
    assert np.allclose(weights[~available], 0)

    with np.load(
        EXP / "Extracted_Features/Patient_Embeddings.npz",
        allow_pickle=False
    ) as data:

        ids = data["patient_ids"].astype(str)
        splits = data["splits"].astype(str)
        natural_mask = data["natural_mask"].copy()

    assert len(set(ids)) == len(ids)
    assert set(ids[splits == "Validation"]) == val_ids

    lookup = {
        pid: i for i, pid in enumerate(ids)
    }

    natural = np.stack([
        natural_mask[lookup[pid]]
        for pid in val.Patient_ID
    ])

    for j, stain in enumerate(STAINS):

        val[f"Natural_{stain}"] = natural[:, j]

    assert np.array_equal(
        natural.sum(1),
        val.Natural_Modality_Count.to_numpy()
    )

    h3 = pd.read_csv(
        S3 / "Training_History.csv"
    )

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))

    columns = [
        ("Train_Loss", "Total training loss"),
        ("Train_Cox_Loss", "Training Cox loss"),
        ("Validation_Cox_Loss", "Validation Cox loss"),
        ("Train_C_Index", "Training C-index"),
        ("C_Index", "Validation C-index"),
        ("Fairness_Gap", "Validation age fairness gap")
    ]

    for ax, (column, label) in zip(
        axes.flat, columns
    ):

        ax.plot(
            h3.Epoch, h3[column],
            color="#4477AA", linewidth=1.8
        )

        ax.axvline(
            s3_ckpt["epoch"],
            color="gray",
            linestyle="--",
            alpha=0.6
        )

        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.grid(alpha=0.15)

    save(fig, F3, "01_Fusion_Training_Convergence.png")

    ordered = val.sort_values(
        ["Routed_Modality_Count", "Risk"],
        ascending=False
    )

    fig, ax = plt.subplots(figsize=(8, 8))

    sns.heatmap(
        ordered[weight_cols],
        mask=~ordered[available_cols].to_numpy(bool),
        annot=True, fmt=".2f",
        cmap="YlGnBu", vmin=0, vmax=1,
        xticklabels=NAMES,
        yticklabels=[
            f"P{i+1:02d}"
            for i in range(len(ordered))
        ],
        linewidths=0.4,
        annot_kws={"fontsize": 8},
        cbar_kws={"label": "Attention weight"},
        ax=ax
    )

    ax.set_facecolor("#E5E7EB")
    ax.set_xlabel("Staining modality")
    ax.set_ylabel("Validation patient")

    save(fig, F3, "02_Patient_Modality_Attention_Heatmap.png")

    ordered.to_csv(
        F3 / "Attention_Heatmap_Patient_Order.csv",
        index=False
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 7))

    for ax, columns, title in [
        (
            axes[0],
            [f"Natural_{s}" for s in STAINS],
            "Natural availability"
        ),
        (
            axes[1],
            available_cols,
            "Successfully routed"
        )
    ]:

        sns.heatmap(
            ordered[columns].astype(int),
            cmap=["#E5E7EB", "#397F8D"],
            vmin=0, vmax=1,
            cbar=False,
            xticklabels=NAMES,
            yticklabels=False,
            linewidths=0.4,
            ax=ax
        )

        ax.set_title(title)
        ax.set_xlabel("Staining modality")

    axes[0].set_ylabel("Validation patients")

    save(fig, F3, "03_Natural_and_Routed_Availability.png")

    fig, ax = plt.subplots(figsize=(9, 5))

    importance_records = []

    for j, stain in enumerate(STAINS):

        w = weights[available[:, j], j]

        importance_records.append({
            "Modality": stain,
            "Mean_Weight_All": weights[:, j].mean(),
            "Mean_Weight_When_Available": (
                w.mean() if len(w) else np.nan
            ),
            "Available_Patients": len(w)
        })

        if len(w):

            bp = ax.boxplot(
                w,
                positions=[j+1],
                widths=0.5,
                patch_artist=True,
                showmeans=True
            )

            bp["boxes"][0].set_facecolor(COLORS[j])

            ax.scatter(
                rng.normal(j+1, 0.04, len(w)),
                w, s=15,
                color=COLORS[j], alpha=0.5
            )

    ax.set_xticks(range(1, 7), NAMES)
    ax.set_ylabel("Attention weight when available")
    ax.set_ylim(0, 1.03)
    ax.grid(axis="y", alpha=0.15)

    save(fig, F3, "04_Modality_Attention_Distributions.png")

    pd.DataFrame(importance_records).to_csv(
        F3 / "Modality_Attention_Statistics.csv",
        index=False
    )

    event_times = np.asarray(
        s3_ckpt["baseline_event_times"]
    )

    hazard = np.asarray(
        s3_ckpt["baseline_cumulative_hazard"]
    )

    risk_center = float(s3_ckpt["risk_center"])

    max_followup = float(
        s3_ckpt["maximum_training_followup"]
    )

    risk_threshold = float(
        s3_ckpt["risk_threshold"]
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

    for horizon in [3, 5]:

        assert np.allclose(
            survival_probability(
                val.Risk, horizon
            )[:, 0],
            val[f"Survival_{horizon}Y"],
            atol=1e-5
        )

    ct, cs = km_curve(train, censoring=True)
    kt, ks = km_curve(train)

    def horizon_metrics(frame, horizon):

        t = frame.OS.to_numpy()
        e = frame.Event.to_numpy()

        cases = (t <= horizon) & (e == 1)
        controls = t > horizon

        result = {
            "Horizon": horizon,
            "Observed_Deaths": int(cases.sum()),
            "Known_Survivors": int(controls.sum()),
            "Early_Censored": int(
                len(frame)-cases.sum()-controls.sum()
            ),
            "AUROC": np.nan,
            "Brier": np.nan,
            "KM_Baseline_Brier": np.nan
        }

        if (
            horizon >= max_followup
            or horizon >= t.max()
        ):
            return result

        cg = step_value(
            ct, cs, t[cases], side="left"
        )

        sg = float(step_value(ct, cs, horizon))

        if np.any(cg <= 0) or sg <= 0:
            return result

        p = survival_probability(
            frame.Risk, horizon
        )[:, 0]

        result["Brier"] = (
            np.sum(p[cases]**2/cg)
            +np.sum((1-p[controls])**2/sg)
        )/len(frame)

        km_ref = float(
            step_value(kt, ks, horizon)
        )

        result["KM_Baseline_Brier"] = (
            np.sum(km_ref**2/cg)
            +controls.sum()*(1-km_ref)**2/sg
        )/len(frame)

        roc = ipcw_roc(frame, train, horizon)

        if roc is not None:
            result["AUROC"] = roc[2]

        return result

    fig, ax = plt.subplots(figsize=(7, 6))

    for horizon, color in zip([3, 5], COLORS[:2]):

        result = ipcw_roc(val, train, horizon)

        if result is not None:

            fpr, tpr, score = result

            ax.plot(
                fpr, tpr,
                color=color, linewidth=2.2,
                label=f"{horizon}-year AUROC = {score:.3f}"
            )

    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)

    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.15)

    save(fig, F3, "05_Survival_ROC_Curves.png")

    horizon_results = pd.DataFrame([
        horizon_metrics(val, horizon)
        for horizon in [3, 5]
    ])

    horizon_results.to_csv(
        F3 / "Survival_Horizon_Metrics.csv",
        index=False
    )

    time_results = pd.DataFrame([
        horizon_metrics(val, h)
        for h in np.linspace(1, 5, 81)
    ])

    time_results.to_csv(
        F3 / "Time_Dependent_Performance.csv",
        index=False
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    axes[0].plot(
        time_results.Horizon,
        time_results.AUROC,
        color="#4477AA", linewidth=2
    )

    axes[0].axhline(
        0.5, color="gray", linestyle="--"
    )

    axes[0].set_ylabel("Time-dependent AUROC")
    axes[0].set_ylim(0, 1.03)

    axes[1].plot(
        time_results.Horizon,
        time_results.Brier,
        color="#4477AA", linewidth=2,
        label="Proposed framework"
    )

    axes[1].plot(
        time_results.Horizon,
        time_results.KM_Baseline_Brier,
        color="#CC6677",
        linestyle="--",
        label="Training Kaplan-Meier baseline"
    )

    axes[1].set_ylabel("IPCW Brier score")
    axes[1].legend(frameon=False, fontsize=8)

    for ax in axes:

        ax.set_xlabel("Time (years)")
        ax.grid(alpha=0.15)

    save(fig, F3, "06_Time_Dependent_AUROC_and_Brier.png")

    ibs = np.nan
    baseline_ibs = np.nan

    if np.isfinite(
        time_results[["Brier", "KM_Baseline_Brier"]]
    ).all().all():

        integrate = getattr(np, "trapezoid", None)

        if integrate is None:
            integrate = np.trapz

        t = time_results.Horizon.to_numpy()

        ibs = integrate(
            time_results.Brier, t
        )/(t[-1]-t[0])

        baseline_ibs = integrate(
            time_results.KM_Baseline_Brier, t
        )/(t[-1]-t[0])

    val["Risk_Group"] = np.where(
        val.Risk >= risk_threshold,
        "High Risk", "Low Risk"
    )

    fig, ax = plt.subplots(figsize=(7.5, 5.5))

    km_records = []

    for group, color in [
        ("Low Risk", "#4477AA"),
        ("High Risk", "#CC6677")
    ]:

        p = val[val.Risk_Group == group]

        if p.empty:
            continue

        t, s = km_curve(p)

        ax.step(
            t, s, where="post",
            color=color, linewidth=2,
            label=f"{group} (n={len(p)})"
        )

        censored = p.loc[p.Event == 0, "OS"]

        ax.scatter(
            censored,
            step_value(t, s, censored),
            marker="+", color=color
        )

        for a, b in zip(t, s):

            km_records.append({
                "Risk_Group": group,
                "Time": a,
                "Survival_Probability": b
            })

    ax.set_xlabel("Follow-up time (years)")
    ax.set_ylabel("Overall survival probability")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    ax.grid(alpha=0.15)

    save(fig, F3, "07_Kaplan_Meier_Survival_Curves.png")

    pd.DataFrame(km_records).to_csv(
        F3 / "Kaplan_Meier_Curve_Data.csv",
        index=False
    )

    ranked = val.sort_values("Risk")

    selected = ranked.iloc[
        np.linspace(
            0, len(ranked)-1, 6
        ).round().astype(int)
    ]

    horizons = np.linspace(
        0, min(10, max_followup), 201
    )

    curves = survival_probability(
        selected.Risk, horizons
    )

    fig, ax = plt.subplots(figsize=(8, 5.5))

    curve_records = []

    for i, row in enumerate(selected.itertuples()):

        ax.step(
            horizons, curves[i], where="post",
            color=COLORS[i], linewidth=1.8,
            label=f"Patient {i+1} | Risk {row.Risk:.2f}"
        )

        for t, s in zip(horizons, curves[i]):

            curve_records.append({
                "Patient_ID": row.Patient_ID,
                "Time_Years": t,
                "Predicted_Survival": s
            })

    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Predicted survival probability")
    ax.set_ylim(0, 1.03)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.15)

    save(fig, F3, "08_Individual_Survival_Curves.png")

    pd.DataFrame(curve_records).to_csv(
        F3 / "Individual_Survival_Curve_Data.csv",
        index=False
    )

    fair_records = []

    for name, p in tqdm([
        ("Overall", val),
        ("Age < 60", val[val.Age_Group == 0]),
        ("Age >= 60", val[val.Age_Group == 1])
    ], desc="Stage 3 fairness bootstrapping"):

        lo, hi, n = bootstrap(p)

        fair_records.append({
            "Group": name,
            "Patients": len(p),
            "Events": int(p.Event.sum()),
            "C_Index": cindex(p),
            "CI_Lower": lo,
            "CI_Upper": hi,
            "Valid_Bootstraps": n
        })

    fair = pd.DataFrame(fair_records)

    gap_lo, gap_hi, gap_valid = bootstrap(
        val, fairness_gap
    )

    fair.to_csv(
        F3 / "Age_Subgroup_Performance.csv",
        index=False
    )

    pd.DataFrame([{
        "Fairness_Gap": fairness_gap(val),
        "CI_Lower": gap_lo,
        "CI_Upper": gap_hi,
        "Valid_Bootstraps": gap_valid
    }]).to_csv(
        F3 / "Fairness_Gap_Confidence_Interval.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    for i, row in fair.iterrows():

        ax.scatter(
            row.C_Index, i,
            color=COLORS[i], s=70, zorder=3
        )

        if np.isfinite(row.CI_Lower):

            ax.hlines(
                i, row.CI_Lower, row.CI_Upper,
                color=COLORS[i], linewidth=2
            )

    ax.set_yticks(
        range(3),
        [
            f"{r.Group} (n={r.Patients}, events={r.Events})"
            for r in fair.itertuples()
        ]
    )

    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    ax.axvline(0.5, color="gray", linestyle="--")
    ax.set_xlabel("C-index with 95% bootstrap CI")
    ax.grid(axis="x", alpha=0.15)

    save(fig, F3, "09_Age_Fairness_Confidence_Intervals.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    calibration_records = []

    for ax, horizon in zip(axes, [3, 5]):

        p = val.copy()

        p["Probability"] = (
            1-p[f"Survival_{horizon}Y"]
        )

        p["Bin"] = pd.qcut(
            p.Probability, 3, duplicates="drop"
        )

        points = []

        for group, sub in p.groupby(
            "Bin", observed=True
        ):

            t, s = km_curve(sub)

            if sub.OS.max() < horizon and s[-1] > 0:
                continue

            expected = sub.Probability.mean()

            observed = 1-float(
                step_value(t, s, horizon)
            )

            row = {
                "Horizon_Years": horizon,
                "Patients": len(sub),
                "Predicted_Event_Probability": expected,
                "Observed_KM_Event_Probability": observed
            }

            points.append(row)
            calibration_records.append(row)

        ax.plot(
            [0, 1], [0, 1],
            "k--", alpha=0.4,
            label="Perfect calibration"
        )

        if points:

            p = pd.DataFrame(points)

            ax.plot(
                p.Predicted_Event_Probability,
                p.Observed_KM_Event_Probability,
                "o-", color="#4477AA",
                linewidth=2,
                label="Proposed framework"
            )

            for row in p.itertuples():

                ax.annotate(
                    f"n={row.Patients}",
                    (
                        row.Predicted_Event_Probability,
                        row.Observed_KM_Event_Probability
                    ),
                    xytext=(5, 5),
                    textcoords="offset points",
                    fontsize=8
                )

        ax.set_title(f"{horizon}-Year Calibration")
        ax.set_xlabel("Predicted death probability")
        ax.set_ylabel("KM-observed death probability")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.15)

    save(fig, F3, "10_Survival_Probability_Calibration.png")

    pd.DataFrame(calibration_records).to_csv(
        F3 / "Survival_Calibration_Results.csv",
        index=False
    )

    matched_records = []

    for stain in tqdm(
        STAINS, desc="Paired agent-fusion bootstrapping"
    ):

        p = agent_predictions[stain]

        matched = val.merge(
            p[["Patient_ID", "OS", "Event", "Risk"]],
            on="Patient_ID",
            suffixes=("_Fusion", "_Agent"),
            validate="one_to_one"
        )

        assert np.allclose(
            matched.OS_Fusion, matched.OS_Agent
        )

        assert matched.Event_Fusion.eq(
            matched.Event_Agent
        ).all()

        matched = matched.rename(columns={
            "OS_Fusion": "OS",
            "Event_Fusion": "Event"
        })

        agent_c = cindex(
            matched, "Risk_Agent"
        )

        fusion_c = cindex(
            matched, "Risk_Fusion"
        )

        def paired_difference(frame):

            return (
                cindex(frame, "Risk_Fusion")
                -cindex(frame, "Risk_Agent")
            )

        lo, hi, n = bootstrap(
            matched, paired_difference
        )

        matched_records.append({
            "Agent": stain,
            "Matched_Patients": len(matched),
            "Events": int(matched.Event.sum()),
            "Agent_C_Index": agent_c,
            "Fusion_C_Index": fusion_c,
            "Difference": fusion_c-agent_c,
            "Difference_CI_Lower": lo,
            "Difference_CI_Upper": hi,
            "Valid_Bootstraps": n
        })

    matched_metrics = pd.DataFrame(matched_records)

    matched_metrics.to_csv(
        F3 / "Matched_Agent_Fusion_Comparison.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    for shift, column, label, color in [
        (-0.18, "Agent_C_Index", "Individual agent", "#4477AA"),
        (0.18, "Fusion_C_Index", "Adaptive fusion", "#66AA88")
    ]:

        bars = ax.bar(
            x+shift,
            matched_metrics[column],
            width=0.36,
            color=color, label=label
        )

        ax.bar_label(
            bars, fmt="%.3f",
            padding=2, fontsize=8
        )

    ax.set_xticks(x, NAMES)
    ax.set_ylabel("Matched-patient C-index")
    ax.set_ylim(0, 1.1)
    ax.axhline(0.5, color="gray", linestyle="--")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.15)

    save(fig, F3, "11_Matched_Agent_vs_Fusion.png")

    val["Modality_Group"] = pd.cut(
        val.Natural_Modality_Count,
        bins=[0, 3, 5, 6],
        labels=["1-3", "4-5", "6"]
    )

    modality_records = []

    for group, p in val.groupby(
        "Modality_Group", observed=True
    ):

        modality_records.append({
            "Natural_Modalities": str(group),
            "Patients": len(p),
            "Events": int(p.Event.sum()),
            "C_Index": cindex(p)
        })

    modality_metrics = pd.DataFrame(modality_records)

    modality_metrics.to_csv(
        F3 / "Natural_Modality_Performance.csv",
        index=False
    )

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))

    bars = axes[0].bar(
        modality_metrics.Natural_Modalities,
        modality_metrics.Patients,
        color="#4477AA"
    )

    axes[0].bar_label(bars, padding=3)
    axes[0].set_ylabel("Validation patients")

    axes[0].set_ylim(
        0, modality_metrics.Patients.max()*1.2
    )

    for i, row in modality_metrics.iterrows():

        if np.isfinite(row.C_Index):

            axes[1].bar(
                i, row.C_Index,
                color="#66AA88"
            )

            axes[1].text(
                i, row.C_Index+0.03,
                f"{row.C_Index:.3f}",
                ha="center"
            )

        else:

            axes[1].text(i, 0.05, "N/A", ha="center")

    axes[1].set_xticks(
        range(len(modality_metrics)),
        modality_metrics.Natural_Modalities
    )

    axes[1].axhline(
        0.5, color="gray", linestyle="--"
    )

    axes[1].set_ylabel("Survival C-index")
    axes[1].set_ylim(0, 1.1)

    for ax in axes:

        ax.set_xlabel("Naturally available modalities")
        ax.grid(axis="y", alpha=0.15)

    save(fig, F3, "12_Natural_Modality_Count_Performance.png")

    fig, ax = plt.subplots(figsize=(7.5, 5))

    for event, label, color, marker in [
        (1, "Observed death", "#CC6677", "o"),
        (0, "Censored", "#4477AA", "^")
    ]:

        p = val[val.Event == event]

        ax.scatter(
            p.OS, p.Risk,
            color=color, marker=marker,
            s=60, alpha=0.85,
            label=label
        )

    ax.axhline(
        risk_threshold,
        linestyle="--",
        color="gray",
        label="Training-derived risk threshold"
    )

    ax.set_xlabel("Observed follow-up duration (years)")
    ax.set_ylabel("Predicted survival log-risk")
    ax.legend(frameon=False)
    ax.grid(alpha=0.15)

    save(fig, F3, "13_Risk_vs_Survival_Duration.png")

    accepted = rv[rv.Accepted]

    stage2_summary = {
        "Mean_Agent_C_Index": agent_metrics.C_Index.mean(),
        "Best_Agent_C_Index": agent_metrics.C_Index.max(),
        "Mean_Agent_Fairness_Gap":
            agent_metrics.Fairness_Gap.mean(),
        "Routing_Bags": len(rv),
        "Routing_Coverage": rv.Accepted.mean(),
        "Overall_Routing_Accuracy": rv.Correct.mean(),
        "Accepted_Routing_Accuracy":
            accepted.Correct.mean(),
        "Abstention_Rate": (~rv.Accepted).mean(),
        "Mean_Patches_Consulted":
            rv.Patches_Consulted.mean()
    }

    stage3_summary = {
        "Best_Fusion_Epoch": s3_ckpt["epoch"],
        "Validation_Patients": len(val),
        "Validation_Events": int(val.Event.sum()),
        "Patient_Coverage": len(val)/len(val_ids),
        "Final_C_Index": cindex(val),
        "C_Index_CI_Lower": fair.iloc[0].CI_Lower,
        "C_Index_CI_Upper": fair.iloc[0].CI_Upper,
        "Young_C_Index": fair.iloc[1].C_Index,
        "Older_C_Index": fair.iloc[2].C_Index,
        "Fairness_Gap": fairness_gap(val),
        "Fairness_Gap_CI_Lower": gap_lo,
        "Fairness_Gap_CI_Upper": gap_hi,
        "Valid_Fairness_Bootstraps": gap_valid,
        "Three_Year_AUROC": horizon_results.iloc[0].AUROC,
        "Five_Year_AUROC": horizon_results.iloc[1].AUROC,
        "Three_Year_Brier": horizon_results.iloc[0].Brier,
        "Five_Year_Brier": horizon_results.iloc[1].Brier,
        "IBS_1_to_5_Years": ibs,
        "KM_Baseline_IBS_1_to_5_Years": baseline_ibs,
        "Fusion_Parameters": int(summary.Fusion_Parameters)
    }

    pd.DataFrame([stage2_summary]).to_csv(
        F2 / "Complete_Stage2_Performance.csv",
        index=False
    )

    pd.DataFrame([stage3_summary]).to_csv(
        F3 / "Complete_Stage3_Performance.csv",
        index=False
    )

    complete = {
        "Model": "Swin Transformer-Tiny",
        "Experiment": "Leakage-Free Validation",
        **stage1_summary,
        **stage2_summary,
        **stage3_summary,
        "Total_Unique_Parameters":
            int(summary.Total_Unique_Parameters),
        "Training_Validation_Overlap": 0
    }

    pd.DataFrame([complete]).to_csv(
        OUT / "Complete_Leakage_Free_Performance.csv",
        index=False
    )

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))

    panels = [
        (
            "Stain Classification",
            ["Accuracy", "F1", "AUROC"],
            [
                stage1_summary["Stain_Accuracy"],
                stage1_summary["Stain_Macro_F1"],
                stage1_summary["Stain_Macro_AUROC"]
            ]
        ),
        (
            "Nuclei Segmentation",
            ["Dice", "IoU"],
            [
                stage1_summary["Segmentation_Dice"],
                stage1_summary["Segmentation_IoU"]
            ]
        ),
        (
            "Agentic Routing",
            ["Coverage", "Overall", "Accepted"],
            [
                stage2_summary["Routing_Coverage"],
                stage2_summary["Overall_Routing_Accuracy"],
                stage2_summary["Accepted_Routing_Accuracy"]
            ]
        ),
        (
            "Survival Discrimination",
            ["C-index", "3Y AUC", "5Y AUC"],
            [
                stage3_summary["Final_C_Index"],
                stage3_summary["Three_Year_AUROC"],
                stage3_summary["Five_Year_AUROC"]
            ]
        ),
        (
            "Demographic Fairness",
            ["Younger", "Older", "Gap"],
            [
                stage3_summary["Young_C_Index"],
                stage3_summary["Older_C_Index"],
                stage3_summary["Fairness_Gap"]
            ]
        ),
        (
            "Survival Prediction Error",
            ["3Y Brier", "5Y Brier", "IBS"],
            [
                stage3_summary["Three_Year_Brier"],
                stage3_summary["Five_Year_Brier"],
                stage3_summary["IBS_1_to_5_Years"]
            ]
        )
    ]

    for ax, (title, labels, values) in zip(
        axes.flat, panels
    ):

        bars = ax.bar(
            labels, values,
            color=COLORS[:len(labels)],
            width=0.60
        )

        ax.bar_label(
            bars, fmt="%.3f",
            fontsize=8, padding=3
        )

        ax.set_title(title)
        ax.set_ylim(0, 1.12)
        ax.grid(axis="y", alpha=0.15)

    save(fig, OUT, "Complete_Three_Stage_Performance.png")

    print("\n" + "="*75)
    print("STAGE 1: MORPHOLOGICAL LEARNING")
    print("="*75)

    print(pd.Series(stage1_summary).to_string())

    print("\nSTAIN-WISE CLASSIFICATION")
    print(stain_metrics.round(4).to_string(index=False))

    print("\nMORPHOLOGY REGRESSION")
    print(morph_metrics.round(4).to_string(index=False))

    print("\n" + "="*75)
    print("STAGE 2: AGENTIC AI + FAIRLORA")
    print("="*75)

    print(agent_metrics[[
        "Agent", "Patients", "Events",
        "C_Index", "CI_Lower", "CI_Upper",
        "Young_C_Index", "Older_C_Index",
        "Fairness_Gap",
        "Three_Year_AUROC", "Five_Year_AUROC"
    ]].round(4).to_string(index=False))

    print("\nROUTING PERFORMANCE")
    print(pd.Series(stage2_summary).to_string())

    print("\n" + "="*75)
    print("STAGE 3: MODALITY-AWARE SURVIVAL FUSION")
    print("="*75)

    print(pd.Series(stage3_summary).to_string())

    print("\nMATCHED AGENT VS FUSION")
    print(matched_metrics.round(4).to_string(index=False))

    print("\nAGE FAIRNESS")
    print(fair.round(4).to_string(index=False))

    print("\nNATURAL MODALITY PERFORMANCE")
    print(modality_metrics.round(4).to_string(index=False))

    status = {
        "evaluation_completed": True,
        "model": MODEL_ID,
        "experiment": "Leakage-Free Validation",
        "training_patients": len(train_ids),
        "validation_patients": len(val_ids),
        "training_validation_overlap": 0,
        "bootstrap_iterations": BOOTSTRAPS,
        "stage1_checkpoint_epoch": s1_ckpt["epoch"],
        "stage3_checkpoint_epoch": s3_ckpt["epoch"],
        "figures_generated": len(generated_figures),
        "figure_resolution_dpi": DPI,
        "figure_paths": generated_figures,
        "model_retraining": False,
        "model_parameters_modified": False,
        "synthetic_missing_modalities": False,
        "test_images_accessed": False,
        "leakage_experiment_used": False
    }

    assert all(
        Path(p).is_file()
        for p in generated_figures
    )

    (OUT / "Evaluation_Status.json").write_text(
        json.dumps(status, indent=4)
    )

    print("\n" + "="*75)
    print("LEAKAGE-FREE EVALUATION COMPLETED")
    print("="*75)

    print("Backbone: Swin Transformer-Tiny")
    print("Stage 1 evaluated: Yes")
    print("Stage 2 evaluated: Yes")
    print("Stage 3 evaluated: Yes")
    print("Training-validation overlap: 0")
    print("Test images accessed: No")
    print("Retraining performed: No")
    print("Artificial missing modalities: No")
    print("Bootstrap iterations: 2000")
    print("Figures generated:", len(generated_figures))
    print("Figure resolution: 1000 DPI")
    print("All results saved to:", OUT)
    print("="*75)

def main():
    drive.mount("/content/drive")
    train_and_benchmark()
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    evaluate_validation()

if __name__ == "__main__":
    main()
