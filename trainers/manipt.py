import hashlib
import json
from collections import OrderedDict
import os.path as osp
from pathlib import Path
import warnings

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast

from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.optim import build_optimizer, build_lr_scheduler
from dassl.utils import load_checkpoint

from clip import clip


_MANIPT_CLASS_BUFFER_KEYS = {
    "prompt_learner.token_prefix",
    "prompt_learner.token_suffix",
}
_SEMANTIC_PROMPT_FILE_STEMS = {
    "Caltech101": "caltech",
    "DescribableTextures": "dtd",
    "EuroSAT": "eurosat",
    "FGVCAircraft": "fgvc",
    "Food101": "food101",
    "ImageNet": "imagenet",
    "ImageNetA": "imagenet_a",
    "ImageNetR": "imagenet_r",
    "ImageNetSketch": "imagenet_sketch",
    "ImageNetV2": "imagenetv2",
    "OxfordFlowers": "oxford_flowers",
    "OxfordPets": "oxford_pets",
    "StanfordCars": "stanford_cars",
    "SUN397": "sun397",
    "UCF101": "ucf101",
}


def _expand_ctx_init_embeddings(source_embeddings, target_ctx):
    if source_embeddings.size(0) >= target_ctx:
        return source_embeddings[:target_ctx].clone()

    repeats = (target_ctx + source_embeddings.size(0) - 1) // source_embeddings.size(0)
    expanded = source_embeddings.repeat(repeats, 1)
    return expanded[:target_ctx].clone()


def _build_standard_clip_model(backbone_name):
    model_path = clip._download(clip._MODELS[backbone_name])

    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    design_details = {
        "trainer": "IVLP",
        "vision_depth": 0,
        "language_depth": 0,
        "vision_ctx": 0,
        "language_ctx": 0,
    }
    return clip.build_model(state_dict or model.state_dict(), design_details)


def _resolve_semantic_prompt_file(dataset_name):
    prompt_stem = _SEMANTIC_PROMPT_FILE_STEMS.get(dataset_name)
    if prompt_stem is None:
        raise ValueError(
            f"Semantic reference prompts are not available for dataset {dataset_name}"
        )

    filename = f"{prompt_stem}_prompt.json"
    repo_root = Path(__file__).resolve().parents[1]
    candidates = [
        Path("gpt_file") / filename,
        repo_root / "gpt_file" / filename,
    ]
    prompt_path = next((candidate for candidate in candidates if candidate.exists()), None)
    if prompt_path is None:
        raise FileNotFoundError(
            f"Missing semantic reference prompt file {filename}. Tried: {[str(path) for path in candidates]}"
        )
    return prompt_path


def _build_semantic_reference_text_features(cfg, classnames, reference_model):
    prompt_path = _resolve_semantic_prompt_file(cfg.DATASET.NAME)
    prompt_sets = json.loads(prompt_path.read_text())

    cache_dir = Path(__file__).resolve().parents[1] / "cache"
    cache_dir.mkdir(exist_ok=True)
    class_signature = "||".join(name.replace("_", " ") for name in classnames).encode(
        "utf-8"
    )
    cache_signature = hashlib.md5(
        b"::".join(
            [
                cfg.DATASET.NAME.encode("utf-8"),
                cfg.TRAINER.MANIPT.SEMANTIC_REFERENCE_MODEL_NAME.encode("utf-8"),
                class_signature,
                prompt_path.read_bytes(),
            ]
        )
    ).hexdigest()[:12]
    sanitized_model_name = (
        cfg.TRAINER.MANIPT.SEMANTIC_REFERENCE_MODEL_NAME.replace("/", "_").lower()
    )
    cache_path = (
        cache_dir
        / f"{cfg.DATASET.NAME.lower()}_{sanitized_model_name}_{cache_signature}_semantic_reference.pt"
    )
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu").float()

    try:
        model_device = next(reference_model.parameters()).device
    except StopIteration:
        model_device = torch.device("cpu")

    text_features = []
    with torch.no_grad():
        for class_name in classnames:
            prompt_key = class_name.replace("_", " ")
            prompt_list = prompt_sets[prompt_key]
            tokenized_prompts = clip.tokenize(prompt_list).to(model_device)
            class_embeddings = reference_model.encode_text(tokenized_prompts).float()
            class_embeddings = F.normalize(class_embeddings, dim=-1, eps=1e-12)
            class_embedding = F.normalize(
                class_embeddings.mean(dim=0), dim=-1, eps=1e-12
            )
            text_features.append(class_embedding.cpu())

    stacked_features = torch.stack(text_features, dim=0)
    torch.save(stacked_features, cache_path)
    return stacked_features


def _build_prompt_token_buffers(classnames, prompt_prefix, n_ctx, clip_model, dtype):
    prompts = [prompt_prefix + " " + name + "." for name in classnames]
    tokenized_prompts = torch.cat([clip.tokenize(prompt) for prompt in prompts])
    with torch.no_grad():
        embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)
    token_prefix = embedding[:, :1, :]
    token_suffix = embedding[:, 1 + n_ctx :, :]
    return tokenized_prompts, token_prefix, token_suffix


def _validate_semantic_reference_mode(cfg):
    if not getattr(cfg.TRAINER.MANIPT, "SEMANTIC_REFERENCE_ENABLED", False):
        return

    semantic_model_name = getattr(
        cfg.TRAINER.MANIPT, "SEMANTIC_REFERENCE_MODEL_NAME", ""
    )
    semantic_loss_weight = getattr(
        cfg.TRAINER.MANIPT, "SEMANTIC_REFERENCE_LOSS_WEIGHT", 0.0
    )

    problems = []
    if semantic_model_name not in clip._MODELS:
        problems.append(
            f"SEMANTIC_REFERENCE_MODEL_NAME must be one of {sorted(clip._MODELS.keys())}"
        )
    if semantic_loss_weight <= 0:
        problems.append("SEMANTIC_REFERENCE_LOSS_WEIGHT must be positive")

    if problems:
        raise ValueError("; ".join(problems))


def _strip_manipt_class_buffers(state_dict):
    filtered_state_dict = OrderedDict()
    ignored_keys = []

    for key, value in state_dict.items():
        normalized_key = key[7:] if key.startswith("module.") else key
        if normalized_key in _MANIPT_CLASS_BUFFER_KEYS:
            ignored_keys.append(normalized_key)
            continue
        filtered_state_dict[normalized_key] = value

    return filtered_state_dict, ignored_keys


def _load_manipt_state_into_model(model, state_dict):
    filtered_state_dict, ignored_keys = _strip_manipt_class_buffers(state_dict)
    model_dict = model.state_dict()
    new_state_dict = OrderedDict()
    matched_layers, discarded_layers = [], list(ignored_keys)

    for key, value in filtered_state_dict.items():
        if key in model_dict and model_dict[key].size() == value.size():
            new_state_dict[key] = value
            matched_layers.append(key)
        else:
            discarded_layers.append(key)

    model_dict.update(new_state_dict)
    model.load_state_dict(model_dict)
    return matched_layers, discarded_layers


def _load_manipt_pretrained_weights(model, weight_path):
    checkpoint = load_checkpoint(weight_path)
    state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    matched_layers, discarded_layers = _load_manipt_state_into_model(model, state_dict)

    if len(matched_layers) == 0:
        warnings.warn(f"Cannot load {weight_path} (check the key names manually)")
    else:
        print(f"Successfully loaded pretrained weights from {weight_path}")
        if len(discarded_layers) > 0:
            print(
                f"Layers discarded due to unmatched keys or size: {discarded_layers}"
            )


def load_clip_to_cpu(cfg):
    backbone_name = cfg.MODEL.BACKBONE.NAME
    model_path = clip._download(clip._MODELS[backbone_name])

    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    design_details = {
        "trainer": "ManiPT",
        "vision_depth": cfg.TRAINER.MANIPT.PROMPT_DEPTH,
        "language_depth": cfg.TRAINER.MANIPT.PROMPT_DEPTH,
        "vision_ctx": cfg.TRAINER.MANIPT.N_CTX,
        "language_ctx": cfg.TRAINER.MANIPT.N_CTX,
    }
    return clip.build_model(state_dict or model.state_dict(), design_details)


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts, cross_prompts_text_deeper):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)
        combined = [x, cross_prompts_text_deeper]
        outputs = self.transformer(combined)
        x = outputs[0]
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).type(self.dtype)
        return x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection


class CrossModalPromptLearner(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        assert cfg.TRAINER.MANIPT.PROMPT_DEPTH >= 1, (
            "In Independent VL prompting, Language prompt depth should be >=1"
            "\nPlease use VPT trainer if you want to learn only vision branch"
        )

        n_ctx = cfg.TRAINER.MANIPT.N_CTX
        ctx_init = cfg.TRAINER.MANIPT.CTX_INIT
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        v_dim = 768
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = cfg.INPUT.SIZE[0]
        self.cross_prompts_depth = cfg.TRAINER.MANIPT.PROMPT_DEPTH
        assert cfg_imsize == clip_imsize, (
            f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"
        )

        if ctx_init:
            ctx_init = ctx_init.replace("_", " ")
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            eot_idx = prompt[0].argmax(dim=-1).item()
            init_embeddings = embedding[0, 1:eot_idx, :]
            ctx_vectors = _expand_ctx_init_embeddings(init_embeddings, n_ctx)
            if init_embeddings.size(0) == n_ctx:
                prompt_prefix = ctx_init
            else:
                prompt_prefix = " ".join(["X"] * n_ctx)
        else:
            ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        print("ManiPT design: Prompt Tuning for CLIP on the Pretrained Manifold")
        print(f'Initial text context: "{prompt_prefix}"')
        print(f"Number of ManiPT context words (tokens): {n_ctx}")

        self.ctx = nn.Parameter(ctx_vectors)
        self.cross_prompts_text = nn.ParameterList(
            [self.ctx]
            + [
                nn.Parameter(torch.empty(n_ctx, 512, dtype=dtype))
                for _ in range(self.cross_prompts_depth - 1)
            ]
        )
        for single_para in self.cross_prompts_text[1:]:
            nn.init.normal_(single_para, std=0.02)

        self.cross_prompts_visual = nn.ParameterList()
        for _ in range(self.cross_prompts_depth):
            visual_vectors = torch.empty(n_ctx, v_dim, dtype=dtype)
            nn.init.normal_(visual_vectors, std=0.02)
            self.cross_prompts_visual.append(nn.Parameter(visual_vectors))

        classnames = [name.replace("_", " ") for name in classnames]
        tokenized_prompts, token_prefix, token_suffix = _build_prompt_token_buffers(
            classnames, prompt_prefix, n_ctx, clip_model, dtype
        )
        self.register_buffer("token_prefix", token_prefix)
        self.register_buffer("token_suffix", token_suffix)
        self.tokenized_prompts = tokenized_prompts
        self.n_cls = len(classnames)

    def construct_prompts(self, ctx, prefix, suffix, label=None):
        if label is not None:
            prefix = prefix[label]
            suffix = suffix[label]

        return torch.cat(
            [
                prefix,
                ctx,
                suffix,
            ],
            dim=1,
        )

    def forward(self):
        ctx = self.cross_prompts_text[0]
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        text_input = self.construct_prompts(ctx, self.token_prefix, self.token_suffix)
        cross_prompts_text_deeper = [
            self.cross_prompts_text[i] for i in range(1, len(self.cross_prompts_text))
        ]
        cross_prompts_visual_deeper = [
            self.cross_prompts_visual[i] for i in range(1, len(self.cross_prompts_visual))
        ]
        return (
            text_input,
            self.cross_prompts_visual[0],
            cross_prompts_text_deeper,
            cross_prompts_visual_deeper,
        )


class CustomCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.prompt_learner = CrossModalPromptLearner(cfg, classnames, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype
        self.semantic_reference_enabled = getattr(
            cfg.TRAINER.MANIPT, "SEMANTIC_REFERENCE_ENABLED", False
        )
        self.semantic_reference_loss_weight = getattr(
            cfg.TRAINER.MANIPT, "SEMANTIC_REFERENCE_LOSS_WEIGHT", 0.0
        )
        self.semantic_visual_reference_encoder = None

        if self.semantic_reference_enabled:
            semantic_model_name = cfg.TRAINER.MANIPT.SEMANTIC_REFERENCE_MODEL_NAME
            reference_precision = getattr(cfg.TRAINER.MANIPT, "PREC", "fp16")
            print(f"Loading semantic reference model: {semantic_model_name}")
            reference_device = torch.device(
                "cuda" if cfg.USE_CUDA and torch.cuda.is_available() else "cpu"
            )
            reference_model = _build_standard_clip_model(semantic_model_name)
            if reference_precision in {"fp32", "amp"}:
                reference_model.float()
            reference_model = reference_model.to(reference_device)
            reference_model.eval()

            semantic_text_reference = _build_semantic_reference_text_features(
                cfg, classnames, reference_model
            )
            self.prompt_learner.register_buffer(
                "semantic_text_reference",
                semantic_text_reference,
                persistent=False,
            )

            self.semantic_visual_reference_encoder = reference_model.visual
            self.semantic_visual_reference_encoder.eval()
            for parameter in self.semantic_visual_reference_encoder.parameters():
                parameter.requires_grad_(False)

    def forward(self, image, label=None):
        tokenized_prompts = self.tokenized_prompts
        logit_scale = self.logit_scale.exp()

        (
            text_input,
            visual_ctx,
            cross_prompts_text_deeper,
            cross_prompts_visual_deeper,
        ) = self.prompt_learner()
        text_features = self.text_encoder(
            text_input, tokenized_prompts, cross_prompts_text_deeper
        )
        image_features = self.image_encoder(
            image.type(self.dtype), visual_ctx, cross_prompts_visual_deeper
        )

        semantic_image_reference = None
        semantic_text_reference = None
        if (
            getattr(self, "semantic_reference_enabled", False)
            and getattr(self, "semantic_visual_reference_encoder", None) is not None
            and hasattr(self.prompt_learner, "semantic_text_reference")
        ):
            with torch.no_grad():
                semantic_image_reference = self.semantic_visual_reference_encoder(
                    image.type(self.dtype)
                )
                semantic_image_reference = F.normalize(
                    semantic_image_reference.float(), dim=-1, eps=1e-12
                )
            semantic_text_reference = self.prompt_learner.semantic_text_reference.to(
                device=text_features.device,
                dtype=text_features.dtype,
            )

        image_features = F.normalize(image_features, dim=-1, eps=1e-12)
        text_features = F.normalize(text_features, dim=-1, eps=1e-12)
        if semantic_image_reference is not None:
            image_features = F.normalize(
                image_features + semantic_image_reference.to(image_features.dtype),
                dim=-1,
                eps=1e-12,
            )
        if semantic_text_reference is not None:
            text_features = F.normalize(
                text_features + semantic_text_reference,
                dim=-1,
                eps=1e-12,
            )

        logits = logit_scale * image_features @ text_features.t()

        if self.prompt_learner.training:
            loss = F.cross_entropy(logits, label)
            if (
                semantic_image_reference is not None
                and semantic_text_reference is not None
            ):
                semantic_image_loss = 1.0 - F.cosine_similarity(
                    image_features,
                    semantic_image_reference.to(image_features.dtype),
                    dim=-1,
                ).mean()
                semantic_text_loss = 1.0 - F.cosine_similarity(
                    text_features,
                    semantic_text_reference,
                    dim=-1,
                ).mean()
                loss = loss + self.semantic_reference_loss_weight * (
                    semantic_text_loss + semantic_image_loss
                )
            return loss

        return logits


@TRAINER_REGISTRY.register()
class ManiPT(TrainerX):
    def check_cfg(self, cfg):
        assert cfg.TRAINER.MANIPT.PREC in ["fp16", "fp32", "amp"]

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames
        _validate_semantic_reference_mode(cfg)

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)

        if cfg.TRAINER.MANIPT.PREC in {"fp32", "amp"}:
            clip_model.float()

        print("Building custom CLIP")
        self.model = CustomCLIP(cfg, classnames, clip_model)

        print("Turning off gradients in both the image and the text encoder")
        for name, param in self.model.named_parameters():
            param.requires_grad_(name.startswith("prompt_learner"))

        enabled = set()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                enabled.add(name)
        print(f"Parameters to be updated: {enabled}")

        if cfg.MODEL.INIT_WEIGHTS:
            _load_manipt_pretrained_weights(self.model, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(self.device)
        self.optim = build_optimizer(self.model, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("VLPromptLearner", self.model, self.optim, self.sched)

        self.scaler = GradScaler() if cfg.TRAINER.MANIPT.PREC == "amp" else None

        device_count = torch.cuda.device_count()
        if device_count > 1:
            print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
            self.model = nn.DataParallel(self.model)

    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch)

        model = self.model
        optim = self.optim
        scaler = self.scaler
        prec = self.cfg.TRAINER.MANIPT.PREC

        if prec == "amp":
            with autocast():
                loss = model(image, label)
            optim.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
        else:
            loss = model(image, label)
            optim.zero_grad()
            loss.backward()
            optim.step()

        loss_summary = {"loss": loss.item()}

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()

        return loss_summary

    def parse_batch_train(self, batch):
        input = batch["img"]
        label = batch["label"]
        input = input.to(self.device)
        label = label.to(self.device)
        return input, label

    def load_model(self, directory, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return

        names = self.get_model_names()
        model_file = "model-best.pth.tar"
        if epoch is not None:
            model_file = "model.pth.tar-" + str(epoch)

        for name in names:
            model_path = osp.join(directory, name, model_file)
            if not osp.exists(model_path):
                raise FileNotFoundError(f'Model not found at "{model_path}"')

            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            epoch = checkpoint["epoch"]
            state_dict, _ = _strip_manipt_class_buffers(state_dict)

            print(
                'Loading weights to {} from "{}" (epoch = {})'.format(
                    name, model_path, epoch
                )
            )
            self._models[name].load_state_dict(state_dict, strict=False)
