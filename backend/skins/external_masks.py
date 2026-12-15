"""External AI Toolkit mask folders aligned to packed MOSS image crops."""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from kohakumoss_common.log import get_logger
from kohakumoss_data import region_weights
from kohakumoss_data.dataset import MossDataset
from skins.dataset_dropout import datasets_of
from skins.flip_source import FlipFolder, flip_pixels, split_variant
from skins.aitk_moss_control_folder import MossControlFolder
from skins.mask_blur import blur_mask

EXTENSIONS = ('.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff')
_ACTIVE = ContextVar('aitk_external_mask_policy', default=None)


class MaskIndex:
    """Cache directory listings per run and refresh when the entries change."""
    def __init__(self):
        self.directories = {}

    def find(self, folder, image_path):
        folder = Path(folder)
        stamp = folder.stat().st_mtime_ns
        cached = self.directories.get(folder)
        if cached is None or cached[0] != stamp:
            names = {}
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() not in EXTENSIONS or not path.is_file():
                    continue
                key = path.name.casefold()
                if key in names:
                    raise ValueError(f'Duplicate case-insensitive mask names: {names[key]} and {path}')
                names[key] = path
            cached = self.directories[folder] = (stamp, names)
        stem = Path(image_path).stem.casefold()
        return next((cached[1][stem+ext] for ext in EXTENSIONS if stem+ext in cached[1]), None)


def find_mask(folder, image_path):
    return MaskIndex().find(folder, image_path)


def token_mask(path, item, grid, image_size, floor, invert, keep=None, alpha=False, variant="", outside=False, random_blur=False, centered=False):
    prior = None
    if path is None:
        mask = torch.ones(grid[0]*grid[1], dtype=torch.float32)
    else:
        with Image.open(path) as opened:
            source = ImageOps.exif_transpose(opened)
            if alpha:
                if 'A' not in source.getbands() and 'transparency' not in source.info:
                    raise ValueError(f'Image alpha mask requested but the image has no alpha: {path}')
                grey = source.convert('RGBA').getchannel('A')
            else:
                grey = source.convert('L')
            if abs((grey.width / grey.height) / (image_size[0] / image_size[1]) - 1) > .02:
                raise ValueError(f'External mask aspect ratio does not match its image: {path}')
            if invert:
                grey = ImageOps.invert(grey)
            # Virtual variants are flipped in full-image coordinates, before
            # the native crop. A native planned flip still happens after it.
            gray = flip_pixels(grey, variant)
            if random_blur:
                gray = blur_mask(gray)
            gray = gray.resize(image_size, Image.Resampling.BICUBIC)
            gray = gray.crop(tuple(item.crop_ltrb)).resize(
                (item.target_hw[1], item.target_hw[0]), Image.Resampling.BICUBIC)
            if item.flip:
                gray = ImageOps.mirror(gray)
            data = torch.frombuffer(bytearray(gray.tobytes()), dtype=torch.uint8).float().reshape(
                1, 1, item.target_hw[0], item.target_hw[1])
            # Sample token centers for the scoped official-edit flip recipe.
            # Legacy nearest uses left/top sample points and can shrink a mask
            # by a full token after mirroring an otherwise identical image.
            mode='nearest-exact' if centered else 'nearest'
            mask = F.interpolate(data, size=tuple(grid), mode=mode).reshape(-1)
            mask = floor + (1. - floor) * mask.div(255.)
            if outside:
                inverse = F.interpolate(data, size=tuple(grid), mode='bicubic',
                                        align_corners=False).reshape(-1).clamp(0.,255.)
                prior = (1.-floor)*(1.-inverse.div(255.))
    if keep is not None:
        mask = mask.index_select(0, keep.to(dtype=torch.long, device='cpu'))
        if prior is not None:
            prior = prior.index_select(0, keep.to(dtype=torch.long, device='cpu'))
    return (mask,prior) if outside else mask


def rescale_outside_for_native(batch):
    """Native divides both loss terms by the task mask mass; AITK does not."""
    if batch.outside_mask is None or batch.loss_mask is None:
        raise ValueError('Inverted mask prior requires task and outside token masks')
    if batch.ids.numel()!=1:
        raise ValueError('Inverted mask prior requires one image per training step')
    # Materialization normalizes the outside map to mean 1. Multiply it by
    # the task mask mean so native's denominator gives an outside mean.
    batch.outside_mask = batch.outside_mask * batch.loss_mask.float().mean()
    return batch


@contextmanager
def validate_dataset_mask_sources(policies, inverted_prior=False):
    """Keep native validation except its builtin-only source-name check."""
    if not policies:
        yield
        return
    from kohakumoss.training import knobs
    original=knobs.data_problems
    supported={'folder','aitk_caption_folder','aitk_flip_folder','aitk_moss_control_folder'}
    restricted='MASKED_TRAINING and ELEMENT_BOOST currently need folder, kohya, or edit_pairs sources'

    def problems(cfg):
        found=original(cfg)
        if (restricted in found and cfg.masked_training and not cfg.element_boost
                and (not cfg.edit_training or all(d.get('source')=='aitk_moss_control_folder' for d in cfg.datasets))
                and (not cfg.mask_prior_weight or inverted_prior)
                and cfg.num_workers==0
                and len(policies)==len(cfg.datasets)
                and all(d.get('source') in supported for d in cfg.datasets)):
            return [item for item in found if item!=restricted]
        return found

    knobs.data_problems=problems
    try:
        yield
    finally:
        knobs.data_problems=original


def mask_variant_source(source,locator,image_path):
    if isinstance(source,(FlipFolder,MossControlFolder)):
        variant,relative=split_variant(locator)
        if variant:
            return variant,Path(source.path)/relative
    return '',image_path


@contextmanager
def external_masks(entry, policies, inverted_prior=False):
    if not policies:
        yield
        return
    for policy in policies:
        if policy and not (policy.get('alpha') or policy.get('native_sidecar')) and not Path(policy['folder']).is_dir():
            raise ValueError(f"Mask folder does not exist: {policy['folder']}")
    old_inputs, old_materialize = entry._inputs, MossDataset.materialize
    old_weights = region_weights.weights_for_item
    datasets = []
    logged = set()
    mask_index = MaskIndex()

    def inputs(k, built, device, loader, writer):
        for dataset in datasets_of(loader.dataset):
            dataset.aitk_external_masks = policies
            datasets.append(dataset)
        return old_inputs(k, built, device, loader, writer)

    def materialize(self, index, rank=0, world=1):
        active = self if hasattr(self, 'aitk_external_masks') else None
        token = _ACTIVE.set(active)
        try:
            batch = old_materialize(self,index,rank,world)
            return rescale_outside_for_native(batch) if active is not None and inverted_prior else batch
        finally:
            _ACTIVE.reset(token)

    def weights(image_path, item, grid_hw, image_size, **kw):
        dataset = _ACTIVE.get()
        if dataset is None:
            return old_weights(image_path,item,grid_hw,image_size,**kw)
        source = int(dataset.catalog.source[item.row_id])
        policy = dataset.aitk_external_masks[source]
        alpha = bool(policy and policy.get('alpha'))
        variant = ''
        catalog_source=dataset.sources[source]
        centered=isinstance(catalog_source,MossControlFolder) and len(catalog_source.kinds)>1
        if policy:
            variant,image_path=mask_variant_source(catalog_source,dataset.catalog.locator(item.row_id),image_path)
        if policy and policy.get('native_sidecar'):
            from skins.native_region_flip import native_region_weights
            if source not in logged:
                found = region_weights.mask_for_image(image_path)
                get_logger(__name__).info(f'Native region mask for dataset {source}: {"matched" if found else "uniform"}')
                logged.add(source)
            return native_region_weights(old_weights,image_path,item,grid_hw,image_size,variant,kw)
        path = Path(image_path) if alpha else mask_index.find(policy['folder'],image_path) if policy else None
        if source not in logged:
            kind = 'Image alpha mask' if alpha else 'External mask'
            get_logger(__name__).info(f'{kind} for dataset {source}: {"matched" if path else "uniform"}')
            logged.add(source)
        result = token_mask(path,item,grid_hw,image_size,
                          policy['floor'] if policy else 0.,
                          policy['invert'] if policy else False,kw.get('keep'),alpha=alpha,variant=variant,outside=inverted_prior,
                          random_blur=bool(policy and policy.get('random_blur')),centered=centered)
        # Kohaku's masked denominator uses the total weight across the step;
        # the AITK mask policy normalizes across the whole batch, not per row.
        if inverted_prior:
            return result if kw.get('return_outside') else result[0]
        return (result,None) if kw.get('return_outside') else result

    entry._inputs = inputs
    MossDataset.materialize = materialize
    region_weights.weights_for_item = weights
    try:
        yield
    finally:
        entry._inputs, MossDataset.materialize = old_inputs, old_materialize
        region_weights.weights_for_item = old_weights
        for dataset in datasets:
            if hasattr(dataset, 'aitk_external_masks'):
                del dataset.aitk_external_masks
