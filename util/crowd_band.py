"""Build FSC training views with a distant row of smaller objects."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch
from torchvision.transforms import functional as TF

from util.constant import SCALE_FACTOR


class CrowdBandAugmentation:
    def __init__(
        self, dataset, mode, fraction, sigma, seed, scales=(3.0, 3.0), placement="top", source_ids=None,
        layout="tiles", photometric=False, *, category="people",
        category_groups=None, category_fraction=0.0, count_matching=None,
    ):
        if dataset.split != "train" or mode not in {"native", "dense"}:
            raise ValueError("Crowd bands require FSC training images and a native or dense mode.")
        if layout not in {"tiles", "strips", "interleaved"} or (mode != "dense" and layout != "tiles"):
            raise ValueError("Wide crowd strips require dense mode.")
        if bool(category_groups) != (0 < category_fraction <= 1) or not 0 <= category_fraction <= 1:
            raise ValueError("Category substitutions require source groups and a fraction in (0, 1].")
        if count_matching is not None and (category_groups or mode != "dense" or category != "people"):
            raise ValueError("Count-matched views require dense people-only augmentation.")
        self.category = category
        self.mode = mode
        self.layout = layout
        self.fraction = fraction
        self.sigma = sigma
        self.scales = scales
        self.placement = placement
        self.rng = np.random.default_rng(seed)
        # Keep donor selection and geometry matched to the non-jittered control.
        self.appearance_rng = np.random.default_rng(np.random.SeedSequence([seed, 1947])) if photometric else None
        self.num_photometric_views = 0
        self.sources = []
        eligible = [name for name in dataset.idx_running_set if dataset.class_dict[name] == category]
        if source_ids is not None:
            if set(source_ids).difference(eligible) or len(set(source_ids)) != len(source_ids):
                raise ValueError(f"Crowd source IDs must be unique FSC training images labeled {category}.")
            eligible = [name for name in eligible if name in source_ids]
        for filename in eligible:
            with Image.open(Path(dataset.im_dir) / filename) as source:
                image = np.array(source.convert("RGB"))
            points = np.asarray(dataset.annotations[filename]["points"], dtype=np.float64).reshape(-1, 2)
            height, width = image.shape[:2]
            if height < 384 or width < 384:
                image = np.pad(image, ((0, max(0, 384-height)), (0, max(0, 384-width)), (0, 0)))
            self.sources.append((image, points))
        if len(self.sources) < 4:
            raise ValueError(f"Crowd bands require at least four different training images labeled {category}.")
        self.num_views = 0
        self.num_points = 0
        self.category_views = {}
        self.category_fraction = category_fraction
        self.category_rng = np.random.default_rng(np.random.SeedSequence([seed, 381]))
        self.category_samplers = [
            CrowdBandAugmentation(
                dataset, mode, fraction, sigma, seed+1711+index, scales, placement,
                ids, layout, photometric, category=label,
            )
            for index, (label, ids) in enumerate((category_groups or {}).items())
        ]
        self.count_replacements = {}
        self.count_samplers = {}
        self.num_replaced_views = 0
        if count_matching is not None:
            expected = {"seed":seed,"crowd":fraction,"scales":list(scales),"placement":placement,"sigma":sigma}
            if count_matching["augmentation"] != expected or set(count_matching["target_people_sources"]) != set(eligible):
                raise ValueError("Count-matched views were prepared for a different crowd recipe.")
            records = count_matching["replacements"]
            self.count_replacements = {row["view"]:row for row in records}
            if not records or len(records) != len(self.count_replacements):
                raise ValueError("Count-matched views require unique augmentation slots.")
            self.count_samplers = {
                name:CrowdBandAugmentation(dataset,mode,fraction,sigma,seed,scales,placement,ids,layout,photometric)
                for name,ids in count_matching["source_pools"].items()
            }

    def _crop(self, source_index, crop_width=384, crop_height=384):
        image, points = self.sources[source_index]
        height, width = image.shape[:2]
        left = int(self.rng.integers(width - crop_width + 1))
        top = int(self.rng.integers(height - crop_height + 1))
        points = points - [left, top]
        inside = ((points >= 0) & (points < [crop_width, crop_height])).all(axis=1)
        return image[top:top+crop_height, left:left+crop_width], points[inside]

    def _wide_band(self, donors):
        tiles = []
        points = []
        for donor in donors:
            height, width = self.sources[donor][0].shape[:2]
            scale = self.scales[0] if self.scales[0] == self.scales[1] else self.rng.uniform(*self.scales)
            scale = min(scale, width / 192, height / 128)
            crop_width, crop_height = round(192 * scale), round(128 * scale)
            region, coords = self._crop(donor, crop_width, crop_height)
            tile = cv2.resize(region, (192, 128), interpolation=cv2.INTER_AREA)
            coords = coords * [192 / crop_width, 128 / crop_height]
            for left in (0, 96):
                tiles.append(tile[:, left:left+96])
                inside = (coords[:, 0] >= left) & (coords[:, 0] < left + 96)
                points.append(coords[inside] - [left, 0])

        # Both layouts use identical resized pixels and points. The control
        # swaps two middle quarters to break continuity within each donor.
        order = (0, 1, 2, 3) if self.layout == "strips" else (0, 2, 1, 3)
        band = np.concatenate([tiles[index] for index in order], axis=1)
        coords = np.concatenate([points[index] + [col * 96, 0] for col, index in enumerate(order)])
        return band, coords

    def sample(self):
        base, *donors = self.rng.choice(len(self.sources), 4, replace=False)
        image, points = self._crop(base)
        canvas = image.copy()
        if self.placement == "random":
            top = int(self.rng.integers(0, 257))
        elif self.placement == "perspective":
            top = int(self.rng.integers(0, 129))
        else:
            top = 0
        groups = [points[(points[:, 1] < top) | (points[:, 1] >= top + 128)]]
        if self.layout == "tiles":
            for col, donor in enumerate(donors):
                region, coords = self._crop(donor)
                if self.mode == "dense":
                    side = round(128 * (
                        self.scales[0] if self.scales[0] == self.scales[1] else self.rng.uniform(*self.scales)
                    ))
                    y, x = (0, 0) if side == 384 else self.rng.integers(0, 385 - side, size=2)
                    tile = cv2.resize(region[y:y+side, x:x+side], (128, 128), interpolation=cv2.INTER_AREA)
                    coords = coords - [x, y]
                    inside = ((coords >= 0) & (coords < side)).all(axis=1)
                    tile_points = coords[inside] / (side / 128)
                else:
                    tile = region[128:256, 128:256]
                    inside = ((coords >= 128) & (coords < 256)).all(axis=1)
                    tile_points = coords[inside] - 128
                canvas[top:top+128, col*128:(col+1)*128] = tile
                groups.append(tile_points + [col * 128, top])
        else:
            band, coords = self._wide_band(donors[:2])
            canvas[top:top+128] = band
            groups.append(coords + [0, top])
        coords = np.concatenate(groups).astype(np.int64)
        density = np.zeros((384, 384), dtype=np.float32)
        np.add.at(density, (coords[:, 1], coords[:, 0]), 1)
        density = gaussian_filter(density, sigma=self.sigma) * SCALE_FACTOR
        self.num_views += 1
        self.num_points += len(coords)
        image = torch.from_numpy(canvas).permute(2, 0, 1).float().div_(255)
        if self.appearance_rng is not None and self.appearance_rng.random() < 0.65:
            brightness = self.appearance_rng.uniform(0.75, 1.25)
            contrast = self.appearance_rng.uniform(0.8, 1.2)
            saturation = self.appearance_rng.uniform(0.75, 1.25)
            image = TF.adjust_brightness(image, brightness)
            image = TF.adjust_contrast(image, contrast)
            image = TF.adjust_saturation(image, saturation)
            self.num_photometric_views += 1
        return image, torch.from_numpy(density)

    def apply(self, images, targets, prompts, occupied=None, *, return_mask=False):
        prompts = list(prompts)
        chosen = self.rng.random(len(prompts)) < self.fraction
        if occupied is not None:
            chosen &= ~occupied
        for index in np.flatnonzero(chosen):
            original_points = self.num_points
            original_jittered_views = self.num_photometric_views
            images[index], targets[index] = self.sample()
            prompts[index] = self.category
            # Consume the original draw so every later reserved slot keeps its original RNG state.
            replacement = self.count_replacements.get(self.num_views)
            selected = None
            if replacement is not None:
                if self.num_points - original_points != replacement["people_count"]:
                    raise ValueError("The recorded crowd substitution does not match the original count.")
                selected = self.count_samplers[replacement["pool"]]
                selected.rng = np.random.default_rng(replacement["seed"])
            elif self.category_samplers and self.category_rng.random() < self.category_fraction:
                selected = self.category_samplers[int(self.category_rng.integers(len(self.category_samplers)))]
            if selected is not None:
                before = selected.num_points
                before_jitter = selected.num_photometric_views
                images[index], targets[index] = selected.sample()
                prompts[index] = selected.category
                drawn_count = selected.num_points - before
                if replacement is not None and drawn_count != replacement["count"]:
                    raise ValueError("The regenerated people view does not match its recorded count.")
                self.num_points = original_points + drawn_count
                self.num_photometric_views = original_jittered_views + selected.num_photometric_views - before_jitter
                self.num_replaced_views += 1
            if self.category_samplers:
                self.category_views[prompts[index]] = self.category_views.get(prompts[index], 0) + 1
        return (prompts, chosen) if return_mask else prompts
