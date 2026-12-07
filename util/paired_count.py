"""Count-conditioned FSC views with two category prompts per image."""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch

from util.constant import SCALE_FACTOR


SIDE = 384


class PairedCountAugmentation:
    def __init__(self, dataset, manifest, mode, fraction, sigma, seed,
                 real_fraction=0.5, repeat_prompt=False, people_fraction=0.25,
                 synthetic_layout="mixed", negative_fraction=0., negative_policy="primary",
                 local_fraction=0., equal_local_counts=False):
        if dataset.split != "train":
            raise ValueError("Paired training requires the original FSC training split")
        self.mode = mode
        self.directory = Path(dataset.im_dir)
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 319]))
        self.fraction = fraction
        self.real_fraction = real_fraction
        self.repeat_prompt = repeat_prompt
        self.people_fraction = people_fraction
        self.synthetic_layout = synthetic_layout
        self.negative_fraction = negative_fraction
        self.negative_policy = negative_policy
        self.local_fraction = local_fraction
        self.local_count_ratio = 1 if equal_local_counts else 4
        self.sigma = sigma
        self.sources = defaultdict(list)
        self.annotations = {}
        self.real = []
        self.stats = defaultdict(int)
        train_ids = set(dataset.idx_running_set)
        train_classes = {dataset.class_dict[image] for image in train_ids}
        self.known_secondary = {}
        text = manifest.read_text()
        self.equal_count_composites = ()
        if synthetic_layout == "equal-count-composites":
            corpus = json.loads(text)
            if mode != "synthetic" or corpus["split"] != "FSC training" or not corpus["cases"]:
                raise ValueError("Expected a synthetic FSC training composite manifest")
            for panel in corpus["cases"]:
                tiles = panel["tiles"]
                count = panel["target_per_category"]
                if len(tiles) != 2 or tiles[0]["category"] == tiles[1]["category"] or count <= 0:
                    raise ValueError("A training composite needs two distinct categories with equal positive counts")
                for tile in tiles:
                    image_id = tile["image"]
                    if (image_id not in train_ids or tile["category"] != dataset.class_dict[image_id]
                            or len(tile["points"]) != count):
                        raise ValueError(f"Invalid composite label for {image_id}")
            self.equal_count_composites = corpus["cases"]
        rows = () if self.equal_count_composites else map(json.loads, text.splitlines())
        for row in rows:
            image_id = row["image"]
            primary, secondary = row["primary"], row["secondary"]
            if (
                image_id in self.known_secondary or image_id not in train_ids
                or primary != dataset.class_dict[image_id] or primary == secondary
                or secondary not in train_classes
            ):
                raise ValueError(f"Unexpected training pair {image_id}: {primary}, {secondary}")
            self.known_secondary[image_id] = secondary
            points = row["secondary_points"]
            if points is not None and len(points) != row["secondary_count"]:
                raise ValueError(f"Secondary count/point disagreement for {image_id}")
            if mode not in {"real-points", "mixed"} or points is not None:
                self.real.append(row)
        for image_id in dataset.idx_running_set:
            category = dataset.class_dict[image_id]
            dots = np.asarray(dataset.annotations[image_id]["points"], dtype=np.float64).reshape(-1, 2)
            if len(dots):
                self.annotations[image_id] = dots
                self.sources[category].append(image_id)
        self.labels = sorted(self.sources)
        if len(self.labels) < 2 or (mode != "synthetic" and not self.real):
            raise ValueError("The chosen pairing mode has insufficient training examples")
        self.negative_views = self._negative_views() if negative_fraction else []
        self.negative_secondary_views = []
        if negative_fraction and not self.negative_views:
            raise ValueError("No real training crops exclude the annotated secondary instances")
        if negative_fraction and negative_policy == "symmetric-local":
            self.negative_secondary_views = self._negative_views(secondary_present=True)
            if not self.negative_secondary_views:
                raise ValueError("No local crops isolate the annotated secondary instances")

        self.local_views = self._local_views() if local_fraction else []
        if local_fraction and not self.local_views:
            raise ValueError("No local crops contain both annotated categories")

    @lru_cache(maxsize=96)
    def read(self, image_id):
        with Image.open(self.directory / image_id) as image:
            return np.array(image.convert("RGB"))

    def _map(self, coords):
        density = np.zeros((SIDE, SIDE), dtype=np.float32)
        cells = np.clip(coords.astype(np.int64), 0, SIDE - 1)
        np.add.at(density, (cells[:, 1], cells[:, 0]), 1)
        return torch.from_numpy(gaussian_filter(density, self.sigma) * SCALE_FACTOR)

    def _negative_views(self, secondary_present=False):
        eligible = []
        sides = (96, 144, 192, 256) if self.negative_policy == "symmetric-local" else (208, 256, 304, 352, SIDE)
        min_present = 1 if secondary_present else 2
        for record in self.real:
            if not record["secondary_points"] or not record.get("negative_eligible", True):
                continue
            key = record["image"]
            with Image.open(self.directory / key) as image:
                width, height = image.size
            pos = self.annotations[key]
            neg = np.asarray(record["secondary_points"])
            if secondary_present:
                pos, neg = neg, pos
            windows = []
            for side in sides:
                if side > min(width, height):
                    continue
                xs = np.unique(np.linspace(0, width - side, 5).round().astype(int))
                ys = np.unique(np.linspace(0, height - side, 5).round().astype(int))
                for x in xs:
                    for y in ys:
                        retained = ((pos >= [x, y]) & (pos < [x + side, y + side])).all(1)
                        near = ((neg >= [x - 20, y - 20]) & (neg < [x + side + 20, y + side + 20])).all(1)
                        if retained.sum() >= min_present and not near.any():
                            windows.append((x, y, side))
            if windows:
                eligible.append((record, windows))
        return eligible

    def _real_negative(self):
        secondary_present = bool(self.negative_secondary_views and self.rng.integers(2))
        pool = self.negative_secondary_views if secondary_present else self.negative_views
        record, windows = pool[int(self.rng.integers(len(pool)))]
        x, y, side = windows[int(self.rng.integers(len(windows)))]
        image = self.read(record["image"])[y:y + side, x:x + side]
        image = cv2.resize(image, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)
        if secondary_present:
            present = np.asarray(record["secondary_points"])
            labels = [record["secondary"], record["primary"]]
            provenance = "real_negative_secondary"
        else:
            present = self.annotations[record["image"]]
            labels = [record["primary"], record["secondary"]]
            provenance = "real_negative"
        relative = present - [x, y]
        coordinates = relative[((relative >= 0) & (relative < side)).all(1)] * (SIDE / side)
        points = [coordinates, np.empty((0, 2), dtype=np.float64)]
        return image, labels, points, [len(coordinates), 0], provenance

    def _local_views(self):
        eligible = []
        offsets = (0.25, 0.5, 0.75)
        for record in self.real:
            if not record["secondary_points"]:
                continue
            key = record["image"]
            with Image.open(self.directory / key) as image:
                width, height = image.size
            primary = self.annotations[key]
            secondary = np.asarray(record["secondary_points"], dtype=np.float64)
            windows = set()
            for side in (112, 160, 224, 288):
                if side > min(width, height):
                    continue
                for x_center, y_center in secondary:
                    lefts = np.clip(np.round(x_center - side * np.asarray(offsets)), 0, width - side).astype(int)
                    tops = np.clip(np.round(y_center - side * np.asarray(offsets)), 0, height - side).astype(int)
                    windows.update((x, y, side) for x in lefts for y in tops)
            balanced = []
            for x, y, side in sorted(windows):
                counts = [
                    int(((group >= [x, y]) & (group < [x + side, y + side])).all(1).sum())
                    for group in (primary, secondary)
                ]
                if min(counts) > 0 and max(counts) <= self.local_count_ratio * min(counts):
                    balanced.append((x, y, side))
            if balanced:
                eligible.append((record, balanced))
        return eligible

    def _real_local(self):
        record, windows = self.local_views[int(self.rng.integers(len(self.local_views)))]
        x, y, side = windows[int(self.rng.integers(len(windows)))]
        image = self.read(record["image"])[y:y + side, x:x + side]
        image = cv2.resize(image, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)
        labels = [record["primary"], record["secondary"]]
        points = []
        for coords in (self.annotations[record["image"]], np.asarray(record["secondary_points"])):
            relative = coords - [x, y]
            inside = ((relative >= 0) & (relative < side)).all(1)
            points.append(relative[inside] * (SIDE / side))
        return image, labels, points, list(map(len, points)), "real_local"

    def _real_view(self):
        if self.negative_fraction and self.rng.random() < self.negative_fraction:
            return self._real_negative()
        if self.local_fraction and self.rng.random() < self.local_fraction:
            return self._real_local()
        record = self.real[int(self.rng.integers(len(self.real)))]
        image = self.read(record["image"])
        labels = [record["primary"], record["secondary"]]
        coords = [self.annotations[record["image"]], record["secondary_points"]]
        if coords[1] is not None:
            coords[1] = np.asarray(coords[1], dtype=np.float64).reshape(-1, 2)
        h, w = image.shape[:2]
        if coords[1] is not None and w >= SIDE and h == SIDE and self.rng.random() < 0.65:
            anchor = coords[1][int(self.rng.integers(len(coords[1])))][0]
            low, high = np.clip([int(anchor) - 320, int(anchor) - 64], 0, w-SIDE)
            left = int(self.rng.integers(low, high + 1))
            image = image[:, left:left+SIDE]
            coords = [p - [left, 0] for p in coords]
            coords = [p[((p >= 0) & (p < SIDE)).all(1)] for p in coords]
        else:
            scale = SIDE / max(h, w)
            nh, nw = round(h * scale), round(w * scale)
            top, left = (SIDE - nh) // 2, (SIDE - nw) // 2
            out = np.full((SIDE, SIDE, 3), 114, dtype=np.uint8)
            out[top:top+nh, left:left+nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
            image = out
            coords = [None if p is None else p * [nw/w, nh/h] + [left, top] for p in coords]
        counts = [len(p) if p is not None else record["secondary_count"] for p in coords]
        return image, labels, coords, counts, "real"

    def _tile(self, label, other, width, height, native=False):
        # Avoid known co-occurrences in the published two-category labels.
        pool = self.sources[label]
        image_id = pool[int(self.rng.integers(len(pool)))]
        for _ in range(6):
            if self.known_secondary.get(image_id) != other:
                break
            image_id = pool[int(self.rng.integers(len(pool)))]
        if self.known_secondary.get(image_id) == other:
            return None
        image = self.read(image_id)
        coords = self.annotations[image_id]
        h, w = image.shape[:2]
        factor = min(w / width, h / height)
        factor = min(factor, self.rng.uniform(0.75, 1.4)) if native else factor * self.rng.uniform(0.7, 1.0)
        sw, sh = max(1, round(width*factor)), max(1, round(height*factor))
        x, y = coords[int(self.rng.integers(len(coords)))]
        left = int(np.clip(x - self.rng.uniform(.18,.82)*sw, 0, w-sw))
        top = int(np.clip(y - self.rng.uniform(.18,.82)*sh, 0, h-sh))
        coords = coords - [left, top]
        inside = ((coords >= 0) & (coords < [sw, sh])).all(1)
        coords = coords[inside] * [width/sw, height/sh]
        return cv2.resize(image[top:top+sh, left:left+sw], (width, height), interpolation=cv2.INTER_AREA), coords

    def _inset_view(self, labels):
        base = self._tile(*labels, SIDE, SIDE)
        if base is None:
            return None
        image, primary = base
        width, height = map(int, self.rng.integers(72, 155, size=2))
        left = int(self.rng.integers(0, SIDE - width + 1))
        top = int(self.rng.integers(0, SIDE - height + 1))
        for _ in range(5):
            inset = self._tile(labels[1], labels[0], width, height, native=True)
            if inset is None:
                return None
            pixels, secondary = inset
            remaining = ((primary < [left, top]) | (primary >= [left + width, top + height])).any(1)
            visible = primary[remaining]
            # The same crop should have one plentiful category and one sparse query.
            if not (1 <= len(secondary) <= 12 and len(visible) >= max(5, 2 * len(secondary))):
                continue
            image[top:top+height, left:left+width] = pixels
            points = [visible, secondary + [left, top]]
            return image, labels, points, list(map(len, points)), "synthetic"
        return None

    def _composite_view(self):
        case = self.equal_count_composites[int(self.rng.integers(len(self.equal_count_composites)))]
        crops, labels, points = [], [], []
        half = SIDE // 2
        for index, tile in enumerate(case["tiles"]):
            x0, y0, x1, y1 = tile["box"]
            crop = self.read(tile["image"])[y0:y1, x0:x1]
            crops.append(cv2.resize(crop, (half, SIDE), interpolation=cv2.INTER_LINEAR))
            labels.append(tile["category"])
            points.append(np.asarray(tile["points"], dtype=np.float64) + [index*half, 0])
        return np.concatenate(crops, axis=1), labels, points, list(map(len, points)), "equal_count_composite"

    def _synthetic_view(self):
        if self.equal_count_composites:
            return self._composite_view()
        if self.rng.random() < self.people_fraction and "people" in self.sources:
            other = self.labels[int(self.rng.integers(len(self.labels)))]
            while other == "people":
                other = self.labels[int(self.rng.integers(len(self.labels)))]
            labels = ["people", other]
            self.rng.shuffle(labels)
        else:
            labels = self.rng.choice(self.labels, 2, replace=False).tolist()
        if self.synthetic_layout == "inset":
            return self._inset_view(labels)
        if self.synthetic_layout == "mixed" and self.rng.random() < 0.55:
            y, x = self.rng.integers(125, 260, size=2)
            boxes = [(0, 0, x, y), (x, 0, SIDE, y), (0, y, x, SIDE), (x, y, SIDE, SIDE)]
            assignment = np.array([0, int(self.rng.integers(2)), int(self.rng.integers(2)), 1])
        elif self.rng.random() < 0.5:
            x = int(self.rng.integers(116, 269))
            boxes = [(0, 0, x, SIDE), (x, 0, SIDE, SIDE)]
            assignment = np.array([0, 1])
        else:
            y = int(self.rng.integers(116, 269))
            boxes = [(0, 0, SIDE, y), (0, y, SIDE, SIDE)]
            assignment = np.array([0, 1])
        self.rng.shuffle(assignment)
        image = np.empty((SIDE, SIDE, 3), dtype=np.uint8)
        groups = [[], []]
        for (x, y, x1, y1), label in zip(boxes, assignment):
            tile = self._tile(labels[label], labels[1-label], x1-x, y1-y)
            if tile is None:
                return None
            pixels, coords = tile
            image[y:y1, x:x1] = pixels
            groups[label].append(coords + [x,y])
        coords = [np.concatenate(g) for g in groups]
        if min(map(len, coords)) == 0:
            return None
        return image, labels, coords, list(map(len,coords)), "synthetic"

    def sample(self):
        draw_real = self.mode.startswith("real") or (
            self.mode in {"mixed", "mixed-count"} and self.rng.random() < self.real_fraction
        )
        if draw_real:
            result = self._real_view()
        else:
            result = None
            for _ in range(24 if self.synthetic_layout == "inset" else 12):
                result = self._synthetic_view()
                if result is not None:
                    break
            if result is None:
                raise RuntimeError("Could not generate a two-category crop")
        image, labels, points, counts, provenance = result
        if self.rng.random() < 0.5:
            image = image[:, ::-1].copy()
            points = [None if p is None else np.stack((SIDE-1-p[:,0],p[:,1]),1) for p in points]
        choice = int(self.rng.integers(2))
        order = [choice, choice if self.repeat_prompt else 1-choice]
        self.stats[provenance + "_pairs"] += 1
        self.stats["count_only_views"] += sum(points[i] is None for i in order)
        return torch.from_numpy(image).permute(2, 0, 1).float().div_(255), [
            (labels[i], None if points[i] is None else self._map(points[i]), counts[i])
            for i in order
        ]

    def apply(self, images, targets, prompts, *, excluded=None):
        prompts = list(prompts)
        claimed = np.zeros(len(prompts), dtype=bool)
        count_only = {}
        slot_order = self.rng.permutation(len(prompts))
        if excluded is not None:
            slot_order = slot_order[~excluded[slot_order]]
        for pair in slot_order[:2*(len(slot_order)//2)].reshape(-1,2):
            if self.rng.random() >= self.fraction:
                continue
            image, labels = self.sample()
            for index, (label, density, count) in zip(pair.tolist(), labels):
                claimed[index] = True
                images[index] = image
                prompts[index] = label
                if density is None:
                    count_only[index] = count
                else:
                    targets[index] = density
        return prompts, claimed, count_only
