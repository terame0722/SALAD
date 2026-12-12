import unittest
from types import SimpleNamespace
import numpy as np
import torch
from synthesis import synthesize

torch.set_num_threads(1)


class Geometry(unittest.TestCase):
    def setUp(self):
        self.cfg = SimpleNamespace(
            min_area=40,
            max_fraction=0.12,
            exclude_classes=[],
            attempts=24,
            scales=[0.65],
            distances=[23],
            angles=[90],
            min_change=0.1,
        )
        labels = torch.zeros(128, 128, dtype=torch.long)
        labels[4:124, 4:124] = 1
        labels[30:42, 30:54] = 2
        labels[75:93, 75:85] = 3
        self.seg = torch.nn.functional.one_hot(labels, 6).permute(2, 0, 1).float()

    def check_transform(self, method):
        original = self.seg.clone()
        mask, excluded, out, info = synthesize(
            self.seg, method, np.random.default_rng(42), self.cfg
        )
        self.assertTrue(info["success"])
        self.assertTrue(torch.equal(original, self.seg))
        self.assertEqual(out.dtype, original.dtype)
        self.assertEqual(out.shape, original.shape)
        self.assertTrue((out.sum(0) == 1).all())
        self.assertTrue(torch.equal(mask, (out != original).any(0)))
        self.assertTrue(torch.equal(mask, excluded))
        self.assertTrue(torch.equal(original[0], out[0]))
        self.assertNotIn(1, info["classes"])
        return out, info["classes"][0]

    def test_scaling(self):
        out, c = self.check_transform("scaling")
        self.assertLess(out[c].sum(), self.seg[c].sum())
        self.cfg.scales = [1.5]
        out, c = self.check_transform("scaling")
        self.assertGreater(out[c].sum(), self.seg[c].sum())

    def test_translation(self):
        out, c = self.check_transform("translation")
        self.assertTrue(torch.equal(out.sum((1, 2)), self.seg.sum((1, 2))))
        delta = out[c].nonzero().float().mean(0) - self.seg[c].nonzero().float().mean(0)
        self.assertAlmostEqual(delta.norm().item(), 23, delta=1)

    def test_rotation(self):
        out, c = self.check_transform("rotation")
        self.assertTrue(torch.equal(out.sum((1, 2)), self.seg.sum((1, 2))))
        self.assertTrue(
            torch.equal(
                out[c].nonzero().float().mean(0), self.seg[c].nonzero().float().mean(0)
            )
        )

    def test_swapping(self):
        out, c = self.check_transform("swapping")
        self.assertTrue(torch.equal(out.sum((1, 2)), self.seg.sum((1, 2))))
        for a, b in [(2, 3), (3, 2)]:
            self.assertTrue(
                torch.equal(
                    out[a].nonzero().float().mean(0),
                    self.seg[b].nonzero().float().mean(0),
                )
            )

    def test_rejection(self):
        from synthesis import METHODS

        empty = torch.zeros_like(self.seg)
        empty[0] = 1
        for method in METHODS:
            mask, excluded, out, info = synthesize(
                empty, method, np.random.default_rng(0), self.cfg
            )
            self.assertFalse(info["success"])
            self.assertTrue(torch.equal(out, empty))
            self.assertFalse((mask + excluded).any())
        self.cfg.distances = [1000]
        self.cfg.scales = [1]
        self.cfg.angles = [0]
        self.cfg.exclude_classes = [3]
        for method in METHODS:
            mask, _, out, info = synthesize(
                self.seg, method, np.random.default_rng(0), self.cfg
            )
            self.assertFalse(mask.any())
            self.assertTrue(torch.equal(out, self.seg))

    def set_labels(self, labels):
        self.seg = torch.nn.functional.one_hot(labels, 6).permute(2, 0, 1).float()

    def test_mixed_ring(self):
        # Two different, touching rectangles. Neither has a uniform ring.
        labels = torch.zeros(128, 128, dtype=torch.long)
        labels[50:60, 50:68] = 2
        labels[60:70, 50:68] = 3
        self.set_labels(labels)
        _, _, _, info = synthesize(
            self.seg, "scaling", np.random.default_rng(1), self.cfg
        )
        self.assertEqual(info["failure"], "no_part")
        self.assertEqual(info["excluded"]["mixed"], 2)
        self.cfg.support_mode = "adaptive"
        mask, exc, out, info = synthesize(
            self.seg, "scaling", np.random.default_rng(1), self.cfg
        )
        self.assertTrue(info["success"])
        other = 5 - info["classes"][0]
        self.assertTrue(torch.equal(out[other], self.seg[other]))
        self.assertTrue(torch.equal(mask, (out != self.seg).any(0)))
        self.assertTrue(torch.equal(mask, exc))
        _, _, out, info = synthesize(
            self.seg, "swapping", np.random.default_rng(1), self.cfg
        )
        self.assertTrue(info["success"])
        self.assertTrue(torch.equal(out[2], self.seg[3]))
        self.assertTrue(torch.equal(out[3], self.seg[2]))

    def test_fill_two_backings(self):
        labels = torch.zeros(128, 128, dtype=torch.long)
        labels[:, 64:] = 1
        labels[52:76, 50:78] = 2
        self.set_labels(labels)
        self.cfg.support_mode = "adaptive"
        _, _, out, info = synthesize(
            self.seg, "scaling", np.random.default_rng(7), self.cfg
        )
        self.assertTrue(info["success"])
        self.assertEqual(out.argmax(0)[64, 50], 0)
        self.assertEqual(out.argmax(0)[64, 77], 1)
        self.assertTrue(torch.equal(out.sum(0), torch.ones_like(labels)))
        _, _, out, info = synthesize(
            self.seg, "swapping", np.random.default_rng(7), self.cfg
        )
        self.assertEqual(info["failure"], "one_class")
        self.assertTrue(torch.equal(out, self.seg))

    def test_protect_neighbors(self):
        labels = torch.zeros(128, 128, dtype=torch.long)
        labels[50:64, 50:64] = 2
        self.cfg.support_mode = "adaptive"
        self.cfg.scales = [2.0]
        self.cfg.attempts = 1
        for cls, x, reason in [(3, 66, "collision_or_support"), (2, 71, "merge")]:
            case = labels.clone()
            case[55:57, x : x + 2] = cls  # Too small for selection, still protected.
            self.set_labels(case)
            mask, exc, out, info = synthesize(
                self.seg, "scaling", np.random.default_rng(1), self.cfg
            )
            self.assertEqual(info["rejected"][reason], 1)
            self.assertFalse(info["success"])
            self.assertFalse((mask + exc).any())
            self.assertTrue(torch.equal(out, self.seg))

    def test_adaptive_all_methods(self):
        from argparser import get_argparse
        from synthesis import METHODS

        self.cfg.support_mode = get_argparse(
            ["--support_mode", "adaptive"]
        ).support_mode
        for method in METHODS:
            self.check_transform(method)


class Integration(unittest.TestCase):
    def test_switches_and_stream(self):
        from argparser import get_argparse
        from synthesis import METHODS, choose
        from salad_dataset import ImageFolderWithoutTargetWithSeg

        seg = torch.zeros(6, 256, 256)
        seg[0] = 1
        seg[0, 60:75, 80:115] = 0
        seg[2, 60:75, 80:115] = 1

        def sample(mode):
            cfg = get_argparse(
                ["--anomaly_mode", mode]
                + ([] if mode == "baseline" else ["--new_only"])
            )
            ds = ImageFolderWithoutTargetWithSeg([seg], [seg], cfg)
            ds.train = True
            torch.manual_seed(1)

            # Exercise both gate outcomes without a large legacy DFS.
            def stub(x, donor):
                torch.rand(3)
                return x[2], x[2], x

            ds.mask_fns = [stub] * 4
            names = []
            for _ in range(20):
                _, clean, out, mask, recon, name = ds[0]
                names.append(name)
                if name in METHODS:
                    self.assertTrue(torch.equal(mask, (out != clean).any(0)))
                    self.assertTrue(torch.equal(recon, 1 - mask))
            return names, torch.get_rng_state()

        names, state = sample("baseline")
        self.assertEqual(set(names), {"normal", "stub"})
        for mode in (*METHODS, "all"):
            other, after = sample(mode)
            self.assertTrue(torch.equal(state, after))
            for a, b in zip(names, other):
                self.assertEqual(a == "normal", b == "normal")
                if b != "normal":
                    self.assertIn(b, METHODS if mode == "all" else [mode])
            rng = np.random.default_rng(1)
            cfg = get_argparse(["--anomaly_mode", mode])
            self.assertAlmostEqual(
                sum(choose(cfg, rng) is None for _ in range(2000)) / 2000,
                0.5,
                delta=0.05,
            )

    def test_metrics(self):
        from tempfile import TemporaryDirectory
        from collections import Counter
        from pathlib import Path
        from argparser import get_argparse, CATEGORIES
        from ablation import directory, record, save_stats, summarize

        with TemporaryDirectory() as root:
            for mode, value in [("baseline", 50), ("all", 55)]:
                for category in CATEGORIES:
                    cfg = get_argparse(
                        [
                            "-o",
                            root,
                            "--experiment",
                            "run",
                            "-c",
                            category,
                            "--anomaly_mode",
                            mode,
                        ]
                    )
                    path = directory(cfg, True)
                    self.assertRaises(FileExistsError, directory, cfg, True)
                    save_stats(path, 1, Counter(a=2), Counter(a=1), 4)
                    record(
                        path,
                        cfg,
                        value,
                        value,
                        dict.fromkeys(
                            [
                                "All Logical",
                                "All Struct",
                                "Comp Logical",
                                "Comp Struct",
                            ],
                            value,
                        ),
                        "final",
                    )
            rows = summarize(Path(root) / "run", "final")
            self.assertEqual(len(rows), 12)
            self.assertEqual(
                rows.query("method=='all' and category=='mean5'").logical_delta.item(),
                5,
            )

    def test_loader_and_branch(self):
        from argparser import get_argparse
        from salad_dataset import ImageFolderWithoutTargetWithSeg
        from train_salad import AutoEncoder, UNet, predict_comp_map

        labels = torch.zeros(256, 256, dtype=torch.long)
        labels[40:65, 30:70] = 2
        labels[122:140, 143:175] = 3
        seg = torch.nn.functional.one_hot(labels, 6).permute(2, 0, 1).float()
        cfg = get_argparse(["--new_only", "--anomaly_mode", "swapping"])
        ds = ImageFolderWithoutTargetWithSeg([seg], [seg], cfg)
        self.assertEqual(len(ds[0]), 5)
        ds.train = True
        for seed in range(100):
            torch.manual_seed(seed)
            torch.randint(0, 1, (1,))
            if torch.rand(1).item() > 0.5 and torch.randint(0, 4, (1,)).item() == 2:
                break
        torch.manual_seed(seed)
        _, clean, out, mask, recon, method = ds[0]
        self.assertEqual(method, "swapping")
        self.assertTrue(mask.any())
        self.assertTrue(torch.equal(recon, 1 - mask))
        self.assertTrue(torch.equal(mask, (out != clean).any(0)))
        pred = predict_comp_map(out, AutoEncoder({}).eval(), UNet({}).eval())
        self.assertEqual(pred.shape, (1, 256, 256))
        self.assertTrue(torch.isfinite(pred).all())

    def test_noop_legacy_paste(self):
        from salad_dataset import ImageFolderWithoutTargetWithSeg
        from argparser import get_argparse

        seg = torch.zeros(6, 256, 256)
        seg[0] = 1
        ds = ImageFolderWithoutTargetWithSeg([seg], [seg], get_argparse([]))
        ds.train = True
        ds.mask_fns = [ds.mask_fns[2]]
        torch.manual_seed(0)
        _, _, out, mask, recon, name = ds[0]
        self.assertEqual(name, "copy_label_diff_img")
        self.assertTrue(torch.equal(out, seg))
        self.assertFalse(mask.any())
        self.assertTrue(recon.all())
