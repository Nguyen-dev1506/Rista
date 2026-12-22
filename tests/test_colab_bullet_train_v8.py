"""Unit tests for tools/colab_bullet_train_v8.py."""

from __future__ import annotations

import array
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import colab_bullet_train_v8 as v8  # noqa: E402


def _make_synthetic_nnue(path: Path, l0w_val: int = 10, l1w_val: int = 20, tail: bytes = b"") -> None:
    n_l0w = v8.FEATURE_SIZE * v8.HL_SIZE
    n_l0b = v8.HL_SIZE
    n_l1w = v8.NUM_OUTPUT_BUCKETS * (2 * v8.HL_SIZE)
    n_l1b = v8.NUM_OUTPUT_BUCKETS

    arr = array.array("h", [l0w_val] * n_l0w + [1] * n_l0b + [l1w_val] * n_l1w + [5] * n_l1b)
    if sys.byteorder != "little":
        arr.byteswap()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(arr.tobytes() + tail)


class TestColabBulletTrainV8(unittest.TestCase):
    def test_parse_args_defaults_and_smoke(self) -> None:
        args = v8.parse_args([])
        self.assertEqual(args.positions, 1_375_000_000)
        self.assertEqual(len(args.dataset_urls), 11)
        self.assertEqual(args.superbatches, 300)
        self.assertEqual(args.warmup_batches, 1000)
        self.assertLessEqual(args.warmup_batches, args.batches_per_superbatch)
        self.assertAlmostEqual(args.wdl_start, 0.30)
        self.assertAlmostEqual(args.wdl_end, 0.65)
        self.assertAlmostEqual(args.loss_power, 2.5)
        self.assertAlmostEqual(args.eval_scale, 400.0)
        self.assertEqual(args.net_id, "rista_v8_768_k8_b8")

        smoke = v8.parse_args(["--smoke"])
        self.assertTrue(smoke.smoke)
        self.assertEqual(smoke.positions, 1_000_000)
        self.assertEqual(len(smoke.dataset_urls), 1)
        self.assertEqual(smoke.superbatches, 2)
        self.assertEqual(smoke.warmup_batches, 16)
        self.assertLessEqual(smoke.warmup_batches, smoke.batches_per_superbatch)
        self.assertEqual(smoke.net_id, "rista_v8_768_k8_b8_smoke")

        with self.assertRaises(SystemExit):
            v8.parse_args(["--batches-per-superbatch", "100", "--warmup-batches", "101"])

    def test_generate_main_rs_contains_required_bullet_constructs(self) -> None:
        args = v8.parse_args([])
        rs = v8.generate_main_rs(args)
        for token in (
            "ChessBucketsMirrored::new(BUCKET_LAYOUT)",
            "MaterialCount::<NUM_OUTPUT_BUCKETS>",
            'builder.new_weights("l0f"',
            "lr::Warmup",
            "warmup_batches: 1000,",
            "lr::CosineDecayLR",
            "wdl::LinearWDL { start: 0.3f32, end: 0.65f32 }",
            "output.sigmoid().power_error(target, 2.5f32)",
            "min_weight: -0.99",
            "min_weight: -1.98",
            "optimiser_state",
            "DirectSequentialDataLoader",
        ):
            self.assertIn(token, rs)

    def test_binary_verify_clean_strip_and_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            raw_with_tail = tdir / "quantised.bin"
            clean_nnue = tdir / "clean.nnue"
            _make_synthetic_nnue(raw_with_tail, l0w_val=15, l1w_val=64, tail=v8.BULLET_TAIL_MAGIC)

            stats = v8.write_clean_nnue(raw_with_tail, clean_nnue)
            self.assertEqual(clean_nnue.stat().st_size, v8.RAW_NET_BYTES)
            self.assertEqual(stats["l0w"], (15, 15))
            self.assertEqual(stats["l1w"], (64, 64))

            # Reject |l1w| > 128
            bad_l1 = tdir / "bad_l1.nnue"
            _make_synthetic_nnue(bad_l1, l0w_val=10, l1w_val=129)
            with self.assertRaises(RuntimeError):
                v8.verify_nnue_binary(bad_l1)

            # Reject all-zero l0w
            bad_zero = tdir / "bad_zero.nnue"
            _make_synthetic_nnue(bad_zero, l0w_val=0, l1w_val=10)
            with self.assertRaises(RuntimeError):
                v8.verify_nnue_binary(bad_zero)

            # Reject invalid size
            bad_size = tdir / "bad_size.nnue"
            bad_size.write_bytes(b"1234")
            with self.assertRaises(RuntimeError):
                v8.verify_nnue_binary(bad_size)

    def test_swa_averaging_and_bundle_export(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            ckpt_dir = tdir / "checkpoints"
            exports_dir = tdir / "exports"
            out_nnue = tdir / "final.nnue"

            c1 = ckpt_dir / f"{v8.NET_ID}-290"
            c2 = ckpt_dir / f"{v8.NET_ID}-300"
            _make_synthetic_nnue(c1 / "quantised.bin", l0w_val=10, l1w_val=20, tail=v8.BULLET_TAIL_MAGIC)
            _make_synthetic_nnue(c2 / "quantised.bin", l0w_val=20, l1w_val=40, tail=v8.BULLET_TAIL_MAGIC)

            self.assertTrue(v8.is_exportable_checkpoint(c1))
            self.assertFalse(v8.is_resumable_checkpoint(c1))

            # Add optimiser_state/ files to c2
            opt_sub = c2 / "optimiser_state"
            opt_sub.mkdir()
            for fname in v8.OPTIMISER_STATE_FILES:
                (opt_sub / fname).write_bytes(b"\x01" * 16)
            self.assertTrue(v8.is_resumable_checkpoint(c2))

            v8.export_periodic_checkpoints(ckpt_dir, exports_dir, drive_enabled=False, net_id=v8.NET_ID)
            args = v8.parse_args(["--no-drive", "--swa-start", "290", "--swa-end", "300"])
            v8.export_final_and_swa(ckpt_dir, exports_dir, out_nnue, drive_enabled=False, args=args)

            self.assertTrue(out_nnue.is_file())
            self.assertEqual(out_nnue.stat().st_size, v8.RAW_NET_BYTES)

            swa_nnue = out_nnue.with_name(f"{v8.NET_ID}_swa.nnue")
            self.assertTrue(swa_nnue.is_file())
            swa_stats = v8.verify_nnue_binary(swa_nnue)
            self.assertEqual(swa_stats["l0w"], (15, 15))
            self.assertEqual(swa_stats["l1w"], (30, 30))

            zip_path = out_nnue.with_name(f"{v8.NET_ID}_bundle.zip")
            self.assertTrue(zip_path.is_file())
            with zipfile.ZipFile(zip_path, "r") as zf:
                names = set(zf.namelist())
                self.assertIn(out_nnue.name, names)
                self.assertIn(swa_nnue.name, names)

    def test_cpp_parity_against_rista_exe(self) -> None:
        exe_path = ROOT / "rista.exe"
        nnue_path = ROOT / "rista_768_k8_b8.nnue"
        if not exe_path.is_file() or not nnue_path.is_file():
            self.skipTest("rista.exe or rista_768_k8_b8.nnue not present")

        ev = v8.CppParityEvaluator(nnue_path)
        cmds = "\n".join(f"position fen {fen}\neval" for _, fen in v8.CALIBRATION_FENS) + "\nquit\n"
        out = subprocess.run([str(exe_path)], input=cmds, text=True, capture_output=True, check=True).stdout
        cpp_evals = [int(line.split("Eval:")[1].strip()) for line in out.splitlines() if "Eval:" in line]
        self.assertEqual(len(cpp_evals), len(v8.CALIBRATION_FENS))

        for (label, fen), cpp_cp in zip(v8.CALIBRATION_FENS, cpp_evals):
            _, py_npm_cp = ev.evaluate_fen(fen)
            self.assertEqual(py_npm_cp, cpp_cp, f"C++ parity mismatch for {label}: py={py_npm_cp} vs cpp={cpp_cp}")


if __name__ == "__main__":
    unittest.main()
