#!/usr/bin/env python3
"""SM75 / non-SM75 mainline compatibility tests for the console and data layer."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import launcher_console as lc  # noqa: E402
import launcher_console_data as data  # noqa: E402
import launcher_ui as ui  # noqa: E402


def write_model(directory: Path, *, model_type: str = "qwen3_5") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(
        json.dumps(
            {
                "model_type": model_type,
                "architectures": ["Qwen3_5ForCausalLM"],
                "max_position_embeddings": 131072,
            }
        ),
        encoding="utf-8",
    )
    (directory / "model.safetensors").write_bytes(b"weights")


def state_text_map(path: Path) -> dict[str, str]:
    return data.parse_shell_state(path.read_text(encoding="utf-8"))


class SM75CompatConsoleTests(unittest.TestCase):
    def make_app(
        self,
        tmp: Path,
        gpu_spec: str,
        *,
        page: str = "settings",
        lang: str = "en",
    ) -> lc.ConsoleApp:
        tmp.mkdir(parents=True, exist_ok=True)
        log_dir = tmp / "logs"
        log_dir.mkdir(exist_ok=True)
        profile_dir = tmp / "profiles"
        template_dir = profile_dir / "templates"
        template_dir.mkdir(parents=True, exist_ok=True)
        with mock.patch.dict(os.environ, {"LAUNCHER_CONSOLE_GPU_SPEC": gpu_spec}):
            app = lc.ConsoleApp(
                root=ROOT,
                log_dir=log_dir,
                state_file=log_dir / "start-manager.state",
                profile_dir=profile_dir,
                template_dir=template_dir,
                ui_state_path=tmp / "ui.json",
                lang=lang,
                theme="dark",
                color_mode="never",
                page=page,
                snapshot=True,
            )
        app.controller.stop()
        return app

    def test_arch_policy_matrix_and_query_gpus(self) -> None:
        self.assertEqual((7, 5), data.parse_compute_cap("7.5"))
        self.assertEqual((8, 6), data.parse_compute_cap("sm86"))
        self.assertIsNone(data.parse_compute_cap("N/A"))
        self.assertEqual("SM75", data.GpuInfo(0, "RTX 2080 Ti", compute_cap="7.5").arch_badge("en"))
        self.assertEqual("", data.GpuInfo(0, "CMP 90HX", compute_cap="8.6").arch_badge("zh"))
        self.assertEqual("", data.GpuInfo(0, "CMP 90HX", compute_cap="8.6").arch_badge("en"))
        self.assertEqual("", data.GpuInfo(0, "GTX 1070 Ti", compute_cap="6.1").arch_badge("en"))
        self.assertEqual("", data.GpuInfo(3, "Mystery", compute_cap="").arch_badge("en"))

        sm75 = data.GpuInfo(0, "RTX 2080 Ti", compute_cap="7.5")
        sm86 = data.GpuInfo(1, "CMP 90HX", compute_cap="8.6")
        legacy = data.GpuInfo(2, "GTX 1070 Ti", compute_cap="6.1")
        unknown = data.GpuInfo(3, "Mystery", compute_cap="")

        native = data.resolve_arch_policy([sm75], [0], force_sm75=True)
        self.assertEqual("sm75_native", native.arch_mode)
        self.assertFalse(native.force_sm75)
        self.assertTrue(native.sm75_features_enabled)

        compat = data.resolve_arch_policy([sm86], [1])
        self.assertEqual("mainline_compat", compat.arch_mode)
        self.assertEqual("non_sm75", compat.gpu_arch_class)
        self.assertTrue(compat.compatibility_mode)

        forced = data.resolve_arch_policy([sm86], [1], force_sm75=True)
        self.assertEqual("sm75_forced", forced.arch_mode)
        self.assertTrue(forced.force_sm75)
        self.assertTrue(forced.sm75_features_enabled)

        mixed = data.resolve_arch_policy([sm75, sm86], [0, 1])
        self.assertEqual("mainline_compat", mixed.arch_mode)
        self.assertTrue(mixed.mixed_arch)

        old = data.resolve_arch_policy([legacy], [2])
        self.assertEqual("unsupported_legacy", old.gpu_arch_class)
        self.assertEqual("mainline_compat", old.arch_mode)

        unk = data.resolve_arch_policy([unknown], [3])
        self.assertEqual("unknown", unk.gpu_arch_class)
        self.assertEqual("mainline_compat", unk.arch_mode)

        with mock.patch.dict(
            os.environ,
            {"LAUNCHER_CONSOLE_GPU_SPEC": "0:A:1024:0:cap=8.6,1:B:1024:0:cap=7.5,2:C:1024:0"},
        ):
            gpus = data.query_gpus()
        self.assertEqual(["8.6", "7.5", ""], [gpu.compute_cap for gpu in gpus])
        missing_cap_policy = data.resolve_arch_policy(gpus, [2])
        self.assertEqual("mainline_compat", missing_cap_policy.arch_mode)
        self.assertEqual("unknown", missing_cap_policy.gpu_arch_class)

        stdout = (
            "0, CMP 90HX, 10240, 9000, 1240, 10, 5, 40, 120, 45, 1200, 1800, 30, 4, 16, 8.6\n"
            "1, RTX 2080 Ti, 11264, 10000, 1264, 10, 5, 45, 90, 55, 1500, 1800, 30, 3, 16, 7.5\n"
            "2, Mystery, 1024, 1000, 24, 0, 0, 30, 50, 30, 100, 100, 0, 1, 1, N/A\n"
        )
        fake = SimpleNamespace(returncode=0, stdout=stdout, stderr="")
        with mock.patch.object(data.subprocess, "run", return_value=fake):
            real = data.query_gpus()
        self.assertEqual(["8.6", "7.5", ""], [gpu.compute_cap for gpu in real])

    def test_gpu_rows_clickable_and_compat_settings_switch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = self.make_app(tmp_path, "0:CMP 90HX:10240:256:cap=8.6", page="topology")
            self.assertEqual("mainline_compat", app.current_arch_policy().arch_mode)
            lines = "\n".join(app.snapshot_lines(120, 36, "none"))
            self.assertIn("GPU 0 CMP 90HX", lines)
            self.assertNotIn("SM86", lines)
            self.assertIn("mainline compat", lines)
            cv = app.build_canvas(120, 36)
            gpu_hit = next(h for h in cv.hits if h.action == ("topo_gpu", 0))
            app.handle_mouse(ui.MouseEvent("press", gpu_hit.x + 1, gpu_hit.y, 0))
            self.assertEqual([], app.selected_gpus)
            cv = app.build_canvas(120, 36)
            gpu_hit = next(h for h in cv.hits if h.action == ("topo_gpu", 0))
            app.handle_mouse(ui.MouseEvent("press", gpu_hit.x + 1, gpu_hit.y, 0))
            self.assertEqual([0], app.selected_gpus)

            app.config.values["MODEL_FAMILY"] = "qwen4_moe"
            app.config.values["QWEN4_SM75_TUNING"] = "1"
            app.config.values["QWEN4_HC_SP"] = "1"
            app.config.values["KV_CACHE_DTYPE"] = "int4_group32_swa_fp16"
            app.config.values["SPECULATIVE_METHOD"] = "dflash"
            app.config.values["SPECULATIVE_TOKENS"] = "7"
            app.config.values["SPECULATIVE_MODEL"] = "/tmp/draft"
            app.config.save_state()
            app.switch_page("settings")
            app.select_setting_category(app.settings_categories().index("runtime"))
            keys_before = [spec.key for spec in app.settings_fields()]
            spec = next(s for s in app.settings_fields() if s.key == "QWEN4_SM75_TUNING")
            idx = keys_before.index(spec.key)
            self.assertTrue(app.is_setting_disabled(spec))
            text, kind = app.field_display_value(spec)
            self.assertIn("not active", text)
            self.assertEqual("disabled", kind)

            lines = "\n".join(app.snapshot_lines(120, 42, "none"))
            self.assertIn("Mainline compatibility", lines)
            self.assertIn("Use SM75 feature settings", lines)
            cv = app.build_canvas(120, 42)
            self.assertTrue(any(h.action == ("settings_toggle_sm75_override",) for h in cv.hits))

            app.activate_setting(idx)
            self.assertIsNone(app.modal)
            self.assertTrue(app.toasts)
            self.assertIn("SM75-only", app.toasts[-1]["text"])
            self.assertTrue(app.step_setting(idx, 1))
            self.assertEqual("1", app.config.get("QWEN4_SM75_TUNING"))
            app.apply_config_value("QWEN4_SM75_TUNING", "0")
            self.assertEqual("1", app.config.get("QWEN4_SM75_TUNING"))
            app.apply_config_value("KV_CACHE_DTYPE", "nvfp4")
            self.assertEqual("int4_group32_swa_fp16", app.config.get("KV_CACHE_DTYPE"))

            app.select_setting_category(app.settings_categories().index("kv"))
            kv_spec = next(s for s in app.settings_fields() if s.key == "KV_CACHE_DTYPE")
            self.assertIn("not active", app.field_display_value(kv_spec)[0])
            self.assertIn("auto", app.field_display_value(kv_spec)[0])
            app.open_choice_for_spec(kv_spec)
            choices = [item[0] for item in app.modal["items"]]
            self.assertIn("fp8", choices)
            self.assertIn("float16", choices)
            self.assertIn("auto", choices)
            self.assertNotIn("nvfp4", choices)
            self.assertNotIn("int4_group32_swa_fp16", choices)
            self.assertNotIn("turboquant_k8v4", choices)
            app.close_modal()

            app.apply_custom_overrides("QWEN4_SM75_TUNING=0; MY_MAINLINE_VALUE=1")
            self.assertEqual("1", app.config.get("QWEN4_SM75_TUNING"))
            self.assertNotIn("MY_MAINLINE_VALUE", app.config.values)

            app.select_setting_category(app.settings_categories().index("model"))
            model_specs = app.settings_fields()
            topk_idx = next(i for i, s in enumerate(model_specs) if s.key == "QWEN4_MOE_TOP_K")
            self.assertTrue(app.setting_is_numeric(model_specs[topk_idx]))
            app.settings_field = topk_idx
            app.settings_scroll = max(0, topk_idx - 4)
            cv = app.build_canvas(120, 42)
            self.assertFalse(
                any(
                    isinstance(h.action, tuple)
                    and h.action[:2] == ("settings_step", topk_idx)
                    for h in cv.hits
                )
            )
            self.assertTrue(any(h.action == ("settings_field", topk_idx) for h in cv.hits))

            app.switch_page("settings")
            app.select_setting_category(app.settings_categories().index("runtime"))
            app.handle_action(("settings_toggle_sm75_override",))
            self.assertIsNotNone(app.modal)
            self.assertEqual("confirm", app.modal["kind"])
            self.assertTrue(app.modal.get("default_cancel"))
            self.assertIn("Forcing SM75 features", app.modal["body"])
            app.handle_key(ui.KeyEvent("enter"))
            self.assertIsNone(app.modal)
            self.assertEqual("0", app.config.get("FORCE_SM75_FEATURES"))

            app.handle_action(("settings_toggle_sm75_override",))
            # Mouse click on OK only arms the default-cancel confirmation.
            app.handle_action(("modal_ok",))
            self.assertEqual("0", app.config.get("FORCE_SM75_FEATURES"))
            self.assertIsNotNone(app.modal)
            app.handle_action(("modal_ok",))
            self.assertEqual("1", app.config.get("FORCE_SM75_FEATURES"))
            self.assertFalse(app.is_setting_disabled(spec))
            self.assertEqual("sm75_forced", app.current_arch_mode())
            self.assertEqual(keys_before, [s.key for s in app.settings_fields()])
            self.assertEqual("1", app.config.get("QWEN4_SM75_TUNING"))
            self.assertEqual("dflash", app.config.get("SPECULATIVE_METHOD"))
            self.assertEqual(
                "1",
                state_text_map(tmp_path / "logs" / "start-manager.state").get("FORCE_SM75_FEATURES"),
            )

            app.config.reload()
            self.assertEqual("1", app.config.get("FORCE_SM75_FEATURES"))
            app.handle_action(("settings_toggle_sm75_override",))
            self.assertEqual("0", app.config.get("FORCE_SM75_FEATURES"))
            self.assertEqual("mainline_compat", app.current_arch_mode())
            app.close()

    def test_mixed_gpu_resets_force_when_switching_back_to_sm75(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = self.make_app(
                tmp_path,
                "0:RTX 2080 Ti:11264:512:cap=7.5,1:CMP 90HX:10240:256:cap=8.6",
                page="topology",
            )
            self.assertEqual([0, 1], app.selected_gpus)
            policy = app.current_arch_policy()
            self.assertTrue(policy.mixed_arch)
            self.assertEqual("mainline_compat", policy.arch_mode)
            lines = "\n".join(app.snapshot_lines(120, 36, "none"))
            self.assertIn("[SM75]", lines)
            self.assertNotIn("SM86", lines)
            self.assertIn("mixed", lines)

            app.switch_page("settings")
            app.handle_action(("settings_toggle_sm75_override",))
            lines = "\n".join(app.snapshot_lines(120, 40, "none"))
            self.assertIn("Mixed", lines)
            app.handle_action(("modal_ok",))
            self.assertEqual("0", app.config.get("FORCE_SM75_FEATURES"))
            app.handle_action(("modal_ok",))
            self.assertEqual("1", app.config.get("FORCE_SM75_FEATURES"))
            self.assertEqual("sm75_forced", app.current_arch_mode())

            # Force is per-instance risk acknowledgement: dropping the SM75
            # card leaves it active on the remaining non-SM75 GPU.
            app.toggle_gpu(0)
            self.assertEqual([1], app.selected_gpus)
            self.assertEqual("1", app.config.get("FORCE_SM75_FEATURES"))
            self.assertEqual("sm75_forced", app.current_arch_mode())
            app.toggle_gpu(0)
            self.assertEqual([0, 1], app.selected_gpus)

            app.toggle_gpu(1)
            self.assertEqual([0], app.selected_gpus)
            self.assertEqual("0", app.config.get("FORCE_SM75_FEATURES"))
            self.assertEqual("sm75_native", app.current_arch_mode())
            self.assertTrue(any("Pure SM75" in item["text"] for item in app.toasts))
            self.assertEqual(
                "0",
                state_text_map(tmp_path / "logs" / "start-manager.state").get("FORCE_SM75_FEATURES"),
            )
            app.close()

    def test_legacy_and_unknown_gpu_warnings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            legacy = self.make_app(tmp_path / "legacy", "0:GTX 1070 Ti:8192:0:cap=6.1", page="settings")
            self.assertEqual("unsupported_legacy", legacy.current_arch_policy().gpu_arch_class)
            lines = "\n".join(legacy.snapshot_lines(120, 42, "none"))
            self.assertIn("older than SM75", lines)
            legacy.switch_page("topology")
            lines = "\n".join(legacy.snapshot_lines(120, 36, "none"))
            self.assertIn("GPU 0 GTX 1070 Ti", lines)
            self.assertNotIn("SM61", lines)
            legacy.close()

            unknown = self.make_app(tmp_path / "unknown", "0:Mystery:8192:0:cap=N/A", page="settings")
            self.assertEqual("unknown", unknown.current_arch_policy().gpu_arch_class)
            self.assertEqual("mainline_compat", unknown.current_arch_mode())
            lines = "\n".join(unknown.snapshot_lines(120, 42, "none"))
            self.assertIn("unknown", lines.lower())
            unknown.lang = "zh"
            zh_lines = "\n".join(unknown.snapshot_lines(120, 42, "none"))
            self.assertIn("使用 SM75 特性设置", zh_lines)
            self.assertIn("主线兼容", zh_lines)
            unknown.close()

    def test_profile_compat_warning_and_profile_guide(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "model"
            write_model(model_dir, model_type="qwen3_5")
            app = self.make_app(tmp_path, "0:CMP 90HX:10240:256:cap=8.6", page="profiles")
            app.config.set("MODEL_DIR", str(model_dir))
            app.config.set("MODEL_FAMILY", "qwen4_moe")
            profile = data.ProfileInfo(
                path=tmp_path / "profiles" / "legacy.env",
                relative="legacy.env",
                values={
                    "MODEL_FAMILY": "qwen4_moe",
                    "QWEN4_SM75_TUNING": "1",
                    "KV_CACHE_DTYPE": "int4_group32_swa_fp16",
                    "SPECULATIVE_METHOD": "dflash",
                },
                family="qwen4_moe",
                variant="custom",
                quant="fp8",
                kv_dtype="int4_group32_swa_fp16",
                max_model_len="4096",
                max_num_seqs="1",
                speculative="dflash",
                message_type="text-only",
                topology_hint="1x24G",
            )
            app.config.apply_profile(profile)
            self.assertEqual("1", app.config.values.get("QWEN4_SM75_TUNING"))
            self.assertEqual("1", app.config.base.get("QWEN4_SM75_TUNING"))
            app._warn_profile_compat(profile)
            self.assertTrue(any("Mainline compatibility mode" in item["text"] for item in app.toasts))
            args, _env = app.config.build_launch_command(arch_policy=app.current_arch_policy())
            self.assertFalse(any("QWEN4_SM75_TUNING" in arg for arg in args))
            self.assertFalse(any("int4_group32_swa_fp16" in arg for arg in args))
            self.assertIn("KV_CACHE_DTYPE=auto", args)
            self.assertIn("SPECULATIVE_METHOD=none", args)
            self.assertIn("SPECULATIVE_TOKENS=0", args)

            app.open_profile_guide_modal()
            session = app._profile_guide_session
            self.assertIsNotNone(session)
            self.assertEqual("mainline_compat", session.get("arch_mode"))
            self.assertTrue(all(value in {"fp8", "float16"} for value, _label in session["kv_options"]))
            items = app._profile_guide_choice_items("spec_type", session)
            self.assertEqual(["mtp"], [item[0] for item in items])
            session["kv"] = "turboquant_k8v4"
            session["quantization"] = "humming"
            session["spec_kind"] = "dspine"
            session["spec_tokens"] = 7
            session["draft_model"] = "/tmp/draft"
            session["kv_user_selected"] = True
            session["spec_user_selected"] = True
            app._profile_guide_apply_session(clear_profile=True)
            self.assertEqual("auto", app.config.get("KV_CACHE_DTYPE"))
            self.assertEqual("none", app.config.get("SPECULATIVE_METHOD"))
            self.assertEqual("0", app.config.get("SPECULATIVE_TOKENS"))
            self.assertEqual("", app.config.get("QUANTIZATION"))
            self.assertEqual("1", app.config.get("QWEN4_SM75_TUNING"))
            self.assertNotIn("VLLM_KV_CACHE_LAYOUT", app.config.values)
            app.close()

    def test_state_old_values_survive_save_profile_and_new_instance_resets_force(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            profile_dir = tmp_path / "profiles"
            template_dir = profile_dir / "templates"
            template_dir.mkdir(parents=True)
            state_file = tmp_path / "logs" / "start-manager.state"
            state_file.parent.mkdir()
            state_file.write_text(
                "launcher_state_version=2\n"
                "MODEL_DIR=/tmp/model\n"
                "MODEL_FAMILY=qwen4_moe\n"
                "QWEN4_SM75_TUNING=1\n"
                "QWEN4_HC_SP=1\n"
                "KV_CACHE_DTYPE=turboquant_k8v4\n"
                "SPECULATIVE_METHOD=dflash\n"
                "SPECULATIVE_TOKENS=7\n"
                "SPECULATIVE_MODEL=/tmp/draft\n"
                "QUANTIZATION=humming\n"
                "FORCE_SM75_FEATURES=0\n",
                encoding="utf-8",
            )
            ui_state = data.UiState(path=tmp_path / "ui.json")
            cfg = data.LauncherConfig(ROOT, state_file.parent, state_file, profile_dir, template_dir, ui_state)
            policy = data.resolve_arch_policy([data.GpuInfo(0, "CMP 90HX", compute_cap="8.6")], [0])
            saved = cfg.save_as_profile("compat-saved", arch_mode="mainline_compat")
            text = saved.read_text(encoding="utf-8")
            self.assertNotIn("QWEN4_SM75_TUNING", text)
            self.assertNotIn("QWEN4_HC_SP", text)
            self.assertNotIn("humming", text)
            self.assertNotIn("dflash", text)
            self.assertIn("KV_CACHE_DTYPE=auto", text)
            self.assertIn("SPECULATIVE_METHOD=none", text)
            self.assertIn("SPECULATIVE_TOKENS=0", text)
            self.assertEqual("1", cfg.get("QWEN4_SM75_TUNING"))
            self.assertEqual("1", cfg.get("QWEN4_HC_SP"))
            self.assertEqual("turboquant_k8v4", cfg.get("KV_CACHE_DTYPE"))
            self.assertEqual("dflash", cfg.get("SPECULATIVE_METHOD"))
            self.assertEqual("7", cfg.get("SPECULATIVE_TOKENS"))
            self.assertEqual("humming", cfg.get("QUANTIZATION"))
            launch_args, _env = cfg.build_launch_command(arch_policy=policy)
            self.assertIn("KV_CACHE_DTYPE=auto", launch_args)
            self.assertIn("SPECULATIVE_METHOD=none", launch_args)
            self.assertIn("SPECULATIVE_TOKENS=0", launch_args)
            self.assertFalse(any("QWEN4_SM75_TUNING" in arg for arg in launch_args))

            cfg.values["FORCE_SM75_FEATURES"] = "1"
            cfg.save_state()
            snapshot = cfg.snapshot()
            preset = cfg.instance_preset_snapshot()
            self.assertNotIn("FORCE_SM75_FEATURES", preset["values"])
            manager = data.InstanceManager(
                root=ROOT,
                base_log_dir=state_file.parent,
                base_state_file=state_file,
                meta_file=tmp_path / "instances.json",
                profile_dir=profile_dir,
                template_dir=template_dir,
                ui_state=ui_state,
            )
            record = manager.create_from_snapshot(
                "clone",
                snapshot,
                port="8100",
                gpu_devices="0",
            )
            new_cfg = manager.config_for(record)
            self.assertEqual("0", new_cfg.get("FORCE_SM75_FEATURES"))
            self.assertEqual(
                "0",
                state_text_map(record.state_file).get("FORCE_SM75_FEATURES"),
            )

    def test_force_key_reserved_from_advanced_overrides_snapshots_and_presets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = self.make_app(tmp_path, "0:CMP 90HX:10240:256:cap=8.6", page="settings")
            parsed, error = app.parse_custom_overrides("FORCE_SM75_FEATURES=1\nMY_VALUE=1")
            self.assertIsNone(parsed)
            self.assertIn("FORCE_SM75_FEATURES", error)
            self.assertNotIn("FORCE_SM75_FEATURES", [spec.key for spec in data.FIELD_SPECS])
            self.assertIn("FORCE_SM75_FEATURES", data.META_KEYS)

            app.config.values["FORCE_SM75_FEATURES"] = "1"
            app.apply_config_value("FORCE_SM75_FEATURES", "0")
            self.assertEqual("1", app.config.get("FORCE_SM75_FEATURES"))

            snapshot = app.config.snapshot()
            self.assertNotIn("FORCE_SM75_FEATURES", snapshot["values"])
            snapshot["values"]["FORCE_SM75_FEATURES"] = "1"
            snapshot["explicit"] = ["FORCE_SM75_FEATURES"]
            app.config.apply_snapshot(snapshot)
            self.assertEqual("0", app.config.get("FORCE_SM75_FEATURES"))
            self.assertNotIn("FORCE_SM75_FEATURES", app.config.explicit)
            preset = app.config.instance_preset_snapshot()
            self.assertNotIn("FORCE_SM75_FEATURES", preset["values"])
            self.assertNotIn("FORCE_SM75_FEATURES", preset["explicit"])
            app.close()

    def test_profile_guide_preserves_old_sm75_values_and_rolls_back(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "model"
            write_model(model_dir, model_type="qwen3_5")
            app = self.make_app(tmp_path, "0:CMP 90HX:10240:256:cap=8.6", page="profiles")
            app.config.set("MODEL_DIR", str(model_dir))
            app.config.set("MODEL_FAMILY", "qwen4_moe")
            app.config.set("QWEN4_SM75_TUNING", "1")
            app.config.set("KV_CACHE_DTYPE", "int4_group32_swa_fp16")
            app.config.set("QUANTIZATION", "humming")
            app.config.set("SPECULATIVE_METHOD", "dflash")
            app.config.set("SPECULATIVE_TOKENS", "7")
            app.config.set("SPECULATIVE_ATTENTION_BACKEND", "TRITON_ATTN")
            app.open_profile_guide_modal()
            session = app._profile_guide_session
            self.assertIsNotNone(session)
            session["kv"] = "turboquant_k8v4"
            session["quantization"] = "humming"
            session["spec_kind"] = "dspine"
            session["spec_tokens"] = 7
            session["draft_model"] = "/tmp/draft"
            app._profile_guide_apply_session(clear_profile=True)
            self.assertEqual("1", app.config.get("QWEN4_SM75_TUNING"))
            self.assertEqual("int4_group32_swa_fp16", app.config.get("KV_CACHE_DTYPE"))
            self.assertEqual("humming", app.config.get("QUANTIZATION"))
            self.assertEqual("dflash", app.config.get("SPECULATIVE_METHOD"))
            self.assertEqual("7", app.config.get("SPECULATIVE_TOKENS"))
            self.assertEqual("TRITON_ATTN", app.config.get("SPECULATIVE_ATTENTION_BACKEND"))
            args, _env = app.config.build_launch_command(arch_policy=app.current_arch_policy())
            self.assertIn("KV_CACHE_DTYPE=auto", args)
            self.assertIn("SPECULATIVE_METHOD=none", args)
            self.assertIn("SPECULATIVE_TOKENS=0", args)

            app._profile_guide_capture_rollback()
            app.config.set("KV_CACHE_DTYPE", "fp8")
            app.config.set("QWEN4_SM75_TUNING", "0")
            app.config.set("FORCE_SM75_FEATURES", "1")
            app._profile_guide_restore_rollback()
            self.assertEqual("int4_group32_swa_fp16", app.config.get("KV_CACHE_DTYPE"))
            self.assertEqual("1", app.config.get("QWEN4_SM75_TUNING"))
            self.assertEqual("0", app.config.get("FORCE_SM75_FEATURES"))
            self.assertEqual(
                "int4_group32_swa_fp16",
                state_text_map(tmp_path / "logs" / "start-manager.state").get(
                    "KV_CACHE_DTYPE"
                ),
            )
            app.close()

    def test_compat_sanitizer_attention_and_save_profile_spec_cleanup(self) -> None:
        raw = json.dumps(
            {
                "keep": 1,
                "sm75_flag": True,
                "qwen4_loop_adapter": "/x",
                "qwen4_moe": {"top_k": 4},
                "gdn_prefill_backend": "flashqla_legacy",
                "nested": {"vllm_sm75_foo": 1, "ok": 2, "note": "vllm_sm75_engine"},
            }
        )
        sanitized = data.sanitize_compat_additional_config(raw)
        self.assertEqual({"keep": 1, "nested": {"ok": 2}}, json.loads(sanitized))
        self.assertEqual("", data.sanitize_compat_additional_config('{"sm75_only":1}'))
        self.assertTrue(
            data.option_disabled_for_arch("ATTENTION_BACKEND", "FLASHQLA", "mainline_compat")
        )
        self.assertEqual(
            "",
            data.effective_value_for_arch(
                "ATTENTION_BACKEND", "FLASHQLA", "mainline_compat"
            )[0],
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "model"
            write_model(model_dir, model_type="qwen3")
            app = self.make_app(tmp_path, "0:CMP 90HX:10240:256:cap=8.6", page="profiles")
            app.config.values.update(
                {
                    "MODEL_DIR": str(model_dir),
                    "MODEL_FAMILY": "qwen4_moe",
                    "SPECULATIVE_METHOD": "mtp",
                    "SPECULATIVE_TOKENS": "3",
                    "SPECULATIVE_MODEL": "/tmp/mtp-draft",
                    "SPECULATIVE_ATTENTION_BACKEND": "TRITON_ATTN",
                    "SPECULATIVE_KV_CACHE_DTYPE": "fp8",
                    "SPECULATIVE_DRAFT_TP_SIZE": "2",
                    "SPECULATIVE_MAX_MODEL_LEN": "4096",
                    "SPECULATIVE_DRAFT_SAMPLE_METHOD": "probabilistic",
                    "SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH": "1",
                    "SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION": "1",
                    "SPECULATIVE_CONFIG": '{"method":"dflash"}',
                }
            )
            saved = app.config.save_as_profile("compat-mtp", arch_mode="mainline_compat")
            text = saved.read_text(encoding="utf-8")
            self.assertIn("SPECULATIVE_METHOD=mtp", text)
            self.assertIn("SPECULATIVE_TOKENS=3", text)
            for key in (
                "SPECULATIVE_ATTENTION_BACKEND",
                "SPECULATIVE_KV_CACHE_DTYPE",
                "SPECULATIVE_DRAFT_TP_SIZE",
                "SPECULATIVE_MAX_MODEL_LEN",
                "SPECULATIVE_DRAFT_SAMPLE_METHOD",
                "SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH",
                "SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION",
                "SPECULATIVE_CONFIG",
            ):
                self.assertNotIn(key, text)
            app.close()

    def test_gpu_metadata_refresh_resets_force_and_advanced_gpu_devices_syncs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = self.make_app(
                tmp_path,
                "0:CMP 90HX:10240:256:cap=8.6,1:CMP 90HX:10240:256:cap=8.6",
                page="topology",
            )
            self.assertEqual([0, 1], app.selected_gpus)
            app.apply_config_value("GPU_DEVICES", "1")
            self.assertEqual([1], app.selected_gpus)
            self.assertEqual("1", app.config.get("GPU_DEVICES"))

            app.switch_page("settings")
            app.handle_action(("settings_toggle_sm75_override",))
            app.handle_action(("modal_ok",))
            app.handle_action(("modal_ok",))
            self.assertEqual("1", app.config.get("FORCE_SM75_FEATURES"))
            app.gpus = [data.GpuInfo(0, "RTX 2080 Ti", compute_cap="7.5")]
            app.selected_gpus = [0]
            app._gpu_stats_checked_at = 0.0
            with app._gpu_stats_lock:
                app._gpu_stats_result = [data.GpuInfo(0, "RTX 2080 Ti", compute_cap="7.5")]
            app._poll_gpu_stats()
            self.assertEqual("0", app.config.get("FORCE_SM75_FEATURES"))
            self.assertEqual("sm75_native", app.current_arch_mode())
            self.assertEqual(
                "0",
                state_text_map(tmp_path / "logs" / "start-manager.state").get(
                    "FORCE_SM75_FEATURES"
                ),
            )
            app.close()

    def test_small_terminal_banner_switch_remains_visible_and_clickable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = self.make_app(tmp_path, "0:CMP 90HX:10240:256:cap=8.6", page="settings")
            for width, height in ((100, 24), (80, 18)):
                cv = app.build_canvas(width, height)
                self.assertTrue(
                    any(
                        hit.action == ("settings_toggle_sm75_override",)
                        for hit in cv.hits
                    ),
                    (width, height),
                )
                lines = "\n".join(app.snapshot_lines(width, height, "none"))
                self.assertIn("Use SM75 feature settings", lines)
            app.close()

    def test_multiline_state_and_preset_safety(self) -> None:
        payload = {
            "FORCE_SM75_FEATURES": "0",
            "SERVED_NAME": "alpha\nFORCE_SM75_FEATURES=1\nbeta",
            "VLLM_NOTE": "line1\rline2\tend",
        }
        text = data.dump_shell_state(
            payload, ["FORCE_SM75_FEATURES", "SERVED_NAME", "VLLM_NOTE"]
        )
        self.assertEqual(3, len([line for line in text.splitlines() if line.strip()]))
        parsed = data.parse_shell_state(text)
        self.assertEqual("0", parsed["FORCE_SM75_FEATURES"])
        self.assertEqual(payload["SERVED_NAME"], parsed["SERVED_NAME"])
        self.assertEqual(payload["VLLM_NOTE"], parsed["VLLM_NOTE"])
        with self.assertRaises(Exception):
            data.presets.normalize_values({"SERVED_NAME": "alpha\nbeta"})
        with self.assertRaises(Exception):
            data.presets.normalize_values({"GPU_CAPS_CACHE_KEY": "0"})
        self.assertIn("GPU_CAPS_CACHE_KEY", data.META_KEYS)
        self.assertIn("SELECTED_GPU_CAPS_VALUE", data.META_KEYS)
        for sep in ("\u0085", "\u2028", "\u2029"):
            served = f"alpha{sep}FORCE_SM75_FEATURES=1{sep}beta"
            quoted = data.shell_quote(served)
            self.assertTrue(quoted.startswith("$'"), repr(sep))
            self.assertNotIn(sep, quoted)
            uni_text = data.dump_shell_state(
                {"FORCE_SM75_FEATURES": "0", "SERVED_NAME": served},
                ["FORCE_SM75_FEATURES", "SERVED_NAME"],
            )
            self.assertEqual(2, len([line for line in uni_text.split("\n") if line.strip()]))
            parsed = data.parse_shell_state(uni_text)
            self.assertEqual("0", parsed["FORCE_SM75_FEATURES"])
            self.assertEqual(served, parsed["SERVED_NAME"])
            with self.assertRaises(Exception):
                data.presets.normalize_values({"SERVED_NAME": served})
        # Raw Unicode separators inside a quoted legacy state line also remain
        # one physical record and cannot inject a key.
        raw_state = (
            "FORCE_SM75_FEATURES=0\n"
            "SERVED_NAME='alpha\u2028FORCE_SM75_FEATURES=1\u2029beta'\n"
        )
        raw_parsed = data.parse_shell_state(raw_state)
        self.assertEqual("0", raw_parsed["FORCE_SM75_FEATURES"])
        self.assertEqual("alpha\u2028FORCE_SM75_FEATURES=1\u2029beta", raw_parsed["SERVED_NAME"])
        # Bash %q can emit UTF-8 bytes as octal escapes; decode them losslessly.
        self.assertEqual(
            "alpha\u2028beta",
            data.parse_shell_state("SERVED_NAME=$'alpha\\342\\200\\250beta'\n")["SERVED_NAME"],
        )

    def test_internal_keys_reserved_and_custom_gpu_devices_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = self.make_app(
                tmp_path,
                "0:CMP 90HX:10240:256:cap=8.6,1:CMP 90HX:10240:256:cap=8.6",
                page="topology",
            )
            self.assertEqual([0, 1], app.selected_gpus)
            parsed, error = app.parse_custom_overrides("GPU_CAPS_CACHE_KEY=0")
            self.assertIsNone(parsed)
            self.assertIn("GPU_CAPS_CACHE_KEY", error)
            parsed, error = app.parse_custom_overrides("SELECTED_GPU_CAPS_VALUE=7.5")
            self.assertIsNone(parsed)
            self.assertIn("SELECTED_GPU_CAPS_VALUE", error)
            app.apply_custom_overrides("GPU_DEVICES=1")
            self.assertEqual([1], app.selected_gpus)
            self.assertEqual("1", app.config.get("GPU_DEVICES"))
            app.close()

    def test_sanitizer_nulls_compilation_gating_and_field_parity(self) -> None:
        raw = json.dumps(
            {
                "keep": None,
                "list": [1, None, 2],
                "sm75_x": 1,
                "nested": {"null_ok": None, "qwen4_moe": {"top_k": 4}},
            }
        )
        cleaned = json.loads(data.sanitize_compat_additional_config(raw))
        self.assertEqual(
            {"keep": None, "list": [1, None, 2], "nested": {"null_ok": None}},
            cleaned,
        )
        self.assertTrue(
            data.option_disabled_for_arch(
                "COMPILATION_CONFIG_JSON",
                '{"use_breakable_cudagraph":true}',
                "mainline_compat",
            )
        )
        self.assertEqual(
            "",
            data.effective_value_for_arch(
                "COMPILATION_CONFIG_JSON",
                '{"use_breakable_cudagraph":true}',
                "mainline_compat",
            )[0],
        )
        # Escaped keys and ADDITIONAL_CONFIG_JSON must be sanitized too.
        for key in ("ADDITIONAL_CONFIG_JSON", "COMPILATION_CONFIG_JSON", "HF_OVERRIDES_JSON"):
            for raw_json in (
                '{"keep":1,"use_breakable_cudagraph":true}',
                '{"keep":1,"use_breakable_cudagr\\u0061ph":true}',
            ):
                value, changed = data.effective_value_for_arch(key, raw_json, "mainline_compat")
                self.assertTrue(changed, (key, raw_json))
                self.assertNotIn("use_breakable", value.lower())
                self.assertEqual({"keep": 1}, json.loads(value))
                self.assertTrue(data.option_disabled_for_arch(key, raw_json, "mainline_compat"))
        self.assertEqual(
            {"keep": 1},
            json.loads(
                data.sanitize_compat_additional_config(
                    '{"keep":1,"use_breakable_cudagraph":true}'
                )
            ),
        )
        for key in (
            "SPECULATIVE_DRAFT_SAMPLE_METHOD",
            "SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH",
            "SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION",
            "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC",
            "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB",
            "VLLM_USE_BREAKABLE_CUDAGRAPH",
        ):
            self.assertTrue(data.is_sm75_only_key(key), key)
            spec = data.FIELD_BY_KEY.get(key)
            if spec is not None:
                self.assertEqual("sm75", spec.arch_scope, key)

    def test_profile_guide_failure_close_and_overlap_clear_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "model"
            write_model(model_dir, model_type="qwen3_5")
            app = self.make_app(
                tmp_path, "0:CMP 90HX:10240:256:cap=8.6", page="profiles"
            )
            app.config.set("MODEL_DIR", str(model_dir))
            app.config.set("MODEL_FAMILY", "qwen4_moe")

            # Opening the guide is refused while a regular launch is running
            # or completed but not yet handled.
            app.launch_info.update(
                {"running": True, "done": False, "rc": None, "lines": [], "hidden": True}
            )
            app.open_profile_guide_modal()
            self.assertIsNone(app._profile_guide_session)
            self.assertFalse(app._profile_guide_transaction_active())
            app.launch_info.update({"running": False, "done": True, "rc": 1, "lines": []})
            app._launch_handled = False
            app.open_profile_guide_modal()
            self.assertIsNone(app._profile_guide_session)
            app.launch_info.update({"running": False, "done": False, "rc": None})
            app._launch_handled = True

            # A running regular launch blocks finishing the guide result.
            app.open_profile_guide_modal()
            self.assertIsNotNone(app._profile_guide_session)
            app.launch_info.update(
                {"running": True, "done": False, "rc": None, "lines": [], "hidden": True}
            )
            app._profile_guide_finish()
            self.assertIsNone(app._profile_guide_session)
            self.assertFalse(app._profile_guide_launching)
            self.assertFalse(app._profile_guide_transaction_active())
            self.assertEqual("launch", app.modal.get("kind"))
            app.launch_info.update({"running": False, "done": False, "rc": None})
            app.close_modal()

            # Terminal failure paths clear the session (both no-retry and
            # exhausted retry), so close_modal cannot leave the guard locked.
            for retry_enabled in (False, True):
                app.open_profile_guide_modal()
                session = app._profile_guide_session
                self.assertIsNotNone(session)
                session["retry_enabled"] = retry_enabled
                app._profile_guide_capture_rollback()
                app._profile_guide_launching = True
                app._launch_instance_id = app.active_instance_id
                app.launch_info.update(
                    {
                        "running": False,
                        "done": True,
                        "rc": 1,
                        "lines": [],
                        "cancelled": False,
                        "cancelling": False,
                    }
                )
                app._profile_guide_launch_done()
                self.assertIsNone(app._profile_guide_session)
                self.assertFalse(app._profile_guide_launching)
                self.assertFalse(app._profile_guide_transaction_active())
                self.assertEqual("launch", app.modal.get("kind"))
                app.close_modal()
                self.assertFalse(app._profile_guide_transaction_active())

            # Dismissing the guide modal or a guide-owned follow-up modal
            # releases the transaction; mismatched launch IDs never match.
            app.open_profile_guide_modal()
            app.modal = {"kind": "message", "title": "done", "lines": [], "buttons": []}
            app.close_modal()
            self.assertIsNone(app._profile_guide_session)
            self.assertFalse(app._profile_guide_transaction_active())
            app.open_profile_guide_modal()
            app._profile_guide_launching = True
            app._launch_instance_id = "some-other-instance"
            self.assertFalse(app._profile_guide_launch_matches())
            app._profile_guide_launching = False
            app._profile_guide_session = None
            app.modal = None
            # Reopening the guide works after cleanup.
            app.open_profile_guide_modal()
            self.assertIsNotNone(app._profile_guide_session)
            app.close_modal()

            # A regular launch completion also clears an idle guide session
            # (preemption path, e.g. auto_open_chat replacing the modal).
            app.open_profile_guide_modal()
            self.assertIsNotNone(app._profile_guide_session)
            app.launch_info.update({"running": False, "done": True, "rc": 1, "lines": []})
            app._launch_handled = False
            app._launch_instance_id = app.active_instance_id
            app._handle_launch_done()
            self.assertIsNone(app._profile_guide_session)
            self.assertFalse(app._profile_guide_transaction_active())
            app.close()

    def test_profile_guide_owner_blocks_switch_and_restores_owner_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "model"
            write_model(model_dir, model_type="qwen3_5")
            app = self.make_app(
                tmp_path, "0:CMP 90HX:10240:256:cap=8.6", page="profiles"
            )
            app.config.set("MODEL_DIR", str(model_dir))
            app.config.set("MODEL_FAMILY", "qwen4_moe")
            app.config.values.update(
                {"FORCE_SM75_FEATURES": "1", "KV_CACHE_DTYPE": "fp8"}
            )
            app.config.save_state()
            owner_id = app.active_instance_id
            owner_record = app.instances.get(owner_id)
            second = app.instances.create_from_snapshot(
                "Second",
                app.config.snapshot(),
                port="8001",
                gpu_devices="0",
            )
            second_before = state_text_map(second.state_file)
            app.open_profile_guide_modal()
            session = app._profile_guide_session
            self.assertIsNotNone(session)
            self.assertEqual(owner_id, session.get("owner_id"))
            self.assertFalse(app.switch_instance(second.id))
            self.assertEqual(owner_id, app.active_instance_id)
            self.assertTrue(app._profile_guide_transaction_active())

            app._profile_guide_capture_rollback()
            app.config.set("KV_CACHE_DTYPE", "auto")
            # Simulate a switch that somehow bypassed the UI guard.
            app.active_instance_id = second.id
            app.config = app.instances.config_for(second)
            app._profile_guide_restore_rollback()
            owner_after = state_text_map(owner_record.state_file)
            self.assertEqual("fp8", owner_after.get("KV_CACHE_DTYPE"))
            self.assertEqual("1", owner_after.get("FORCE_SM75_FEATURES"))
            self.assertEqual(second_before, state_text_map(second.state_file))
            app.close()

    def test_compat_profile_guide_kv_and_i18n_keys_exist(self) -> None:
        kv = data.profile_guide_kv_options("qwen35", "turboquant_k8v4", arch_mode="mainline_compat")
        self.assertTrue(all(value in {"fp8", "float16"} for value, _label in kv))
        self.assertEqual(("mtp",), data.profile_guide_spec_order("mainline_compat"))
        for lang in ("en", "zh"):
            for key in (
                "arch_force_confirm_body",
                "arch_banner_compat",
                "arch_banner_forced",
                "arch_banner_mixed",
                "arch_switch_label",
                "arch_value_inactive",
                "arch_value_inactive_fallback",
                "profile_compat_warning",
                "profile_guide_arch_compat_note",
            ):
                self.assertTrue(data.translate(lang, key), (lang, key))


if __name__ == "__main__":
    unittest.main()
