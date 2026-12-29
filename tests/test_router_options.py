"""Keep the hybrid selector independent of Slime's sampling and training commands."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import shlex
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from diyrl.prepare_assets import MODELS
from diyrl.profiles import QWEN3, QWEN35_4B
from diyrl.train import arguments, proxy_command, trainer_command
from recipes.alfworld import main as recipe


RECIPES = Path(__file__).resolve().parents[1] / "recipes"


class RouterOptionsTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.token = self.root / "token"
        self.token.write_text("unused-test-value")
        for model in (QWEN3, QWEN35_4B):
            for suffix in ("", "_torch_dist"):
                name = MODELS[model].repo.split("/")[-1] + suffix
                (self.root / "models" / name).mkdir(parents=True)
        (self.root / "alfworld/alfworld_data").mkdir(parents=True)
        (self.root / "alfworld/train.jsonl").touch()

    def render(self, *flags, model=QWEN35_4B, layout="two-sparks-mac.toml"):
        inventory = self.root / layout
        inventory.write_text((RECIPES / layout).read_text().replace("/run/secrets/diyrl-generation", str(self.token)))
        with redirect_stdout(StringIO()) as output:
            recipe([str(inventory), "--model", model, "--assets", str(self.root),
                    "--output", str(self.root / "new"), *flags])
        return shlex.split(output.getvalue())[2:]

    def parse(self, cmd):
        with patch.object(sys, "argv", cmd):
            args = arguments()
        # Real timeouts are populated by the live worker-capacity check.
        args.generation_request_timeout = args.generation_activation_timeout = args.trajectory_timeout = 1200
        return args

    def test_smg_is_opt_in_for_one_or_two_sparks_with_or_without_a_mac(self):
        for stem in ("one-spark", "two-sparks"):
            for suffix in (".toml", "-mac.toml"):
                layout = stem + suffix
                with self.subTest(layout=layout):
                    local = self.parse(self.render(layout=layout))
                    old = proxy_command(local)
                    self.assertNotIn("--hybrid-router", old)
                    self.assertNotIn("--router-port", old)
                    self.assertNotIn("--release-after-turn", old)
                    args = self.parse(self.render("--hybrid-router", "smg", layout=layout))
                    self.assertEqual(trainer_command(args), trainer_command(local))
                    proxy = proxy_command(args)
                    self.assertIn("--release-after-turn", proxy)
                    self.assertTrue(args.release_after_turn)
                    for key, value in (("--hybrid-router", "smg"), ("--router-port", "30000"),
                                       ("--router-cache-threshold", "0.75"),
                                       ("--router-balance-abs-threshold", "8"),
                                       ("--router-balance-rel-threshold", "1.25")):
                        self.assertEqual(proxy.count(key), 1)
                        self.assertEqual(proxy[proxy.index(key) + 1], value)
                    self.assertNotIn(self.token.read_text(), shlex.join(proxy))

    def test_override_thresholds_and_port_leave_the_learner_unchanged(self):
        cmd = self.render("--hybrid-router", "smg", "--router-port", "29010",
                          "--router-cache-threshold", "0", "--router-balance-abs-threshold", "0",
                          "--router-balance-rel-threshold", "1", "--rollout-mode", "sync")
        args = self.parse(cmd)
        proxy = proxy_command(args)
        self.assertEqual((args.router_cache_threshold, args.router_balance_abs_threshold,
                          args.router_balance_rel_threshold), (0., 0, 1.))
        self.assertEqual(proxy[proxy.index("--router-port") + 1], "29010")
        self.assertEqual(trainer_command(args), trainer_command(
            self.parse(self.render("--router-port", "29010", "--rollout-mode", "sync"))))

    def test_explicit_release_only_and_unsupported_placements(self):
        local = self.parse(self.render("--release-after-turn", model=QWEN3))
        self.assertEqual(local.hybrid_router, "local")
        self.assertIn("--release-after-turn", proxy_command(local))
        for model, flags in ((QWEN3, ["--hybrid-router", "smg"]),
                             (QWEN35_4B, ["--generation", "mac", "--hybrid-router", "smg"]),
                             (QWEN35_4B, ["--generation", "mac", "--release-after-turn"]),
                             (QWEN35_4B, ["--router-cache-threshold", "0.75"])):
            with self.subTest(model=model, flags=flags), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.render(*flags, model=model)

    def test_trainer_rejects_invalid_thresholds_and_ports(self):
        base = self.render()
        for flag, values in (
            ("--router-cache-threshold", ("nan", "inf", "-0.1", "1.01")),
            ("--router-balance-abs-threshold", ("-1", "1.5", str(2**64))),
            ("--router-balance-rel-threshold", ("nan", "inf", "0.99", "1e99")),
            ("--router-port", ("0", "65536", "18080")),
        ):
            for value in values:
                with self.subTest(flag=flag, value=value), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    self.parse([*base, "--hybrid-router", "smg", flag, value])

    def test_joint_admission_is_explicit_and_independent_of_the_selector(self):
        from diyrl.train import worker_environment

        for nodes in ("one-spark", "two-sparks"):
            for selector in ("local", "smg"):
                flags = ["--hybrid-router", selector]
                base = self.parse(self.render(*flags, layout=nodes+"-mac.toml"))
                joint = self.parse(self.render(*flags, "--generation-admission", "joint", layout=nodes+"-mac.toml"))
                self.assertEqual(trainer_command(base), trainer_command(joint))
                self.assertNotIn("--generation-admission", proxy_command(base))
                proxy = proxy_command(joint)
                self.assertEqual(proxy[proxy.index("--generation-admission")+1], "joint")
                joint.mac_generation_slots, joint.mac_worker_id = 16, "test-studio"
                env = worker_environment(joint)
                self.assertEqual(env["DIYRL_GENERATION_ADMISSION"], "joint")
                self.assertEqual(env["DIYRL_SMG_MAC_ADDRESSES"], "1" if selector == "smg" else "0")
        for flags in (["--rollout-mode", "sync"], ["--generation", "mac"], ["--generation", "spark"]):
            with self.subTest(flags=flags), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.render(*flags, "--generation-admission", "joint")

    def test_mac_address_count_is_independent_of_admission_and_learner(self):
        for admission in ("immediate", "joint"):
            base = self.parse(self.render("--hybrid-router", "smg", "--generation-admission", admission))
            expanded = self.parse(self.render("--hybrid-router", "smg", "--smg-mac-addresses", "4",
                                              "--generation-admission", admission))
            proxy = proxy_command(expanded)
            self.assertEqual(proxy[proxy.index("--smg-mac-addresses")+1], "4")
            self.assertEqual(trainer_command(base), trainer_command(expanded))
        for flags in ([], ["--hybrid-router", "smg", "--generation", "spark"]):
            with self.subTest(flags=flags), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.render(*flags, "--smg-mac-addresses", "2")
