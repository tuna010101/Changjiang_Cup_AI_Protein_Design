#!/usr/bin/env python3
"""Unit tests for scripts/08_cluster_and_select_top20.py.

Synthetic sequences exercise the gates. The integration test reads the real
Protenix score table and the 122-sequence novelty database. It does not open
blind_42_ground_truth.csv.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
SCRIPT = ROOT / "scripts" / "08_cluster_and_select_top20.py"
REAL_SCORES = ROOT / "runs" / "blind_42" / "protenix_scores.csv"
NOVELTY_DIR = ROOT / "data" / "novelty_db"
GROUND_TRUTH = ROOT / "data" / "benchmark" / "blind_42_ground_truth.csv"

BASE = "AKEQLIEV" * 8
NEAR = "T" + BASE[1:]
FAR = "QKAEILEA" * 8
THIRD = "AEELKQAI" * 8
DECOY = ("decoy_w", "W" * 64)


def load_module():
    spec = importlib.util.spec_from_file_location("cluster_select_top20", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


MOD = load_module()


def row(design_id, sequence, score, route="mosaic_protenix", **extra):
    item = {
        "design_id": design_id,
        "sequence": sequence,
        "route": route,
        "composite_score": score,
    }
    item.update(extra)
    return item


def passing_geometry(**overrides):
    geom = {
        "protenix_min_glycan_ca_dist": 14.2,
        "protenix_n_glycan_clashes_8A": 0,
        "protenix_min_cterm_ca_dist": 32.0,
        "protenix_n_il7_epitope_contacts": 12,
    }
    geom.update(overrides)
    return geom


class SelectTop20Tests(unittest.TestCase):
    def setUp(self):
        self.cfg = MOD.SelectConfig()

    def reasons(self, sequence, known=None, **cfg_kw):
        cfg = MOD.SelectConfig(**cfg_kw)
        result = MOD.run_selection(
            [row("x", sequence, 0.5)],
            known if known is not None else [DECOY],
            cfg,
        )
        rejected = result["rejected"]
        if not rejected:
            return []
        return rejected[0]["reject_reasons"]

    def test_alignment_matches_check_novelty(self):
        for left, right in ((BASE, NEAR), (BASE, FAR), (BASE, THIRD), (FAR, THIRD)):
            got = MOD.alignment_stats(left, right)
            ref = MOD.global_alignment_stats(left, right)
            self.assertAlmostEqual(got[0], float(ref[0]), places=6)
            self.assertAlmostEqual(got[1], float(ref[1]), places=6)
        self.assertEqual(MOD.alignment_stats(BASE, BASE), (1.0, 1.0))

    def test_pi_matches_biopython_on_mixed_sequence(self):
        from Bio.SeqUtils.ProtParam import ProteinAnalysis

        self.assertAlmostEqual(
            MOD.isoelectric_point(BASE),
            ProteinAnalysis(BASE).isoelectric_point(),
            delta=0.02,
        )
        self.assertGreater(MOD.isoelectric_point("K" * 40), 9.0)
        self.assertLess(MOD.isoelectric_point("D" * 40), 4.0)

    def test_sequence_gates(self):
        self.assertIn("length", self.reasons("A" * 39))
        self.assertIn("length", self.reasons("A" * 101))
        self.assertIn("nonstandard_aa", self.reasons(BASE[:10] + "B" + BASE[11:]))
        self.assertIn("multi_chain", self.reasons(BASE[:20] + "/" + BASE[21:]))
        self.assertIn("his_tag", self.reasons(BASE[:-6] + "HHHHHH"))
        self.assertIn("fc_fusion", self.reasons(BASE[:-10] + "EPKSCDKTHT"))
        signal = "MKYLLPTAAAGLLLLAAQPAMA" + "AKEQLIEV" * 3
        self.assertIn("signal_peptide", self.reasons(signal))
        self.assertNotIn("signal_peptide", self.reasons("M" + "EK" * 20 + "AKEQLIEV"))
        self.assertIn("n_cys", self.reasons(BASE[:10] + "C" + BASE[11:]))
        self.assertIn("ng_ns_overload", self.reasons("NG" * 3 + BASE[6:]))
        self.assertIn("dg_overload", self.reasons("DG" * 2 + BASE[4:]))
        self.assertIn("pi_out_of_range", self.reasons("D" * 50))
        self.assertIn("gravy_out_of_range", self.reasons("I" * 50))
        self.assertEqual(self.reasons(BASE), [])

    def test_designed_helix_with_met_is_not_called_a_signal(self):
        seq = "MEKEREELRKKLEELVKETL" + "AKEQLIEV" * 4
        self.assertNotIn("signal_peptide", self.reasons(seq[:64]))

    def test_geometry_gate_is_worst_case_and_optional(self):
        good = row("good", BASE, 0.8, esmfold2_ipsae_max=0.7, **passing_geometry())
        bad_dist = row(
            "bad_dist",
            FAR,
            0.9,
            esmfold2_ipsae_max=0.7,
            **passing_geometry(protenix_min_glycan_ca_dist=14.0, esmfold2_min_glycan_ca_dist=9.4),
        )
        bad_clash = row(
            "bad_clash",
            THIRD,
            0.85,
            esmfold2_ipsae_max=0.7,
            **passing_geometry(protenix_n_glycan_clashes_8A=1),
        )
        bad_epi = row(
            "bad_epi",
            NEAR,
            0.84,
            esmfold2_ipsae_max=0.7,
            **passing_geometry(protenix_n_il7_epitope_contacts=5),
        )
        bad_ct = row(
            "bad_ct",
            "EALKQEAI" * 8,
            0.83,
            esmfold2_ipsae_max=0.7,
            **passing_geometry(protenix_min_cterm_ca_dist=18.0),
        )
        absent = row("absent", "QEAKLEAI" * 8, 0.5)
        result = MOD.run_selection([good, bad_dist, bad_clash, bad_epi, bad_ct, absent], [DECOY], self.cfg)
        selected = {item["design_id"] for item in result["selected"]}
        self.assertIn("good", selected)
        self.assertNotIn("bad_dist", selected)
        self.assertNotIn("bad_clash", selected)
        self.assertNotIn("bad_epi", selected)
        self.assertNotIn("bad_ct", selected)
        by_id = {item["design_id"]: item["reject_reasons"] for item in result["rejected"]}
        self.assertIn("glycan_distance", by_id["bad_dist"])
        self.assertIn("glycan_clash", by_id["bad_clash"])
        self.assertIn("epitope_contacts", by_id["bad_epi"])
        self.assertIn("cterm_distance", by_id["bad_ct"])
        # Once any row carries esmfold2_ipsae_max, rows that omit it cannot enter.
        self.assertIn("esmfold2_missing", by_id["absent"])
        solo = MOD.run_selection([absent], [DECOY], self.cfg)
        self.assertEqual([item["design_id"] for item in solo["selected"]], ["absent"])
        self.assertFalse(solo["gate_active"])

    def test_esmfold2_floor_and_missing_column(self):
        cfg = MOD.SelectConfig(min_esmfold2_ipsae=0.60)
        low = row("low", BASE, 0.9, esmfold2_ipsae_max=0.40, **passing_geometry())
        high = row("high", FAR, 0.5, esmfold2_ipsae_max=0.80, **passing_geometry())
        result = MOD.run_selection([low, high], [DECOY], cfg)
        self.assertEqual([item["design_id"] for item in result["selected"]], ["high"])
        self.assertTrue(result["gate_active"])
        self.assertTrue(result["audit"]["submission_ready"])
        self.assertIn("esmfold2_ipsae", result["rejected"][0]["reject_reasons"])

        preview = MOD.run_selection([row("only", BASE, 0.8, **passing_geometry())], [DECOY], cfg)
        self.assertEqual(len(preview["selected"]), 1)
        self.assertFalse(preview["gate_active"])
        self.assertTrue(preview["audit"]["preview_consistent"])
        self.assertFalse(preview["audit"]["submission_ready"])

    def test_pyrosetta_and_liability_change_rank(self):
        worse = row(
            "worse",
            BASE,
            0.50,
            esmfold2_ipsae_max=0.70,
            dG_separated=-10,
            sc_value=0.60,
            delta_unsatHbonds=4,
            **passing_geometry(),
        )
        better = row(
            "better",
            FAR,
            0.50,
            esmfold2_ipsae_max=0.70,
            dG_separated=-40,
            sc_value=0.60,
            delta_unsatHbonds=4,
            **passing_geometry(),
        )
        liable = row(
            "liable",
            THIRD,
            0.50,
            esmfold2_ipsae_max=0.70,
            dG_separated=-40,
            sc_value=0.60,
            delta_unsatHbonds=4,
            **passing_geometry(),
        )
        liable["sequence"] = "NG" + THIRD[2:]
        result = MOD.run_selection([worse, liable, better], [DECOY], self.cfg)
        order = [item["design_id"] for item in result["selected"]]
        self.assertEqual(order[0], "better")
        self.assertLess(
            result["selected"][order.index("liable")]["feat"]["rank_score"],
            result["selected"][0]["feat"]["rank_score"],
        )
        self.assertGreater(
            next(item for item in result["selected"] if item["design_id"] == "better")["feat"]["rank_score"],
            next(item for item in result["selected"] if item["design_id"] == "worse")["feat"]["rank_score"],
        )

    def test_post_unblind_defaults_and_calibrated_formula(self):
        cfg = MOD.SelectConfig()
        self.assertEqual(cfg.w_calibrated, 1.0)
        self.assertEqual(cfg.w_sc, 0.25)
        self.assertEqual(cfg.w_dg, 0.15)
        self.assertEqual(cfg.dg_scale, 60.0)
        self.assertEqual(cfg.w_liability, 0.015)
        self.assertEqual(cfg.w_gate, 0.0)
        self.assertEqual(cfg.w_unsat, 0.0)

        full = {
            "esmfold2_ipsae_max": 0.8077,
            "esmfold2_iptm": 0.9282,
            "mean_ipsae_all": 0.74,
        }
        expected = 0.40 * 0.8077 + 0.30 * 0.9282 + 0.30 * 0.74
        self.assertAlmostEqual(MOD.calibrated_neural_score(full), expected, places=6)
        # An RMSD-sized number is not a term. Passing it under another key must not move the score.
        tainted = dict(full)
        tainted["rmsd_esm_ptx"] = 25.615
        self.assertAlmostEqual(MOD.calibrated_neural_score(tainted), expected, places=6)
        partial = {"esmfold2_ipsae_max": 0.80, "mean_ipsae_all": 0.60}
        renorm = (0.40 * 0.80 + 0.30 * 0.60) / 0.70
        self.assertAlmostEqual(MOD.calibrated_neural_score(partial), renorm, places=6)
        self.assertIsNone(MOD.calibrated_neural_score({}))

        spec = importlib.util.spec_from_file_location(
            "score_candidates_04", ROOT / "scripts" / "04_score_candidates.py"
        )
        score04 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(score04)
        self.assertAlmostEqual(score04.calibrated_neural_score(full), expected, places=6)
        self.assertAlmostEqual(score04.calibrated_neural_score(partial), renorm, places=6)
        self.assertEqual(score04.RMSD_EXTREME_WARNING_A, 8.0)

    def test_calibrated_core_beats_rmsd_penalized_consensus(self):
        # design_68 pattern: consensus was crushed to ~0.065 by mean RMSD, while
        # ESMFold2 ipTM/ipSAE and the three-model mean stay high.
        crushed = row(
            "crushed",
            BASE,
            0.90,
            consensus_score=0.0647,
            esmfold2_ipsae_max=0.8077,
            esmfold2_iptm=0.9282,
            mean_ipsae_all=0.74,
            pyr_sc_value=0.635261744260788,
            pyr_dG_separated=-47.50928648039803,
            **passing_geometry(),
        )
        decoy = row(
            "decoy_consensus",
            FAR,
            0.20,
            consensus_score=0.95,
            esmfold2_ipsae_max=0.40,
            esmfold2_iptm=0.50,
            mean_ipsae_all=0.45,
            **passing_geometry(),
        )
        result = MOD.run_selection([decoy, crushed], [DECOY], MOD.SelectConfig())
        self.assertEqual([item["design_id"] for item in result["selected"]], ["crushed", "decoy_consensus"])
        feat = result["selected"][0]["feat"]
        self.assertEqual(feat["rank_core_source"], "calibrated_from_components")
        self.assertEqual(feat["consensus_source"], "consensus_score")
        self.assertAlmostEqual(feat["consensus"], 0.0647, places=6)
        neural = 0.40 * 0.8077 + 0.30 * 0.9282 + 0.30 * 0.74
        sc_term = 0.25 * 0.635261744260788
        dg_term = 0.15 * min(1.5, max(0.0, 47.50928648039803 / 60.0))
        self.assertAlmostEqual(feat["rank_score"], neural + sc_term + dg_term, places=6)
        bare = result["selected"][1]["feat"]
        bare_neural = 0.40 * 0.40 + 0.30 * 0.50 + 0.30 * 0.45
        self.assertAlmostEqual(bare["rank_score"], bare_neural, places=6)
        self.assertIsNone(bare["dG"])
        self.assertIsNone(bare["sc"])

    def test_explicit_calibrated_column_and_liability_weight(self):
        stored = row(
            "stored",
            BASE,
            0.10,
            calibrated_score=0.55,
            consensus_score=0.99,
            esmfold2_ipsae_max=0.10,
            esmfold2_iptm=0.10,
            mean_ipsae_all=0.10,
            **passing_geometry(),
        )
        result = MOD.run_selection([stored], [DECOY], self.cfg)
        feat = result["selected"][0]["feat"]
        self.assertEqual(feat["rank_core_source"], "calibrated_score")
        self.assertAlmostEqual(feat["rank_core"], 0.55, places=6)
        self.assertAlmostEqual(feat["rank_score"], 0.55, places=6)

        clean = row("clean", BASE, 0.5, calibrated_score=0.80, **passing_geometry())
        dirty = row("dirty", FAR, 0.5, calibrated_score=0.80, **passing_geometry())
        dirty["sequence"] = "NG" + FAR[2:]
        ranked = MOD.run_selection([dirty, clean], [DECOY], self.cfg)
        by_id = {item["design_id"]: item["feat"]["rank_score"] for item in ranked["selected"]}
        self.assertAlmostEqual(by_id["clean"] - by_id["dirty"], 0.015, places=6)

    def test_consensus_aliases(self):
        named = row("named", BASE, 0.2, consensus_score=0.91, esmfold2_ipsae_max=0.7)
        composite = row("composite", FAR, 0.4, esmfold2_ipsae_max=0.7)
        computed = {
            "design_id": "computed",
            "sequence": THIRD,
            "route": "pxdesign",
            "esmfold2_ipsae_max": 0.80,
            "esmfold2_iptm": 0.70,
            "protenix_ipsae_max": 0.60,
            "protenix_iptm": 0.50,
        }
        result = MOD.run_selection([named, composite, computed], [DECOY], self.cfg)
        by_id = {item["design_id"]: item["feat"] for item in result["selected"]}
        self.assertEqual(by_id["named"]["consensus_source"], "consensus_score")
        self.assertEqual(by_id["composite"]["consensus_source"], "composite_score")
        self.assertEqual(by_id["computed"]["consensus_source"], "computed_ipsae_iptm")
        self.assertAlmostEqual(by_id["computed"]["consensus"], 0.65 * 0.70 + 0.35 * 0.60, places=6)

    def test_greedy_cluster_keeps_diverse_sequences(self):
        pool = [
            row("best", BASE, 0.90),
            row("near", NEAR, 0.80),
            row("far", FAR, 0.70),
        ]
        result = MOD.run_selection(pool, [DECOY], MOD.SelectConfig(cluster_id=0.50, max_per_cluster=1))
        self.assertEqual([item["design_id"] for item in result["selected"]], ["best", "far"])
        self.assertEqual(result["audit"]["rejection_reason_counts"]["cluster_redundancy"], 1)

        both = MOD.run_selection(pool, [DECOY], MOD.SelectConfig(cluster_id=0.50, max_per_cluster=2))
        self.assertEqual([item["design_id"] for item in both["selected"]], ["best", "near", "far"])

    def test_route_quota_reserves_each_route(self):
        def variant(index, letter):
            seq = list(BASE)
            if seq[index] == letter:
                letter = "F" if letter != "F" else "Y"
            seq[index] = letter
            return "".join(seq)

        pool = [
            row("A1", variant(0, "T"), 0.95, route="mosaic_protenix"),
            row("A2", variant(1, "F"), 0.90, route="mosaic_protenix"),
            row("A3", variant(2, "Y"), 0.40, route="mosaic_protenix"),
            row("B1", variant(3, "P"), 0.35, route="mosaic_boltz2"),
            row("C1", variant(4, "Q"), 0.30, route="pxdesign"),
        ]
        cfg = MOD.SelectConfig(top_n=4, cluster_id=0.99, min_per_route=1)
        result = MOD.run_selection(pool, [DECOY], cfg)
        ids = [item["design_id"] for item in result["selected"]]
        self.assertEqual(ids, ["A1", "A2", "B1", "C1"])
        self.assertEqual(result["audit"]["route_distribution"]["selected"]["mosaic_boltz2"], 1)
        self.assertEqual(result["audit"]["route_distribution"]["selected"]["pxdesign"], 1)
        self.assertTrue(all(result["audit"]["route_quota"]["met"].values()))

    def test_cap_is_20_unique_sequences(self):
        letters = "TFYPQLIV"
        pool = []
        for index in range(25):
            seq = list(BASE)
            letter = letters[index % len(letters)]
            pos = index
            if seq[pos] == letter:
                letter = "F" if seq[pos] != "F" else "Y"
            seq[pos] = letter
            pool.append(row(f"d{index:02d}", "".join(seq), 1.0 - index * 0.01, route="bindcraft_core"))
        cfg = MOD.SelectConfig(top_n=20, cluster_id=0.99)
        result = MOD.run_selection(pool, [DECOY], cfg)
        self.assertEqual(len(result["selected"]), 20)
        self.assertEqual(len({item["sequence"] for item in result["selected"]}), 20)
        self.assertEqual(result["selected"][0]["design_id"], "d00")
        self.assertEqual(result["selected"][-1]["design_id"], "d19")
        with self.assertRaises(ValueError):
            MOD.run_selection(pool, [DECOY], MOD.SelectConfig(top_n=21))

    def test_novelty_safety_and_official_margin(self):
        known = [("public_base", BASE), DECOY]
        copied = self.reasons(BASE, known=known)
        self.assertIn("novelty_safety", copied)
        self.assertIn("novelty_official", copied)
        near = self.reasons(NEAR, known=known)
        self.assertIn("novelty_safety", near)
        result = MOD.run_selection([row("far", FAR, 0.8, esmfold2_ipsae_max=0.66)], known, self.cfg)
        self.assertEqual(len(result["selected"]), 1)
        feat = result["selected"][0]["feat"]
        self.assertLessEqual(feat["max_known_identity"], 0.60)
        self.assertGreater(feat["official_margin"], 0.0)
        rule = {item["id"]: item for item in result["audit"]["rules"]}
        self.assertTrue(rule["novelty_safety"]["pass"])
        self.assertTrue(rule["novelty_official_margin"]["pass"])

    def test_duplicate_sequences_collapse(self):
        pool = [
            row("keep", BASE, 0.8),
            row("drop", BASE, 0.2),
        ]
        result = MOD.run_selection(pool, [DECOY], self.cfg)
        self.assertEqual([item["design_id"] for item in result["selected"]], ["keep"])
        self.assertEqual(result["audit"]["funnel"]["n_sequence_dedup_dropped"], 1)

    def test_real_novelty_db_has_122_records(self):
        known = MOD.load_novelty_db(NOVELTY_DIR)
        self.assertEqual(len(known), 122)
        self.assertTrue(all(seq and set(seq) <= set("ACDEFGHIKLMNPQRSTVWY") for _id, seq in known))

    def test_refuses_ground_truth_path_without_reading_it(self):
        before = GROUND_TRUTH.stat().st_mtime_ns
        with self.assertRaises(SystemExit):
            MOD.assert_safe_input_path(GROUND_TRUTH)
        with self.assertRaises(SystemExit):
            MOD.load_candidate_table([Path("/tmp/blind_42_ground_truth.csv")], self.cfg)
        self.assertEqual(GROUND_TRUTH.stat().st_mtime_ns, before)

    def test_merge_model_columns_across_csvs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            left = folder / "mosaic_protenix.csv"
            right = folder / "mosaic_boltz2.csv"
            with left.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "design_id", "sequence", "route", "composite_score", "protenix_ipsae_max",
                ])
                writer.writeheader()
                writer.writerow({
                    "design_id": "m1",
                    "sequence": BASE,
                    "route": "mosaic_protenix",
                    "composite_score": "0.80",
                    "protenix_ipsae_max": "0.77",
                })
            with right.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "design_id", "sequence", "route", "esmfold2_ipsae_max", "esmfold2_iptm", "boltz2_ipsae_max",
                ])
                writer.writeheader()
                writer.writerow({
                    "design_id": "m1",
                    "sequence": BASE,
                    "route": "mosaic_protenix",
                    "esmfold2_ipsae_max": "0.71",
                    "esmfold2_iptm": "0.80",
                    "boltz2_ipsae_max": "0.66",
                })
            rows, report = MOD.load_candidate_table([left, right], self.cfg)
            self.assertEqual(report["n_after_dedup"], 1)
            self.assertEqual(rows[0]["protenix_ipsae_max"], "0.77")
            self.assertEqual(rows[0]["esmfold2_ipsae_max"], "0.71")
            self.assertEqual(rows[0]["boltz2_ipsae_max"], "0.66")
            result = MOD.run_selection(rows, [DECOY], self.cfg, report)
            self.assertEqual(result["selected"][0]["design_id"], "m1")
            self.assertTrue(result["audit"]["submission_ready"])

    def test_cli_dry_run_on_real_protenix_table(self):
        before = GROUND_TRUTH.stat().st_mtime_ns
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--scores",
                    str(REAL_SCORES),
                    "--out_dir",
                    tmp,
                    "--dry_run",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertIn("DRY RUN", proc.stdout)
            audit = json.loads((Path(tmp) / "audit_report.json").read_text())
            self.assertEqual(audit["funnel"]["n_input_rows"], 42)
            self.assertEqual(audit["novelty_db"]["n_records"], 122)
            self.assertTrue(audit["novelty_db"]["count_matches_expected"])
            self.assertLessEqual(audit["funnel"]["n_selected"], 20)
            self.assertFalse(audit["weights"]["esmfold2_gate_active"])
            self.assertEqual(
                audit["score_distributions"]["input"]["protenix_ipsae_max"]["status"],
                "ok",
            )
            self.assertEqual(
                audit["score_distributions"]["input"]["esmfold2_ipsae_max"]["status"],
                "column_absent",
            )
            self.assertEqual(
                audit["score_distributions"]["input"]["boltz2_ipsae_max"]["status"],
                "column_absent",
            )
            self.assertIn("min_glycan_ca_dist_worst", audit["glycan_epitope_distributions"]["input"])
            self.assertGreater(audit["glycan_epitope_distributions"]["input"]["min_glycan_ca_dist_worst"]["n"], 0)
            for name in (
                "submission_top20.csv",
                "top20_detailed.csv",
                "submission_top20.fasta",
                "audit_report.md",
                "audit_report.json",
                "rejected.csv",
            ):
                self.assertTrue((Path(tmp) / name).is_file(), name)
            with (Path(tmp) / "submission_top20.csv").open() as handle:
                header = handle.readline().strip()
            self.assertEqual(header, "design_id,sequence")
            selected_ids = [item["design_id"] for item in audit["selected"]]
            self.assertEqual(len(selected_ids), len(set(selected_ids)))
            self.assertNotIn("ground_truth", proc.stdout + proc.stderr)
        self.assertEqual(GROUND_TRUTH.stat().st_mtime_ns, before)

    def test_cli_full_model_and_single_model_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            novelty = folder / "novelty"
            novelty.mkdir()
            (novelty / "decoy.fasta").write_text(">decoy_w\n" + "W" * 64 + "\n")
            single = folder / "single.csv"
            full = folder / "full.csv"
            fields_single = [
                "design_id", "sequence", "route", "composite_score",
                "protenix_ipsae_max", "protenix_iptm",
                "protenix_min_glycan_ca_dist", "protenix_n_glycan_clashes_8A",
                "protenix_min_cterm_ca_dist", "protenix_n_il7_epitope_contacts",
            ]
            with single.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields_single)
                writer.writeheader()
                writer.writerow({
                    "design_id": "s1",
                    "sequence": BASE,
                    "route": "mosaic_protenix",
                    "composite_score": "0.81",
                    "protenix_ipsae_max": "0.74",
                    "protenix_iptm": "0.88",
                    "protenix_min_glycan_ca_dist": "14.2",
                    "protenix_n_glycan_clashes_8A": "0",
                    "protenix_min_cterm_ca_dist": "33.0",
                    "protenix_n_il7_epitope_contacts": "11",
                })
            fields_full = fields_single + [
                "esmfold2_ipsae_max", "esmfold2_iptm", "boltz2_ipsae_max", "boltz2_iptm",
                "rmsd_esm_ptx", "rmsd_esm_btz", "rmsd_ptx_btz",
                "dG_separated", "sc_value", "delta_unsatHbonds", "consensus_score",
            ]
            with full.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields_full)
                writer.writeheader()
                writer.writerow({
                    "design_id": "f1",
                    "sequence": FAR,
                    "route": "pxdesign",
                    "composite_score": "0.70",
                    "consensus_score": "0.83",
                    "protenix_ipsae_max": "0.72",
                    "protenix_iptm": "0.86",
                    "esmfold2_ipsae_max": "0.69",
                    "esmfold2_iptm": "0.84",
                    "boltz2_ipsae_max": "0.64",
                    "boltz2_iptm": "0.80",
                    "rmsd_esm_ptx": "1.8",
                    "rmsd_esm_btz": "2.1",
                    "rmsd_ptx_btz": "1.5",
                    "dG_separated": "-28.4",
                    "sc_value": "0.67",
                    "delta_unsatHbonds": "2",
                    "protenix_min_glycan_ca_dist": "15.0",
                    "protenix_n_glycan_clashes_8A": "0",
                    "protenix_min_cterm_ca_dist": "31.0",
                    "protenix_n_il7_epitope_contacts": "10",
                })
            out_single = folder / "out_single"
            out_full = folder / "out_full"
            common = [
                sys.executable, str(SCRIPT),
                "--novelty_dir", str(novelty),
                "--expected_novelty_n", "1",
                "--dry_run",
            ]
            proc_single = subprocess.run(
                common + ["--scores", str(single), "--out_dir", str(out_single)],
                check=False, capture_output=True, text=True,
            )
            proc_full = subprocess.run(
                common + ["--scores", str(full), "--out_dir", str(out_full), "--cluster_id", "0.55"],
                check=False, capture_output=True, text=True,
            )
            self.assertEqual(proc_single.returncode, 0, proc_single.stderr)
            self.assertEqual(proc_full.returncode, 0, proc_full.stderr)
            audit_single = json.loads((out_single / "audit_report.json").read_text())
            audit_full = json.loads((out_full / "audit_report.json").read_text())
            self.assertEqual(audit_single["funnel"]["n_selected"], 1)
            self.assertFalse(audit_single["submission_ready"])
            self.assertEqual(audit_full["funnel"]["n_selected"], 1)
            self.assertTrue(audit_full["submission_ready"])
            self.assertEqual(audit_full["selected"][0]["dG_separated"], -28.4)
            self.assertEqual(audit_full["rmsd_distributions"]["selected"]["rmsd_esm_ptx"]["status"], "ok")
            fasta = (out_full / "submission_top20.fasta").read_text()
            self.assertIn(">f1", fasta)
            self.assertIn(FAR[:20], fasta.replace("\n", ""))


if __name__ == "__main__":
    unittest.main(verbosity=2)
