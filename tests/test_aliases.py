"""Historical names: a campaign renames a suite and an engine without rewriting its recordings.

The fixture campaign is copied and renamed the way a real campaign would rename itself: the suite
`fixture-kernels` becomes `fixture-core` and the engine `algo-lane` becomes `algo-line`, with
`aliases:` in the descriptor. The recorded runs stay where and as they were recorded. Every reader
that looks a name up must still find the declaration and the provider, and every reader that
aggregates must put the old runs under the new names.
"""
import contextlib
import hashlib
import io
import pathlib
import shutil
import subprocess
import sys
import unittest
from unittest import mock

import yaml

TOOLKIT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLKIT))
sys.path.insert(0, str(TOOLKIT / "tests"))

from campaign_toolkit import (  # noqa: E402
    campaign, candidate, declarations, descriptor, gen_index, publish_report, record_run, report_run,
    site, trend, validate_run,
)
import test_toolkit  # noqa: E402

RUN_A_REL = test_toolkit.RUN_A_REL


class AliasedCampaignTest(unittest.TestCase):
    # The fixture's own setUp (a copied campaign, a checkout its commits resolve in); its tests are
    # not inherited, because they assert the names this test renames.
    tearDown = test_toolkit.FixtureCampaignTest.tearDown

    def setUp(self):
        test_toolkit.FixtureCampaignTest.setUp(self)
        # Publish run A under the original names first, as the campaign did before its rename.
        run_a = self.root / RUN_A_REL
        self.assertEqual(report_run.main(["--run-dir", str(run_a)], root=self.root), 0)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(publish_report.main([str(run_a)], root=self.root), 0)
        self.report_before = (run_a / "report.md").read_bytes()
        self.rename()

    def rename(self):
        suites = self.root / "benchmarks/suites"
        old = suites / "fixture-kernels.yaml"
        self.old_suite = old.read_text()
        self.old_descriptor = (self.root / "benchmarks/campaign.yaml").read_text()
        text = old.read_text().replace("algo-lane", "algo-line")
        data = yaml.safe_load(text)
        assert data["id"] == "fixture-kernels"
        text = text.replace("id: fixture-kernels", "id: fixture-core", 1)
        (suites / "fixture-core.yaml").write_text(text)
        old.unlink()
        path = self.root / "benchmarks/campaign.yaml"
        desc = yaml.safe_load(path.read_text())
        desc["engines"] = {("algo-line" if k == "algo-lane" else k): v for k, v in desc["engines"].items()}
        desc["aliases"] = {"suites": {"fixture-kernels": "fixture-core"}, "engines": {"algo-lane": "algo-line"}}
        if "trend" in desc:
            del desc["trend"]
        path.write_text(yaml.safe_dump(desc, sort_keys=False))
        descriptor.set_root(self.root)

    def test_declarations_accept_the_aliases(self):
        self.assertEqual(declarations.check(self.root, out=io.StringIO()), [])

    def test_an_alias_to_nothing_is_refused(self):
        path = self.root / "benchmarks/campaign.yaml"
        desc = yaml.safe_load(path.read_text())
        desc["aliases"]["suites"]["gone"] = "no-such-suite"
        desc["aliases"]["engines"]["algo-pool"] = "algo-line"
        path.write_text(yaml.safe_dump(desc, sort_keys=False))
        problems = declarations.check(self.root, out=io.StringIO())
        self.assertTrue(any("no-such-suite" in p for p in problems), problems)
        self.assertTrue(any("'algo-pool' is both" in p for p in problems), problems)

    def test_a_suite_still_listing_the_historical_engine_is_accepted(self):
        suite = self.root / "benchmarks/suites/fixture-core.yaml"
        data = yaml.safe_load(suite.read_text())
        data["runs"][0]["engines"] = ["algo-lane" if e == "algo-line" else e for e in data["runs"][0]["engines"]]
        suite.write_text(yaml.safe_dump(data, sort_keys=False))
        self.assertEqual(declarations.check(self.root, out=io.StringIO()), [])

    def test_a_chart_series_naming_the_historical_engine_draws(self):
        from campaign_toolkit import throughput
        # `load_run` keys cells by the current engine name; a series config written under the
        # historical name must draw that line, not an empty one.
        cells = {(1, "mul", 64, "", "algo-line"): {"run0": 1.0, "run1": 1.1}}
        line = throughput.points(cells, 1, "mul", "algo-line", 2.0)
        self.assertEqual(len(line), 1)
        self.assertEqual(throughput.points(cells, 1, "mul", "algo-lane", 2.0), line)

    def test_the_recorder_covers_a_suite_still_listing_the_historical_engine(self):
        suite = yaml.safe_load((self.root / "benchmarks/suites/fixture-core.yaml").read_text())
        suite["runs"][0]["engines"] = ["algo-lane" if e == "algo-line" else e for e in suite["runs"][0]["engines"]]
        recorded = ["algo-line" if e == "algo-lane" else e for e in campaign.engines_for_vendor(suite, "openblas")]
        self.assertIn("algo-line", recorded)
        self.assertTrue(record_run.covers_declared_engines(recorded, suite, "openblas"))
        self.assertFalse(record_run.covers_declared_engines(recorded[:-1], suite, "openblas"))

    def test_record_run_preserves_all_arm_engines_when_one_is_aliased(self):
        suite_path = self.root / "benchmarks/suites/fixture-core.yaml"
        suite = yaml.safe_load(suite_path.read_text())
        suite["runs"][0]["engines"] = ["algo-lane", "algo-pool", "blas-openblas"]
        suite_path.write_text(yaml.safe_dump(suite, sort_keys=False))

        original = campaign.load(self.root / RUN_A_REL / "run.yaml")
        source_csv = self.root / RUN_A_REL / original["result_files"][0]
        pin = {"FIXTURE_REV": original["library"]["commit"], "FIXTURE_DIRTY": "false",
               "FIXTURE_DIR": str(self.checkout), "BUILD_FEATURES": "", "BIN_DIR": str(self.root)}
        seen_rows = []

        def child(module, args, **kwargs):
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

        def process(args, **kwargs):
            if "--rows" in args:
                subcmd = "verify" if "verify" in args else ("run" if "run" in args else "other")
                seen_rows.append((subcmd, args[args.index("--rows") + 1].split(",")))
            if "--csv" in args:
                pathlib.Path(args[args.index("--csv") + 1]).write_text(
                    source_csv.read_text().replace("algo-lane", "algo-line")
                )
            elif "campaign_toolkit.report_run" in args:
                directory = pathlib.Path(args[args.index("--run-dir") + 1])
                (directory / "report.md").write_text("aliased probe\n")
            return subprocess.CompletedProcess(args, 0, stdout="all comparisons within tolerance", stderr="")

        with contextlib.ExitStack() as stack:
            for patch in test_toolkit.FixtureCampaignTest._record_patches(self, original, pin):
                stack.enter_context(patch)
            stack.enter_context(mock.patch.object(record_run.subprocess, "run", side_effect=process))
            stack.enter_context(mock.patch.object(descriptor, "run_module", side_effect=child))
            with contextlib.redirect_stderr(io.StringIO()):
                code = record_run.main(
                    ["fixture-cpu", "fixture-core", "--threads", "1", "--label", "aliased",
                     "--allow-local-commits", "--no-publish"],
                    root=self.root,
                )
        self.assertEqual(code, 0)
        want = ["algo-line", "algo-pool", "blas-openblas"]
        self.assertTrue(any(cmd == "verify" for cmd, _ in seen_rows), seen_rows)
        self.assertTrue(any(cmd == "run" for cmd, _ in seen_rows), seen_rows)
        for cmd, rows in seen_rows:
            self.assertEqual(rows, want, f"{cmd} invocation got {rows}, expected {want}")
        runs = sorted((self.root / "data/results/fixture-cpu/fixture-core").glob("*-aliased"))
        self.assertEqual(len(runs), 1)
        manifest = campaign.load(runs[0] / "run.yaml")
        self.assertEqual(manifest["run_spec"]["engines"], want)
        self.assertTrue(manifest["run_spec"]["covers_declared_suite"])
        self.assertEqual(validate_run.validate(runs[0] / "run.yaml"), [])

    def test_trend_points_written_under_old_names_are_selected_and_drawn(self):
        points = [dict(suite="fixture-kernels", case_key="c", engine="algo-lane", threads=1)]
        entry = dict(suite="fixture-core", case="c", engines=["algo-line"], threads=[1])
        self.assertEqual(trend.select(points, entry), points)
        # and drawn: render indexes the series by the entry's (current) engine names
        run = (self.root / RUN_A_REL).resolve()
        old = [dict(p, suite="fixture-kernels", engine="algo-lane") for p in trend.points_from_run(run)]
        entry = dict(suite="fixture-core", case=old[0]["case_key"], engines=["algo-line"],
                     threads=[old[0]["threads"]])
        svg, data = trend.render(entry, old)[:2]
        self.assertIn("algo-line", svg)

    def test_a_baseline_under_old_engine_names_pairs_with_a_candidate_under_new_ones(self):
        import test_candidate
        old = test_candidate.make_run(self.root / "probe", "old")
        new = test_candidate.make_run(self.root / "probe", "new")
        for path in new.glob("*.csv"):
            test_candidate.rewrite(path, lambda rows: [
                {**r, "row": "algo-line" if r["row"] == "faer-fork" else r["row"]} for r in rows])
            test_candidate.rewrite(old / path.name, lambda rows: [
                {**r, "row": "algo-lane" if r["row"] == "faer-fork" else r["row"]} for r in rows])
        # The cell identities (and the timings) are one series under either engine name.
        self.assertEqual(candidate._series(old, "algo-lane", 2), candidate._series(new, "algo-line", 2))

    def test_the_file_name_fallback_lists_one_cell_per_suite(self):
        site_root = self.root / "result"
        old = next((site_root / "fixture-cpu/fixture-kernels").glob("*.md"))
        new_dir = site_root / "fixture-cpu/fixture-core"
        new_dir.mkdir(parents=True)
        shutil.copy(old, new_dir / old.name)
        pages, _missing = site.current_pages(site_root, [])
        self.assertEqual(len([p for p in pages if p.parent.parent.name == "fixture-cpu"]), 1)

    def commit_rename(self, repo=None):
        # The campaign as a repository: the pre-rename declaration is committed, then renamed and its
        # prose edited (as colmat-benchmark#113 did). The old run's report printed the old prose, so
        # it regenerates only from the old file, which check_generated reads back from git.
        suite = self.root / "benchmarks/suites/fixture-core.yaml"
        renamed = suite.read_text()
        suite.unlink()
        (self.root / "benchmarks/suites/fixture-kernels.yaml").write_text(self.old_suite)
        desc = self.root / "benchmarks/campaign.yaml"
        renamed_desc = desc.read_text()
        desc.write_text(self.old_descriptor)
        test_toolkit.git(repo or self.root, "init", "-q")
        test_toolkit.git(repo or self.root, "add", "-A")
        test_toolkit.git(repo or self.root, "commit", "-qm", "before the rename")
        (self.root / "benchmarks/suites/fixture-kernels.yaml").unlink()
        suite.write_text(renamed.replace("The overhead baseline.", "The overhead baseline (renamed)."))
        # the rename also rewords a report label; old runs print the old one (aliases.report)
        data = yaml.safe_load(renamed_desc)
        old_label = data["report"]["provider_label"]
        data["report"]["provider_label"] = old_label + " (renamed)"
        old_note = data["report"].get("verify_note")
        data["report"]["verify_note"] = "A reworded verify note for {binary}."
        data["aliases"]["report"] = {"provider_label": old_label}
        data["aliases"]["report"]["verify_note"] = old_note or descriptor.DEFAULT_VERIFY_NOTE
        desc.write_text(yaml.safe_dump(data, sort_keys=False))
        test_toolkit.git(repo or self.root, "add", "-A")
        test_toolkit.git(repo or self.root, "commit", "-qm", "rename")
        descriptor.set_root(self.root)


    def test_an_old_run_regenerates_from_the_declaration_it_recorded(self):
        from campaign_toolkit import check_generated
        self.commit_rename()
        def run():
            with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
                code = check_generated.main(["--all", "--no-index"], root=self.root)
            return code, out.getvalue()

        code, out = run()
        self.assertEqual(code, 0, out)
        # report_run, the remedy the check names, writes the same report (one renderer, not two)
        before = (self.root / RUN_A_REL / "report.md").read_bytes()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(report_run.main(["--run-dir", str(self.root / RUN_A_REL)], root=self.root), 0)
        self.assertEqual((self.root / RUN_A_REL / "report.md").read_bytes(), before)
        # and the numbers are still checked: an edited timing no longer regenerates the report
        csv_path = next((self.root / RUN_A_REL).glob("run0-*.csv"))
        lines = csv_path.read_text().splitlines()
        lines[1] = lines[1].replace("0.4000", "0.9000")
        csv_path.write_text("\n".join(lines) + "\n")
        code, out = run()
        self.assertEqual(code, 1)
        self.assertIn("differs from what report_run writes from its CSVs", out)

        # Without the history the old declaration cannot be read: say so, and write nothing.
        shutil.rmtree(self.root / ".git")
        code, out = run()
        self.assertEqual(code, 1)
        self.assertIn("cannot read the declaration", out)
        before = (self.root / RUN_A_REL / "report.md").read_bytes()
        with self.assertRaises(SystemExit):
            report_run.main(["--run-dir", str(self.root / RUN_A_REL)], root=self.root)
        self.assertEqual((self.root / RUN_A_REL / "report.md").read_bytes(), before)

    def test_a_campaign_below_its_repository_root_reads_the_old_declaration(self):
        # The repository is the campaign's parent directory: git paths are cwd-relative there.
        self.commit_rename(repo=self.root.parent)
        run = self.root / RUN_A_REL
        before = (run / "report.md").read_bytes()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(report_run.main(["--run-dir", str(run)], root=self.root), 0)
        self.assertEqual((run / "report.md").read_bytes(), before)

    def test_an_uncommitted_recorded_declaration_is_never_written_from_a_guess(self):
        from campaign_toolkit import check_generated
        self.commit_rename()
        manifest = self.root / RUN_A_REL / "run.yaml"
        data = yaml.safe_load(manifest.read_text())
        data["suite_sha256"] = "0" * 64              # recorded against a file never committed
        manifest.write_text(yaml.safe_dump(data, sort_keys=False))
        before = (self.root / RUN_A_REL / "report.md").read_bytes()
        with self.assertRaises(SystemExit) as refused:
            report_run.main(["--run-dir", str(self.root / RUN_A_REL)], root=self.root)
        self.assertIn("no reachable commit holds", str(refused.exception))
        self.assertEqual((self.root / RUN_A_REL / "report.md").read_bytes(), before)
        # the check compares against the last historical file instead (writing nothing)
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            code = check_generated.main(["--run", str(self.root / RUN_A_REL), "--no-index"], root=self.root)
        self.assertEqual(code, 0, out.getvalue())
        self.assertEqual((self.root / RUN_A_REL / "report.md").read_bytes(), before)

    def test_a_manifest_without_suite_sha256_is_refused_with_that_cause(self):
        self.commit_rename()
        manifest = self.root / RUN_A_REL / "run.yaml"
        data = yaml.safe_load(manifest.read_text())
        del data["suite_sha256"]
        with self.assertRaises(SystemExit) as refused:
            report_run.declaration_for(data)
        self.assertIn("records no suite_sha256", str(refused.exception))

    def test_chart_cells_from_old_rows_are_keyed_by_the_current_engine(self):
        import test_candidate
        from campaign_toolkit import throughput
        run = test_candidate.make_run(self.root / "probe", "old")
        for path in run.glob("*.csv"):
            test_candidate.rewrite(path, lambda rows: [
                {**r, "row": "algo-lane" if r["row"] == "faer-fork" else r["row"]} for r in rows])
        cells = throughput.load_run(run, dtype="f64", order="c")
        self.assertEqual({key[4] for key in cells} & {"algo-lane", "algo-line"}, {"algo-line"})

    def test_aliases_report_reaches_every_report_field(self):
        # row_labels and subject are read in the tables; the alias must reach them too.
        path = self.root / "benchmarks/campaign.yaml"
        desc = yaml.safe_load(path.read_text())
        desc["report"]["row_labels"] = {"algo-lane": "NEWLABEL", "algo-line": "NEWLABEL"}
        desc["aliases"]["report"] = {"row_labels": {}}
        path.write_text(yaml.safe_dump(desc, sort_keys=False))
        descriptor.set_root(self.root)
        run = (self.root / RUN_A_REL).resolve()
        manifest = campaign.load(run / "run.yaml")
        rows = report_run.read_rows([run / f for f in manifest["result_files"]])
        # rendered against the renamed file (this fixture has no git history; the rename changed
        # names only, so it prints what the recorded one did)
        suite = campaign.load(descriptor.current().suite_path(manifest["suite_id"]))
        text = report_run.render(manifest, suite, rows, run)
        self.assertNotIn("NEWLABEL", text)
        self.assertEqual(text.encode(), self.report_before)

    def test_lookups_accept_either_name(self):
        d = descriptor.current()
        self.assertEqual(d.suite_path("fixture-kernels").name, "fixture-core.yaml")
        self.assertEqual(campaign.find_suite("fixture-kernels")[1]["id"], "fixture-core")
        self.assertEqual(campaign.provider_of("algo-lane"), "algo")
        self.assertEqual(campaign.provider_of("algo-line"), "algo")
        self.assertEqual(d.suite_names("fixture-core"), ["fixture-core", "fixture-kernels"])

    def declare_names_only(self):
        """State that the rename changed only names: the old declaration hash is the new file's."""
        old = yaml.safe_load((self.root / RUN_A_REL / "run.yaml").read_text())["suite_sha256"]
        new = hashlib.sha256((self.root / "benchmarks/suites/fixture-core.yaml").read_bytes()).hexdigest()
        path = self.root / "benchmarks/campaign.yaml"
        desc = yaml.safe_load(path.read_text())
        desc["aliases"]["suite_sha256"] = {old: new}
        path.write_text(yaml.safe_dump(desc, sort_keys=False))
        descriptor.set_root(self.root)
        return old, new

    def test_a_names_only_rename_keeps_the_declaration_checks(self):
        manifest = str(self.root / RUN_A_REL / "run.yaml")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(validate_run.validate(manifest), [])
        self.assertIn("declaration-derived checks skipped", err.getvalue())   # without the entry
        old, new = self.declare_names_only()
        self.assertEqual(declarations.check(self.root, out=io.StringIO()), [])
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(validate_run.validate(manifest), [])
        self.assertNotIn("declaration-derived checks skipped", err.getvalue())
        # The declaration checks really run: a thread count the suite does not declare is refused.
        data = yaml.safe_load(pathlib.Path(manifest).read_text())
        data["threads"]["counts"] = [99]
        pathlib.Path(manifest).write_text(yaml.safe_dump(data, sort_keys=False))
        self.assertTrue(any("99" in e for e in validate_run.validate(manifest)))

    def test_the_entry_lapses_when_the_renamed_file_is_edited(self):
        self.declare_names_only()
        suite = self.root / "benchmarks/suites/fixture-core.yaml"
        suite.write_text(suite.read_text() + "\n# an edit after the rename\n")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            validate_run.validate(str(self.root / RUN_A_REL / "run.yaml"))
        self.assertIn("declaration-derived checks skipped", err.getvalue())

    def test_a_candidate_under_the_renamed_declaration_compares_with_an_old_baseline(self):
        old, new = self.declare_names_only()
        baseline = self.root / RUN_A_REL
        renamed = self.root / "data/results/fixture-cpu/fixture-core/20270101T000000Z"
        shutil.copytree(baseline, renamed)
        data = yaml.safe_load((renamed / "run.yaml").read_text())
        data.update(suite_id="fixture-core", suite_file="benchmarks/suites/fixture-core.yaml", suite_sha256=new)
        (renamed / "run.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
        differences = candidate.identity_differences(baseline, renamed)
        self.assertNotIn("the suite declaration changed between the runs", differences)
        self.assertFalse(any(d.startswith("suite:") for d in differences), differences)

    def test_old_manifests_still_validate(self):
        for manifest in sorted((self.root / "data/results").rglob("run.yaml")):
            self.assertEqual(validate_run.validate(str(manifest)), [], f"{manifest}")

    def test_a_historical_suite_file_that_still_exists_is_another_declaration(self):
        # Copy another suite over the historical file name: a manifest naming it is not the
        # renamed suite's run any more, and is refused.
        suites = self.root / "benchmarks/suites"
        (suites / "fixture-kernels.yaml").write_text((suites / "fixture-external.yaml").read_text())
        errors = validate_run.validate(str(self.root / RUN_A_REL / "run.yaml"))
        self.assertTrue(any("is not the declaration" in e for e in errors), errors)

    def test_a_suite_file_naming_another_suite_is_still_refused(self):
        manifest = self.root / RUN_A_REL / "run.yaml"
        data = yaml.safe_load(manifest.read_text())
        data["suite_file"] = "benchmarks/suites/fixture-external.yaml"
        manifest.write_text(yaml.safe_dump(data, sort_keys=False))
        errors = validate_run.validate(str(manifest))
        self.assertTrue(any("is not the declaration" in e for e in errors), errors)

    def test_the_old_report_regenerates_byte_for_byte(self):
        run_a = (self.root / RUN_A_REL).resolve()
        manifest = campaign.load(run_a / "run.yaml")
        suite = campaign.load(descriptor.current().suite_path(manifest["suite_id"]))
        rows = report_run.read_rows([run_a / f for f in manifest["result_files"]])
        # The record keeps the names it was recorded under; the documentation of the engine is
        # found under its current name, so the rows stay documented.
        text = report_run.render(manifest, suite, rows, run_a)
        self.assertIn("`algo-lane`", text)
        self.assertNotIn("(undocumented in the suite declaration)", text)
        self.assertEqual(text.encode(), self.report_before)

    def test_the_index_puts_the_old_page_under_the_new_suite(self):
        found = gen_index.collect()
        pages = [p for p in found["pages"] if p["page"]]
        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0]["suite"], "fixture-core")
        self.assertEqual(pages[0]["page"].split("/")[2], "fixture-kernels")  # the file did not move
        self.assertNotEqual(pages[0]["coverage"], "declaration-changed")
        self.assertFalse(pages[0].get("retired"))
        current, _history = gen_index.split_pages(found["pages"], found["declared"], found["resolved"])
        self.assertTrue(any(c["suite"] == "fixture-core" and c["page"] for c in current))
        self.assertFalse(any(c["suite"] == "fixture-kernels" for c in current))

    def test_aggregating_readers_speak_the_current_names(self):
        run_a = self.root / RUN_A_REL
        _manifest, cells = trend.run_cells(run_a)
        engines = {engine for _, engine, _ in cells}
        self.assertIn("algo-line", engines)
        self.assertNotIn("algo-lane", engines)
        rows = [{"regime": "small", "family": "mul", "dtype": "f64", "m": "4", "n": "4", "k": "",
                 "batch": "1", "row": "algo-lane", "threads": "1"}]
        self.assertEqual(campaign.cell_of(rows[0]).row, "algo-line")
        points = trend.points_from_run(run_a)
        self.assertTrue(points and all(p["suite"] == "fixture-core" for p in points))

    def test_the_site_labels_the_cell_and_keys_the_old_record(self):
        site.write_site(self.root / "result", root=self.root, title="fixture")
        index = (self.root / "result/index.html").read_text()
        self.assertIn("fixture-cpu/fixture-core/", index)
        page = next((self.root / "result/fixture-cpu/fixture-kernels").glob("*.html"))
        text = page.read_text()
        self.assertIn("Recorded under historical names", text)
        self.assertIn("<code>algo-lane</code> is <code>algo-line</code>", text)


if __name__ == "__main__":
    unittest.main()
