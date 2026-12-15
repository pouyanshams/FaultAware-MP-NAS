"""D6 analysis golden counts from an isolated synthetic SQLite ledger."""
import json
from pathlib import Path
import sqlite3
import sys
import unittest

from common import ROOT
sys.path.insert(0, str(ROOT / "scripts"))
from m2_d6_ledger import SCHEMA
from m2_d6_report import condition_record, describe, trial_record
from m2_fault_smoke import frozen_trials


class D6ReportingTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript(SCHEMA)
        self.trials = [t for t in frozen_trials(1) if t.mode == "FM3" and t.ber == "0.001"]
        self.db.executemany("INSERT INTO trials VALUES (?,?,?,?)",
                            [(t.digest.hex(), t.mode,t.ber,t.trial_index) for t in self.trials])
        self.key = self.trials[0].digest.hex()
        for n,b in enumerate((0,0,0,1,2),start=1):
            self.db.execute("INSERT INTO attempts VALUES (?,?,?,?,?,?)",
                            (n,self.key,b,json.dumps([f"{b}-a",f"{b}-b"]),n,n==3))
        for n in (1,2):
            self.db.execute("INSERT INTO phases VALUES (?,?,?,?)",(n,"interrupted",0,None))
        for n,b,sample in ((3,0,"0-a"),(4,1,None),(5,2,"success")):
            result = {"state":"completed"} if sample=="success" else {
                "state":"checked_arithmetic_rejection","diagnostic":{"sample":sample}}
            self.db.execute("INSERT INTO batches VALUES (?,?,?,?)",(self.key,b,n,json.dumps(result)))
            for suffix,target,pred in (("a",2,2),("b",2,1)):
                name=f"{b}-{suffix}"
                state="completed" if b==2 else "checked_arithmetic_rejection" if name==sample else "batch_aborted"
                self.db.execute("INSERT INTO outcomes VALUES (?,?,?,?,?,?,?)",
                                (n,name,state,target,pred if b==2 else None,2 if b==2 else None,"sha" if b==2 else None))
        self.db.execute("INSERT INTO streams VALUES (?,?,?,?,?,?)",(b"s",self.key,None,"t","{}",8))
        for i in range(3):
            self.db.execute("INSERT INTO injections VALUES (?,?,?,?)",(bytes([i]),b"s",0,i))
        # ID 0 was applied only before an interruption. ID 1 has replay observations. ID 2 is unknown.
        for n,i in ((1,0),(1,1),(3,1)):
            self.db.execute("INSERT INTO applications VALUES (?,?,?,?)",(n,bytes([i]),0,1))
        self.db.execute("INSERT INTO trial_results VALUES (?,?)",(self.key,'{"injection_plan_enumerated":true,"affected_bits":3}'))

    def row(self, idx=0):
        return trial_record(self.db,self.trials[idx],[(f"{b}-a",f"{b}-b") for b in range(3)])

    def test_orthogonal_sample_batch_and_collateral_attribution(self):
        r=self.row()
        self.assertEqual((r["sample_attributed_rejections"],r["batch_scoped_rejections"],
                          r["unattributed_batch_aborts"]), (1,1,3))
        self.assertEqual((r["prediction_status"],r["arithmetic_status"],r["execution_status"],r["recovery_status"]),
                         ("partial","checked_rejection_observed","finalized","recovered"))
        self.assertEqual([d["scope"] for d in r["terminal_diagnostics"]],["sample","batch"])

    def test_durable_applications_and_unknown(self):
        r=self.row()
        self.assertEqual((r["known_planned_ids"],r["unique_applied_ids"],r["application_observations"],
                          r["known_ids_application_unknown"]),(3,2,3,1))
        self.assertIsNone(r["application_rate"])
        self.assertAlmostEqual(r["verified_application_coverage"],2/3)

    def test_partial_zero_outputs_and_decision_change(self):
        r=self.row()
        self.assertEqual((r["correct_predictions"],r["incorrect_predictions"],r["missing_outputs"]),(1,1,4))
        self.assertEqual(r["conditional_accuracy"],.5)
        self.assertEqual(r["silent_decision_change_rate"],.5)
        empty=self.row(1)
        self.assertEqual(empty["missing_outputs"],6)
        for k in ("conditional_accuracy","silent_decision_change_rate","application_rate","recovery_rate"):
            self.assertIsNone(empty[k])

    def test_interruptions_deduplicated_and_post_commit_recovery(self):
        r=self.row()
        self.assertEqual((r["interrupted_batch_ids"],r["recovered_batch_ids"],r["recovery_rate"]),([0],[0],1))
        self.assertEqual(r["committed_batches"],3)

    def test_condition_denominators_and_trial_statistics(self):
        rows=[self.row(i) for i in range(10)]
        rows[1].update(conditional_accuracy=1.,correct_predictions=1,completed_predictions=1)
        for r in rows:
            r["planned_samples"]=4445
            r["missing_outputs"]=4445-r["completed_predictions"]
        cond=condition_record(rows)
        stats=cond["trial_statistics"]["conditional_accuracy"]
        self.assertEqual((stats["n"],stats["mean"]),(2,.75))
        self.assertAlmostEqual(stats["sample_sd"],.5/2**.5)
        self.assertEqual(len(cond["trial_ids"]),10)
        self.assertEqual(len(cond["undefined_conditional_accuracy_trials"]),8)
        self.assertEqual(cond["secondary_operational_available_and_correct_rate"],2/44450)
        self.assertIsNone(cond["fm3_checked_arithmetic_rejection"]["rate"])
        for r in rows:
            r["finalized"] = True
            r["execution_status"]="finalized"
            r["plan_enumeration_complete"]=True
        self.assertEqual(condition_record(rows)["fm3_checked_arithmetic_rejection"]["rate"],1.)
        rows[0]["known_planned_ids"]=0
        self.assertIsNone(condition_record(rows)["fm3_checked_arithmetic_rejection"]["rate"])
        self.assertEqual(describe([]),{"n":0,"mean":None,"sample_sd":None})
        self.assertIsNone(describe([1])["sample_sd"])

    def test_retry_observations_never_enter_prediction_totals(self):
        for attempt in (1, 2):
            self.db.execute("INSERT INTO attempt_outcomes VALUES (?,?,?,?,?,?,?)",
                            (attempt, "0-a", "completed", 2, 2, 2, "prior"))
        r = self.row()
        condition = condition_record([self.row(i) for i in range(10)])
        self.assertEqual((r["completed_predictions"], r["correct_predictions"], r["incorrect_predictions"]), (2,1,1))
        self.assertEqual(condition["operational_numerator"], 1)
        self.assertEqual(self.db.execute("SELECT count(*) FROM attempt_outcomes").fetchone()[0], 2)

    def test_missing_sample_blocks_finalization_despite_terminal_marker(self):
        self.db.execute("DELETE FROM outcomes WHERE sample='0-a'")
        row = self.row()
        self.assertTrue(row["terminal_marker_present"])
        self.assertFalse(row["finalized"])
        self.assertEqual(row["unresolved_sample_ids"], ["0-a"])
        self.assertEqual(row["adjudicated_unavailable"], 3)
        self.assertIsNone(row["verified_application_coverage"])

    def test_equal_counts_with_duplicate_or_foreign_id_rejected(self):
        for replacement in ("0-a", "foreign"):
            with self.subTest(replacement=replacement):
                self.db.execute("UPDATE outcomes SET sample=? WHERE attempt=5 AND sample='2-a'", (replacement,))
                with self.assertRaisesRegex(ValueError, "out-of-plan"):
                    self.row()
                self.db.execute("UPDATE outcomes SET sample='2-a' WHERE attempt=5 AND sample=?", (replacement,))

    def test_retry_with_reordered_ids_rejected(self):
        self.db.execute("UPDATE attempts SET sample_ids=? WHERE id=1", (json.dumps(["0-b","0-a"]),))
        with self.assertRaisesRegex(ValueError, "original planned batch"):
            self.row()

    def test_adjudicated_zero_output_and_reason_requirement(self):
        result = {"state":"other_documented_unavailable", "unavailable_reasons":{"2-a":"documented loss","2-b":"documented loss"}}
        self.db.execute("UPDATE batches SET result=? WHERE batch=2", (json.dumps(result),))
        self.db.execute("UPDATE outcomes SET status=?,prediction=NULL,clean_prediction=NULL,output_sha256=NULL WHERE attempt=5",
                        (result["state"],))
        row = self.row()
        self.assertTrue(row["finalized"])
        self.assertEqual((row["other_documented_unavailable"], row["adjudicated_unavailable"]), (2,6))
        self.assertIsNone(row["conditional_accuracy"])
        del result["unavailable_reasons"]["2-b"]
        self.db.execute("UPDATE batches SET result=? WHERE batch=2", (json.dumps(result),))
        with self.assertRaisesRegex(ValueError, "documented sample reason"):
            self.row()

    def test_observed_rejection_in_unresolved_trial_withholds_rate(self):
        rows = [self.row(i) for i in range(10)]
        for row in rows[1:]:
            row.update(finalized=True, plan_enumeration_complete=True)
        rows[0]["finalized"] = False
        endpoint = condition_record(rows)["fm3_checked_arithmetic_rejection"]
        self.assertEqual((endpoint["trials_with_checked_rejection"], endpoint["unadjudicated_nonempty_trials"]), (1,1))
        self.assertIsNone(endpoint["rate"])

    def test_only_interrupted_attempt_has_checked_rejection(self):
        self.db.execute("UPDATE batches SET result=? WHERE batch<2", ('{"state":"completed"}',))
        self.db.execute("UPDATE outcomes SET status='completed',prediction=2,clean_prediction=2,output_sha256='out' WHERE attempt<5")
        self.db.execute("INSERT INTO phases VALUES (1,'checked_rejection',0,?)",
                        (json.dumps({"checked_error":{"sample":None}}),))
        r = self.row()
        self.assertEqual(r["committed_checked_batches"], 0)
        self.assertEqual([a["scope"] for a in r["checked_attempts"]], ["batch"])
        self.assertTrue(r["finalized"])

    def test_incomplete_injection_plan_withholds_application_rates(self):
        self.db.execute("UPDATE trial_results SET result=?", ('{"affected_bits":3}',))
        r = self.row()
        self.assertTrue(r["finalized"])
        self.assertFalse(r["plan_enumeration_complete"])
        self.assertIsNone(r["application_rate"])
        self.assertIsNone(r["verified_application_coverage"])

    def test_pooled_and_equal_trial_means(self):
        rows = [self.row(i) for i in range(10)]
        rows[1].update(completed_predictions=1, correct_predictions=1, conditional_accuracy=1.,
                       missing_outputs=5, unresolved_samples=5)
        result = condition_record(rows)
        self.assertEqual(result["pooled_conditional_accuracy"], 2/3)
        stats = result["unweighted_trial_conditional_accuracy"]
        self.assertEqual((stats["n"], stats["mean"]), (2, .75))
        self.assertAlmostEqual(stats["sample_sd"], .5 / 2**.5)
        self.assertEqual(len(result["ten_trial_rows"]), 10)
        self.assertEqual(result["secondary_operational_available_and_correct_rate"], 2/60)

    def test_stable_injection_id_dimensions_and_replay(self):
        from hashlib import sha256
        from types import SimpleNamespace
        from m2_d6_ledger import EventSink
        from tinyfault.faults import Trial

        ledger = SimpleNamespace(db=self.db, campaign="ab"*32)
        def ident(mode, ber, trial_index, sample, layer, index, bit, attempt):
            trial = Trial(1,trial_index,mode,ber)
            sink = EventSink(ledger, trial, attempt)
            sink.plan(sample, (layer,"A" if mode=="FM2" else "W",0), 8, index, bit, (0,1))
            value = sink.plans[0][0]
            sink.flush()
            return value

        tensor = ["conv","A",0]
        def canonical(value):
            return json.dumps(value, separators=(",",":")).encode()
        trial = sha256(b"tinyfault:fault:trial:v1\0"+canonical([1,0,"FM2","0.001"])).digest()
        stream = sha256(b"tinyfault:fault:stream:v1\0"+trial+canonical(["0-a",tensor,"flip"])).digest()
        expected = sha256(b"tinyfault:d6:injection:v1\0"+bytes.fromhex("ab"*32)+stream+b"[2,3]").digest()
        args = ["FM2","0.001",0,"0-a","conv",2,3]
        self.assertEqual(ident(*args,1), expected)
        self.assertEqual(ident(*args,2), expected)
        for i, change in enumerate(["FM3","0.0001",1,"0-b","dense",3,4]):
            changed = args.copy()
            changed[i] = change
            if changed[0] == "FM3":
                changed[3] = None
            self.assertNotEqual(ident(*changed,1), expected)
        persistent = ["FM3","0.001",0,None,"conv",2,3]
        self.assertEqual(ident(*persistent,2), ident(*persistent,3))
        for mode, sample in (("FM2",None),("FM3","0-a")):
            with self.assertRaisesRegex(ValueError,"sample scope"):
                ident(mode,"0.001",0,sample,"conv",2,3,1)

    def test_prebound_sample_plan_refuses_duplicate_and_substitution(self):
        from m2_d6_accounting import sample_plan
        from tinyfault.datasets.common import fingerprint

        ids = ["A", "B", "C"]
        sha = fingerprint(ids)
        metadata = {"raw":{"validation_examples":3,"validation_ids_sha256":sha},
                    "identity":{"validation_ids_sha256":sha}, "batch_size":2, "batch_count":2}
        self.assertEqual(sample_plan(metadata, ids), (("A","B"), ("C",)))
        for altered in (["A","B","B"], ["A","B","D"], ["A","C","B"]):
            with self.assertRaises(ValueError):
                sample_plan(metadata, altered)

    def test_later_interruption_is_not_counted_as_prior_recovery(self):
        self.db.execute("INSERT INTO attempts VALUES (6,?,0,?,6,0)", (self.key,json.dumps(["0-a","0-b"])))
        self.db.execute("INSERT INTO phases VALUES (6,'interrupted',7,NULL)")
        with self.assertRaisesRegex(ValueError,"terminal attempt order"):
            self.row()

    def test_sample_projection_includes_unstarted_ids_and_selects_one_commit(self):
        meta = {"batch_size":2, "validation_ids":[f"{b}-{c}" for b in range(3) for c in "ab"]}
        self.db.execute("INSERT INTO campaign VALUES ('fixture',?)", (json.dumps(meta),))
        query = (ROOT / "scripts/m2_d6_sample_outcomes.sql").read_text()
        cursor = self.db.execute(query)
        rows = [dict(zip([d[0] for d in cursor.description], row)) for row in cursor.fetchall()]
        self.assertEqual(len(rows), 60)
        self.assertEqual(len({(r["trial"],r["sample_id"]) for r in rows}), 60)
        self.assertEqual(sum(r["disposition"] == "unresolved" for r in rows),54)
        self.assertEqual(sum(r["prediction_available"] for r in rows),2)
