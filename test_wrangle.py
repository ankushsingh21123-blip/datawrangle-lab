import unittest
from wrangle import *


class T(unittest.TestCase):
    def setUp(self):
        self.rows = clean(load(RAW))

    def test_duplicates_dropped(self):
        self.assertEqual(len(load(RAW)) - len(self.rows), 1)

    def test_city_normalised(self):
        self.assertEqual({r["city"] for r in self.rows}, {"Bengaluru", "Pune", "Delhi"})

    def test_no_missing_numbers(self):
        self.assertTrue(all(isinstance(r["age"], float) and isinstance(r["income"], float) for r in self.rows))

    def test_median_fill(self):
        r = [x for x in load(RAW) if x["income"] == "" and x["city"] == "Bengaluru"]
        self.assertEqual(len(r), 1)
        ages = [x for x in self.rows if x["city"] == "Bengaluru" and x["churned"] == 1 and x["age"] == 35.0]
        self.assertTrue(ages and 30000 <= ages[0]["income"] <= 100000)

    def test_outlier_capped(self):
        self.assertLess(max(r["income"] for r in self.rows), 990000)

    def test_profile(self):
        p = profile(self.rows)
        self.assertEqual(p["rows"], len(self.rows)); self.assertTrue(0 <= p["churn_rate"] <= 1)

    def test_majority(self):
        m = majority_baseline([{"churned": 1}, {"churned": 1}, {"churned": 0}])
        self.assertEqual(m({}), 1)

    def test_centroid_separates(self):
        train = [{"age": 20.0, "income": 10.0, "churned": 0}, {"age": 21.0, "income": 11.0, "churned": 0},
                 {"age": 60.0, "income": 90.0, "churned": 1}, {"age": 59.0, "income": 95.0, "churned": 1}]
        m = nearest_centroid(train)
        self.assertEqual(m({"age": 22.0, "income": 12.0}), 0)
        self.assertEqual(m({"age": 58.0, "income": 92.0}), 1)

    def test_split_deterministic_and_disjoint(self):
        a, b = split(self.rows); c, d = split(self.rows)
        self.assertEqual((a, b), (c, d)); self.assertEqual(len(a) + len(b), len(self.rows))

    def test_test_values_do_not_affect_training(self):
        records = load(RAW)
        first, _ = prepare_split(records)
        held = split(normalize(records))[1]
        for row in records:
            if normalize([row])[0] in held:
                row["income"] = "99999999"
        second, test = prepare_split(records)
        self.assertEqual(first, second)
        self.assertTrue(all(r["income"] <= max(t["income"] for t in first) for r in test))

    def test_fit_is_reused_without_mutation(self):
        rules = fit_cleaner([{"age":"20", "income":"100"}, {"age":"30", "income":"200"}])
        row = {"age":"", "income":"999", "churned":"0"}
        self.assertEqual(transform([row], rules)[0], {"age":25, "income":100, "churned":0})
        self.assertEqual(row["age"], "")

    def test_too_few_distinct_records(self):
        with self.assertRaises(ValueError):
            prepare_split([load(RAW)[0]] * 2)

    def test_experiment_keys(self):
        e = experiment()
        self.assertIn("note", e); self.assertTrue(0 <= e["centroid"] <= 1)


if __name__ == "__main__":
    unittest.main()
