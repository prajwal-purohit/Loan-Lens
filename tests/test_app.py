import unittest
from fastapi.testclient import TestClient
from app.main import app

SAMPLE = dict(Gender="Male",Married="Yes",Dependents="0",Education="Graduate",
              Self_Employed="No",Property_Area="Urban",ApplicantIncome=5500,
              CoapplicantIncome=1500,LoanAmount=150,Loan_Amount_Term=360,Credit_History=1)

class TestLoanLens(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health(self):
        self.assertEqual(self.client.get("/api/health").json()["status"], "ok")

    def test_metadata(self):
        m=self.client.get("/api/metadata").json()
        self.assertEqual(m["metrics"]["testRows"],123)
        self.assertAlmostEqual(m["metrics"]["accuracy"], 0.7886178861788617)
        self.assertNotIn("supportVectors",m)

    def test_prediction(self):
        r=self.client.post("/api/predict", json=SAMPLE)
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()["label"],"Y")
        self.assertAlmostEqual(r.json()["margin"],1.1842789832063794,places=9)
        self.assertIsNone(r.json()["probability"])

    def test_browser_artifact(self):
        m=self.client.get("/api/model").json()
        self.assertEqual(m["format"],"loanlens-logistic-v2")
        self.assertEqual(len(m["weights"]),16)
        self.assertNotIn("Gender",m["features"])
        self.assertNotIn("Married",m["features"])
    def test_excluded_fields(self):
        a=self.client.post("/api/predict",json=SAMPLE).json()
        b=self.client.post("/api/predict",json={**SAMPLE,"Gender":"Female","Married":"No"}).json()
        self.assertEqual(a,b)

    def test_negative_prediction(self):
        r=self.client.post("/api/predict", json={**SAMPLE,"Credit_History":0})
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()["label"],"N")

    def test_invalid_input(self):
        for updates in [{"ApplicantIncome":-1},{"Dependents":"4"},{"LoanAmount":0},
                        {"Loan_Amount_Term":360.5},{"Credit_History":2},
                        {"ApplicantIncome":0,"CoapplicantIncome":0},{"Loan_ID":"not accepted"}]:
            with self.subTest(updates=updates):
                self.assertEqual(self.client.post("/api/predict",json={**SAMPLE,**updates}).status_code,422)

    def test_clean_routes(self):
        for path in ("/prediction", "/insights", "/history", "/assessment"):
            with self.subTest(path=path):
                r=self.client.get(path)
                self.assertEqual(r.status_code,200)
                self.assertIn("text/html",r.headers["content-type"])
                self.assertIn('href="/prediction"',r.text)
                self.assertIn('href="/insights"',r.text)
                self.assertIn('href="/history"',r.text)
                self.assertNotIn('href="#insights"',r.text)

    def test_web_assets(self):
        for path in ["/","/prediction","/assessment","/insights","/history","/styles.css","/app.mjs","/inference.mjs","/runtime.mjs"]:
            self.assertEqual(self.client.get(path).status_code,200)

if __name__ == "__main__":
    unittest.main()
