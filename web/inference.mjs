// Portable evaluation of the supplied fitted preprocessing + binary RBF SVC.
// No learning or probability estimation is performed at runtime.
export function transform(row, model) {
  const values = [];
  for (const f of model.oneHot) {
    const value = row[f.field] ?? f.default;
    f.categories.forEach(c => values.push(Number(c === value)));
  }
  for (const f of model.scaled) {
    values.push((Number(row[f.field] ?? f.default) - f.mean) / f.scale);
  }
  for (const f of model.ordinal) {
    let value = row[f.field] ?? f.default;
    if (f.field === "Dependents" && value === "3+") value = "3";
    const idx = f.categories.indexOf(String(value));
    if (idx < 0) throw new Error("Invalid " + f.field);
    values.push(idx);
  }
  values.push(Number(row.Loan_Amount_Term ?? model.termDefault) / 12);
  values.push(Number(row.Credit_History ?? model.creditDefault));
  return values;
}

export function evaluate(row, model) {
  const x = transform(row, model);
  if (x.length !== 16 || x.some(n => !Number.isFinite(n))) throw new Error("Invalid model input.");
  let score = model.intercept;
  for (let i=0; i<model.supportVectors.length; i++) {
    let squaredDistance = 0;
    const vector = model.supportVectors[i];
    for (let j=0; j<x.length; j++) squaredDistance += (x[j] - vector[j]) ** 2;
    score += model.dualCoefficients[i] * Math.exp(-model.gamma * squaredDistance);
  }
  return { label: score >= 0 ? "Y" : "N", margin: score, model: "RBF SVC", probability: null };
}

export function validate(row, model) {
  for (const f of [...model.oneHot, ...model.ordinal]) {
    const val = row[f.field];
    if (val != null && !f.categories.includes(String(val)) && !(f.field === "Dependents" && val === "3+"))
      throw new Error("Please select a valid " + f.field.replaceAll("_"," ") + ".");
  }
  for (const [field, min, max] of [
    ["ApplicantIncome", 0, 1000000], ["CoapplicantIncome", 0, 1000000],
    ["LoanAmount", 0.000001, 100000], ["Loan_Amount_Term", 1, 600], ["Credit_History", 0, 1],
  ]) {
    if (typeof row[field] !== "number" || !Number.isFinite(row[field]) || row[field] < min || row[field] > max)
      throw new Error("Enter a valid " + field.replaceAll("_"," ") + ".");
  }
  if (!Number.isInteger(row.Loan_Amount_Term) || ![0,1].includes(row.Credit_History)) throw new Error("Invalid term or credit history.");
  if (row.ApplicantIncome + row.CoapplicantIncome <= 0) throw new Error("Combined monthly income must be greater than zero.");
}
