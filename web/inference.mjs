// Portable logistic-regression inference. The same fitted coefficients are used by FastAPI.
export function transform(row,model){
  const x=[];
  for(const f of model.oneHot){
    let value=row[f.field]??f.default;
    if(f.field==="Dependents"&&value==="3+")value="3";
    f.categories.forEach(c=>x.push(Number(value===c)));
  }
  for(const f of model.scaled)x.push((Number(row[f.field]??f.default)-f.mean)/f.scale);
  return x;
}
export function evaluate(row,model){
  const x=transform(row,model);
  if(x.length!==model.weights.length||x.some(n=>!Number.isFinite(n)))throw Error("Invalid model input");
  const margin=x.reduce((sum,v,i)=>sum+v*model.weights[i],model.intercept);
  return {label:margin>0?"Y":"N",margin,model:"Logistic regression",probability:null};
}
export function validate(row,model){
  for(const f of model.oneHot){
    const value=f.field==="Dependents"&&row[f.field]==="3+"?"3":row[f.field];
    if(!f.categories.includes(String(value)))throw Error("Please select a valid "+f.field.replaceAll("_"," ")+".");
  }
  for(const [field,min,max] of [["ApplicantIncome",0,1000000],["CoapplicantIncome",0,1000000],["LoanAmount",0.000001,100000],["Loan_Amount_Term",1,600],["Credit_History",0,1]]){
    if(typeof row[field]!=="number"||!Number.isFinite(row[field])||row[field]<min||row[field]>max)throw Error("Enter a valid "+field.replaceAll("_"," ")+".");
  }
  if(!Number.isInteger(row.Loan_Amount_Term)||![0,1].includes(row.Credit_History))throw Error("Invalid term or credit history.");
  if(row.ApplicantIncome+row.CoapplicantIncome<=0)throw Error("Combined monthly income must be greater than zero.");
}
