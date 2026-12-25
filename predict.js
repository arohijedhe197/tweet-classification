function predict(text){
 const tokens=text.toLowerCase().replace(/[^ -~]/g,' ').replace(/\[.*?\]|https?:\/\/\S+|www\.\S+|<.*?>+/g,'').replace(/[!-/:-@\[-`{-~]/g,'').split(/\s+/);
 const counts=new Map();
 for(const t of tokens)if(Object.hasOwn(model.terms,t))counts.set(t,(counts.get(t)||0)+1);
 if(!counts.size)return null;
 const words=[...counts].map(([t,n])=>[t,model.terms[t][0]*n,model.terms[t][1]]);
 const norm=Math.hypot(...words.map(w=>w[1]));
 const effects=words.map(([t,v,c])=>[t,v*c/norm]).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1]));
 const score=1/(1+Math.exp(-effects.reduce((s,w)=>s+w[1],model.bias)));
 return {score,effects};
}
