let sessionFull = null;
let mergesPath  = "./vocab/merges_wiki_8000_en.txt";
let vocabPath   = "./vocab/vocab_wiki_8000_en.json";
const LENTOKENS = 128;
try {
  sessionFull= await ort.InferenceSession.create("onnx/mail_210126_01.onnx");
  sessionFull.executionProviders = ["wasm"];
  console.log("Full Model loaded!");
} catch (e) {
  console.error("Failed to load full model:", e);
}

async function loadVocab(path) {
  const response = await fetch(path);
  let text = await response.text();
  text = text.slice(1,-1);
  let rows = text.trim().split('\n').map(row => row.split(': '));
  rows = Object.fromEntries(rows);
  return rows;
}

async function v2str(path) {
  const response = await fetch(path);
  let text = await response.text();
  text = text.slice(1,-1);
  return text;
}

async function m2str(path) {
  const response = await fetch(path);
  let text = await response.text();
  return text;
}


const vstr = v2str(vocabPath);
const mstr = m2str(mergesPath);


function runTokenizer(text) {
  // Allocate memory
  const tokensPtr = _malloc(LENTOKENS * 4);      // int array
  const maskPtr =   _malloc(LENTOKENS * 4);        // float array
  const textPtr =   _malloc(text.length + 1);     // string
  const vocabPtr =  _malloc(vstr.length + 1);
  const mergePtr =  _malloc(mstr.length + 1);

  // Write strings to memory
  stringToUTF8(text, textPtr, text.length + 1);
  stringToUTF8(vocabPath, vocabPtr, vocabPath.length + 1);
  stringToUTF8(mergesPath, mergePtr, mergesPath.length + 1);
  
  // Call function
  _tokenizer(tokensPtr, maskPtr, textPtr, vocabPtr, mergePtr, LENTOKENS);
  
  // 4. Read results
  const tokens = new Int32Array(HEAP32.buffer, tokensPtr, LENTOKENS);
  const mask = new Float32Array(HEAPF32.buffer, maskPtr, LENTOKENS);
  const tokens64 = new BigInt64Array(LENTOKENS);
  for(let i=0 ;i<LENTOKENS;i++){
    tokens64[i] = BigInt(tokens[i]);
  }

  // 5. Free memory
  Module._free(tokensPtr);
  Module._free(maskPtr);
  Module._free(textPtr);
  Module._free(vocabPtr);
  Module._free(mergePtr);
  return [tokens64, mask];
}


function color(v) {
  const r = Math.round(255 * (1 - v));
  const g = Math.round(255 * v);
  return `rgb(${r},${g},0)`;
}


function provide_explanation(s_result, relevancies, outputTokens){
  let explan = document.getElementById("explanation");
  let strexp = `<color =yellow > Your document was labeled as `+ s_result+ ` becuse:</color> `;
  let html = "";
  for(let i = 0; i<LENTOKENS;i++){
    html = html.concat(` <span style="color:${color(relevancies[i])}">${finalVocab[outputTokens[i]]}</span> `);
  }
  document.getElementById('output').innerHTML = html;
  explan.innerHTML= strexp;
}


async function spamOrHam(){
  const dire = document.getElementById("sender").value;
  const head = document.getElementById("header").value;
  const content = document.getElementById("subject").value;
  console.time("Token");
  const message = head+" "+content
  console.log(message);
  const [outputTokens, attention] =  runTokenizer(message);
  console.timeEnd("Token")
  console.log("Texto tokenizado:",outputTokens)
  console.time("Creando");
  const tensor = new ort.Tensor("int64",outputTokens,[1,LENTOKENS]);
  const atten =  new ort.Tensor('float32',attention,[1,LENTOKENS])
  const input_tensor = { 
      input: tensor,
      attention: atten,
  };
  console.timeEnd("Creando")
  console.time("Inferencia")
  const running = await sessionFull.run(input_tensor);
  console.timeEnd("Inferencia")
  const spam = running.output.data;
  const relevancies = running.saliencies.data;
  console.log(relevancies);
  let result = document.getElementById("result");
  console.log("Salida del modelo: ", spam);
  let s_result = "";
  if(spam[0]>spam[1]){
    result.innerHTML= "This mail is: ham";
    s_result= "ham";
  }
  else{
    result.innerHTML= "The mail is: spam";
    s_result = "spam";
  }
  provide_explanation(s_result, relevancies, outputTokens);

}


const finalVocab = await loadVocab(vocabPath);
document.getElementById("evaluate").addEventListener("click", async function() { spamOrHam();});
