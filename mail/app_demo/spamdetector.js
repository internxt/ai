let sessionFull = null;
// let mergesPath  = "./vocab/merges_wikimix_12k_en.txt";
let mergesPath  = "./vocab/merges_all_18k.txt";
// let mergesPath  = "./vocab/merges_enes_15k.txt";

// let vocabPath   = "./vocab/vocab_wikimix_12k_en.json";
let vocabPath   = "./vocab/vocab_all_18k.json";
// let vocabPath   = "./vocab/vocab_enes_15k.json";

// let modelPath = "./onnx/mail_030226_01.onnx";
// let modelPath = "./onnx/mail_130226_04.onnx";
let modelPath = "./onnx/mail_180226_02.onnx"; // (!)
// let modelPath = "./onnx/mail_190226_02.onnx";
// let modelPath = "./onnx/mail_230226_04.onnx";
// let modelPath = "./onnx/mail_230226_06.onnx";

const LENTOKENS = 128;
const finalVocab = await loadVocab(vocabPath);
const vstr = await v2str(vocabPath);
console.log("cpp input:", vstr);
const mstr = await m2str(mergesPath);
console.log("cpp input:", mstr);

try {
  sessionFull = await ort.InferenceSession.create(modelPath);
  sessionFull.executionProviders = ["wasm"];
  console.log("Spam-detector Model loaded!");
} catch (e) {
  console.error("Failed to load full model:", e);
}


async function loadVocab(path) {
  const response = await fetch(path);
  let text = await response.text();
  text = text.slice(1,-1);
  let rows = text.trim().split('\n').map(row => row.split(': '));
  let dict = new Map();
  for(let i =0; i< rows.length; i++){
    let key = rows[i][1];
    key = BigInt(Number(key.replace(",","").trim()));
    let value = rows[i][0];
    value = value.replace("\"","").trim();
    value = value.replace("\"","").trim();
    dict.set(key,value);
  }
  return dict;
}


async function v2str(path) {
  const response = await fetch(path);
  let text = await response.text();
  text = text.slice(2,-2);
  text = text.split("\n");
  let couple;
  for(let i=0; i< text.length; i++){
    text[i] = text[i].trim();
    if(text[i].endsWith(",")){
      text[i] = text[i].slice(0,-1);
    }
    text[i] = text[i].replaceAll("\"","");
    text[i] = text[i].replaceAll(": "," ");
    couple = text[i].split(" ");
    text[i] = couple[1].concat(" ",couple[0]);
  }
  return text;
}


async function m2str(path) {
  const response = await fetch(path);
  let text = await response.text();
  text = text.split("\n").slice(0,-1);
  for(let i=0; i< text.length; i++){
    text[i] = text[i].trim();
  }
  return text;
}


function runTokenizer(text) {
  
  const vocabPtr = vstr.map(str => {
    const utf8Length = lengthBytesUTF8(str);
    const ptr = Module._malloc(utf8Length + 1);
    Module.stringToUTF8(str, ptr, utf8Length+ 1);
    return ptr;
  });
  const vPtr = Module._malloc(vstr.length * 4);
  vocabPtr.forEach((ptr, i) => {
        Module.setValue(vPtr + i * 4, ptr, '*');
    });

  const mergePtr = mstr.map(str => {
    const utf8Length = lengthBytesUTF8(str);
    const ptr = Module._malloc(utf8Length + 1);
    Module.stringToUTF8(str, ptr, utf8Length + 1);
    return ptr;
  });
  const mPtr = Module._malloc(mstr.length * 4);
  mergePtr.forEach((ptr, i) => {
        Module.setValue(mPtr + i * 4, ptr, '*');
    });

  const utf8Length = lengthBytesUTF8(text);
  const textPtr = _malloc(utf8Length + 1);
  stringToUTF8(text, textPtr, utf8Length + 1);

  const tokensPtr = _malloc(LENTOKENS * 4);
  const maskPtr =   _malloc(LENTOKENS * 4);  
  _tokenizer(tokensPtr, maskPtr, textPtr, vPtr, mPtr, LENTOKENS, vstr.length, mstr.length);
  
  const tokens = new Int32Array(HEAP32.buffer, tokensPtr, LENTOKENS);
  const mask = new Float32Array(HEAPF32.buffer, maskPtr, LENTOKENS);
  const tokens64 = new BigInt64Array(LENTOKENS);
  for(let i=0 ;i<LENTOKENS;i++){
    tokens64[i] = BigInt(tokens[i]);
  }

  _free(tokensPtr);
  _free(maskPtr);
  _free(textPtr);
    vocabPtr.forEach(ptr => Module._free(ptr));
    Module._free(vPtr);
    mergePtr.forEach(ptr => Module._free(ptr));
    Module._free(mPtr);
  return [tokens64, mask];
}


function color(v) {
  const g = Math.round(255 * v);
  return `rgb(0,0,${g})`;
}


function provide_explanation(s_result, relevancies, outputTokens){
  let explan = document.getElementById("explanation");
  let strexp = `<span style ="color:balck"> Your document was labeled as `+ s_result+ ` because of the blue letters: \n </span>`;
  for(let i = 0; i<LENTOKENS;i++){  
    strexp = strexp.concat(`<span style="color:${color(relevancies[i])}"> <b> ${finalVocab.get(outputTokens[i])} </b> </s> </span> `);
  }
  explan.innerHTML= strexp;
}


async function spamOrHam(){
  const dire = document.getElementById("sender").value;
  const head = document.getElementById("header").value;
  const content = document.getElementById("subject").value;
  console.time("Token");
  let message =  "";
  if(head == ""){
    message = content;
  }
  else{
    message = head+" "+content;
  }
  message = message.replaceAll("\n"," ")
  
  console.log(message);
  const [outputTokens, attention] =  runTokenizer(message);
  console.timeEnd("Token")
  console.log("Texto tokenizado:",outputTokens);
  console.log("Mascara tokens:",attention);
  console.time("Tensor");
  const tensor = new ort.Tensor("int64",outputTokens,[1,LENTOKENS]);
  const atten =  new ort.Tensor('float32',attention,[1,LENTOKENS])
  const input_tensor = { 
      input: tensor,
      attention: atten,
  };
  console.timeEnd("Tensor")
  console.time("Inferencia")
  let running = null;
  running = await sessionFull.run(input_tensor);
  console.timeEnd("Inferencia")
  const spam = running.output.data;
  let relevancies;
  if (Object.values(running).length > 1){
    relevancies = running.saliencies.data;
    console.log("Relevancies", relevancies);
  }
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
  if (Object.values(running).length > 1){
    provide_explanation(s_result, relevancies, outputTokens);
  }
}


document.getElementById("evaluate").addEventListener("click", async function() { spamOrHam();});
